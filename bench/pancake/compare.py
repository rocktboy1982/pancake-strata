#!/usr/bin/env python3
"""Compare stock Strata with the pancake package on the same box, model and base config.

  compare.py --stock <clean upstream checkout> --stock-exe <its engine> --exe <package engine> --config <base.json>

Arms: stock (base config as is), tuned (stock code, the profile's switches), pancake (package code, profile + ported
features), and with --features one arm per feature (tuned + that feature only, on the package engine).
Tests: suite (terminal/tools/strata_bench.py), decode (long generations, forward then reverse order), tools (tool calls)."""
import argparse, json, os, re, shutil, signal, statistics as st, subprocess, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
for a in ("--stock", "--stock-exe", "--exe", "--config"):
    ap.add_argument(a, required=True)
ap.add_argument("--profile", default=os.path.join(HERE, "profile-qwen4-gfx1100.json"))
ap.add_argument("--python", default=sys.executable)
ap.add_argument("--out", default="compare-out")
ap.add_argument("--port", type=int, default=11440)
ap.add_argument("--features", nargs="*", help="feature arms; no value = all of the profile's")
ap.add_argument("--tests", nargs="+", default=["suite", "decode", "tools"], choices=["suite", "decode", "tools"])
A = ap.parse_args()
base, prof = json.load(open(A.config)), json.load(open(A.profile))
os.makedirs(A.out, exist_ok=True)
OUT, URL = os.path.abspath(A.out), f"http://127.0.0.1:{A.port}"
# one source text for every arm, taken from the stock tree
SRC = open(os.path.join(A.stock, "terminal/serve/server.py"), encoding="utf-8").read()[20000:30000]
PROMPTS = {"code": "Write a Python class for an LRU cache with TTL, with tests.",
           "explain": "Explain step by step how a B-tree splits a node, with an example.",
           "rewrite": "Here is a file:\n" + SRC + "\nRewrite the first function you see, keeping behaviour, and repeat the rest of it verbatim.",
           "list": "List 40 distinct uses of hash tables, one sentence each."}

def fn(name, props, req):
    return {"type": "function", "function": {"name": name, "description": name.replace("_", " "), "parameters": {"type": "object", "properties": props, "required": req}}}
S, I, B = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}
TOOLS = [fn("read_file", {"path": S, "offset": I, "limit": I}, ["path"]), fn("write_file", {"path": S, "content": S}, ["path", "content"]),
         fn("run_command", {"command": S, "timeout": I, "background": B}, ["command"]),
         fn("set_priority", {"level": {"type": "string", "enum": ["low", "mid", "high"]}, "tags": {"type": "array", "items": S}}, ["level"])]
CASES = ["Read the file /etc/hosts, first 20 lines.", "Run the tests with pytest in the background, timeout 300.",
         "Set priority to high with tags urgent and db.", "Show me lines 100 to 150 of src/main.rs."]

def ask(prompt, **kw):
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 600, "chat_template_kwargs": {"enable_thinking": False}, **kw}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req, timeout=900))
    except urllib.error.HTTPError as e:
        return {"error": e.read().decode()[:200]}

def valid_call(r):
    try:
        calls = r["choices"][0]["message"]["tool_calls"]
        types = {"string": str, "integer": int, "boolean": bool, "array": list}
        for c in calls:
            f, a = c["function"]["name"], json.loads(c["function"]["arguments"])
            p = next(t["function"]["parameters"] for t in TOOLS if t["function"]["name"] == f)
            if any(k not in p["properties"] or not isinstance(v, types[p["properties"][k]["type"]])
                   or ("enum" in p["properties"][k] and v not in p["properties"][k]["enum"]) for k, v in a.items()):
                return False
            if any(k not in a for k in p["required"]):
                return False
        return bool(calls)
    except Exception:
        return False

def arm_config(arm):
    c = json.loads(json.dumps(base))
    extra = []
    if arm != "stock":
        extra.append(prof)
        if arm == "pancake":
            extra.append(prof["pancake"])
        elif arm != "tuned":
            extra.append(prof["features"][arm])
        if prof.get("qwen4_mtp_spec") is not None:
            c["qwen4_mtp_spec"] = prof["qwen4_mtp_spec"]
    for e in extra:
        c.setdefault("env", {}).update({k: v.replace("{here}", HERE) for k, v in e.get("env", {}).items()})
        for flag, val in e.get("args", {}).items():
            if flag in c["args"]:
                c["args"][c["args"].index(flag) + 1] = val
            else:
                c["args"] += [flag, val]
    stock_code = arm in ("stock", "tuned")
    c["exe"] = os.path.abspath(A.stock_exe if stock_code else A.exe)
    c["log"] = os.path.join(OUT, f"engine-{arm}.log")
    path = os.path.join(OUT, f"cfg-{arm}.json")
    json.dump(c, open(path, "w"), indent=1)
    return path, os.path.join(os.path.abspath(A.stock) if stock_code else PKG, "terminal")

def serve(arm):
    cfg, tree = arm_config(arm)
    try:
        urllib.request.urlopen(URL + "/v1/models", timeout=2)
        sys.exit(f"port {A.port} already answers: stop that server or pass --port")
    except OSError:
        pass
    cmd = [A.python, os.path.join(tree, "serve/server.py"), "--engine", "strata", "--config", cfg, "--port", str(A.port)]
    if shutil.which("systemd-run"):
        cmd = ["systemd-run", "--user", "--scope", "--quiet", "-p", "MemorySwapMax=0"] + cmd
    log = open(os.path.join(OUT, f"server-{arm}.log"), "a")
    p = subprocess.Popen(cmd, cwd=tree, stdout=log, stderr=log, start_new_session=True,
                         env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    for _ in range(120):
        try:
            urllib.request.urlopen(URL + "/v1/models", timeout=3)
            return p, cfg, tree
        except OSError:
            if p.poll() is not None:
                break
            time.sleep(5)
    stop(p)
    print(f"{arm}: server did not start, see {log.name}")
    return None, cfg, tree

def stop(p):
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGINT)
        try:
            p.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
    time.sleep(5)

def suite(arm, cfg, tree, res):
    r = subprocess.run([A.python, "tools/strata_bench.py", "--url", URL, "--config", cfg, "--runs", "2", "--long", "--out", os.path.join(OUT, f"suite-{arm}")],
                       cwd=tree, capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    open(os.path.join(OUT, f"suite-{arm}.txt"), "w").write(r.stdout + r.stderr)
    seg = r.stdout[r.stdout.find("\nResults"):]
    for m in re.finditer(r"^\s+(.+?(?:tok/s|\(s\)))\s+([\d.]+)\s+\(", seg, re.M):
        res[m[1].strip()] = float(m[2])

def decode(res):
    for p in PROMPTS.values():
        ask(p)   # warm-up, discarded
    for _ in (1, 2):
        for name, p in PROMPTS.items():
            v = ask(p).get("timings", {}).get("predicted_per_second")
            if v:
                res.setdefault(f"long decode {name} tok/s", []).append(v)

def tools(res):
    res["tool calls valid, temp 0 (of 4)"] = sum(valid_call(ask(p, tools=TOOLS)) for p in CASES)
    res["tool calls valid, temp 1.6-2.0 (of 40)"] = sum(
        valid_call(ask(p, tools=TOOLS, temperature=t, top_p=1.0, top_k=64, seed=s, max_tokens=300))
        for t in (1.6, 2.0) for s in range(1, 6) for p in CASES)

features = [] if A.features is None else (A.features or list(prof["features"]))
arms = ["stock", "tuned", "pancake"] + features
results = {a: {} for a in arms}
rounds = [arms, arms[::-1]] if "decode" in A.tests else [arms]
for i, order in enumerate(rounds):
    for arm in order:
        print(f"== round {i + 1}: {arm}", flush=True)
        p, cfg, tree = serve(arm)
        if p is None:
            continue
        try:
            if i == 0 and "suite" in A.tests:
                suite(arm, cfg, tree, results[arm])
            if "decode" in A.tests:
                decode(results[arm])
            if i == 0 and "tools" in A.tests:
                tools(results[arm])
        finally:
            stop(p)
json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=1)
keys = list(dict.fromkeys(k for a in arms for k in results[a]))
val = lambda a, k: (st.mean(results[a][k]) if isinstance(results[a].get(k), list) else results[a].get(k))
table = ["| metric | " + " | ".join(arms) + " |", "|---" * (len(arms) + 1) + "|"]
for k in keys:
    table.append(f"| {k} | " + " | ".join("-" if val(a, k) is None else f"{val(a, k):.6g}" if val(a, k) < 100 else f"{val(a, k):.0f}" for a in arms) + " |")
open(os.path.join(OUT, "results.md"), "w").write("\n".join(table) + "\n")
print("\n".join(table))
