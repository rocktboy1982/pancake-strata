#!/usr/bin/env python3
"""Functional check of a preset, plus the new features when switched on. Usage: smoke2.py stock|port LABEL; env SMOKE_ENV (JSON), SMOKE_EXTRA_ARGS (JSON list)"""
import ast, json, os, re, signal, subprocess, sys, time, urllib.request
REPO = "/home/dan/clone-of-d/src/port-v0223/wt/dev-merge"
OUT = "/home/dan/auto-runs/port0223/func2"
variant = sys.argv[1]; label = sys.argv[2]; PORT = 8080; B = f"http://127.0.0.1:{PORT}"; MODEL = "qwen3.8-flash-next-iq2_xs"
res = []
def note(name, ok, detail):
    res.append({"check": name, "ok": bool(ok), "detail": str(detail)[:400]})
    print(f"{'PASS' if ok else 'FAIL'} {name}: {str(detail)[:300]}", flush=True)
def http(path, body=None, timeout=600, raw=False, headers=None):
    h = {"Content-Type": "application/json", **(headers or {})}
    r = urllib.request.urlopen(urllib.request.Request(B + path, data=json.dumps(body).encode() if body else None, headers=h), timeout=timeout)
    return r if raw else r.read().decode("utf-8", "replace")
def chat(messages, **kw):
    d = json.loads(http("/v1/chat/completions", {"model": MODEL, "messages": messages, "max_tokens": 3000, **kw}))
    c = d["choices"][0]; return c["message"], c.get("finish_reason"), d.get("usage", {})
def check(name, fn):
    t = time.time()
    try:
        ok, detail = fn(); note(name, ok, f"{detail}  [{time.time()-t:.1f}s]")
    except Exception as e:
        body = getattr(e, "read", lambda: b"")()
        note(name, False, f"{type(e).__name__}: {e} {body[:200]}")
env = dict(os.environ, PANCAKE_PYTHON="/home/dan/clone-of-d/src/Strata-win/.venv/bin/python", PORT=str(PORT), HIP_VISIBLE_DEVICES="0",
           PATH="/opt/rocm/core-10.0/bin:" + os.environ["PATH"], PYTHONDONTWRITEBYTECODE="1")
FEAT = json.loads(os.environ.get("SMOKE_ENV", "{}")); env.update(FEAT)
EXTRA = json.loads(os.environ.get("SMOKE_EXTRA_ARGS", "[]"))
cmd = ["sh", f"{REPO}/run-pancake-v0223.sh", variant]
if EXTRA:   # the launcher takes no extra engine arguments: let it write the config, add them, start the same way
    subprocess.run(cmd + ["-n"], cwd=REPO, env=env, check=True, capture_output=True)
    cfg = json.load(open(f"{REPO}/pancake-v0223-{variant}.json")); cfg["args"] += EXTRA
    json.dump(cfg, open(f"{OUT}/{label}.config.json", "w"), indent=1)
    env["LD_LIBRARY_PATH"] = "/opt/rocm/core-10.0/lib"
    if variant == "stock": env["STRATA_TUNED_FLAGS"] = "0"
    cmd = [f"{REPO}/tools/pancake/capped.sh", env["PANCAKE_PYTHON"], f"{REPO}/terminal/serve/server.py", "--engine", "strata", "--config", f"{OUT}/{label}.config.json", "--port", str(PORT)]
engine_log = f"{REPO}/terminal/strata-iq2_xs.log"
log = open(f"{OUT}/{label}.server.log", "w")
t0 = time.time()
srv = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
try:
    ready = False
    while time.time() - t0 < 900 and srv.poll() is None:
        try:
            h = json.loads(http("/health", timeout=5))
            if h.get("loaded", True): ready = True; break
        except Exception: pass
        time.sleep(3)
    note("engine starts and reports healthy", ready, f"{time.time()-t0:.0f}s, exit code {srv.poll()}")
    if ready:
        def web():
            p = http("/"); return ("<html" in p.lower(), f"{len(p)} bytes of HTML")
        check("chat web page loads", web)
        check("status page loads", lambda: (lambda p: ("<html" in p.lower(), f"{len(p)} bytes"))(http("/pancake")))
        check("model list", lambda: (MODEL in http("/v1/models"), "model listed"))
        def math():
            m, f, u = chat([{"role": "user", "content": "What is 17*23? Reply with the number only."}])
            return ("391" in (m.get("content") or ""), f"answer={m.get('content')!r} finish={f}")
        check("simple answer", math)
        def stream():
            r = http("/v1/chat/completions", {"model": MODEL, "stream": True, "max_tokens": 3000, "messages": [{"role": "user", "content": "Name the capital of France in one word."}]}, raw=True)
            text = ""; chunks = 0; done = False
            for line in r:
                line = line.decode().strip()
                if line == "data: [DONE]": done = True; break
                if line.startswith("data: "):
                    for c in json.loads(line[6:]).get("choices", []):
                        chunks += 1; text += c.get("delta", {}).get("content") or ""
            return (done and "paris" in text.lower(), f"{chunks} chunks, text={text!r}")
        check("streaming answer", stream)
        def memory():
            h = [{"role": "user", "content": "Remember this code word: BLUEHERON. Reply OK."}]
            m, _, _ = chat(h); h += [{"role": "assistant", "content": m.get("content") or "OK"}, {"role": "user", "content": "What was the code word? Reply with it only."}]
            m, _, _ = chat(h); return ("BLUEHERON" in (m.get("content") or "").upper(), f"answer={m.get('content')!r}")
        check("second turn remembers the first", memory)
        tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "max_lines": {"type": "integer"}}, "required": ["path"]}}}]
        def tool():
            h = [{"role": "user", "content": "Use the tool to read the first 20 lines of /etc/hostname."}]
            m, f, _ = chat(h, tools=tools)
            tc = m.get("tool_calls") or []
            if not tc: return (False, f"no tool call, finish={f}, content={m.get('content')!r}")
            a = json.loads(tc[0]["function"]["arguments"])
            h += [m, {"role": "tool", "tool_call_id": tc[0]["id"], "content": "pancake-box-7"}]
            m2, _, _ = chat(h, tools=tools)
            return (a.get("path") == "/etc/hostname" and "pancake-box-7" in (m2.get("content") or ""), f"args={a} then answer={m2.get('content')!r}")
        check("tool call and tool result", tool)
        def code():
            m, f, _ = chat([{"role": "user", "content": "Write a Python function is_prime(n). Reply with one python code block only."}])
            g = re.search(r"```(?:python)?\n(.*?)```", m.get("content") or "", re.S)
            if not g: return (False, f"no code block, finish={f}")
            ast.parse(g.group(1)); return ("def is_prime" in g.group(1), f"{len(g.group(1).splitlines())} lines, parses (not executed)")
        check("code answer parses", code)
        def long():
            lines = [f"Record {i}: warehouse {i%17} holds {(i*37)%911} crates of item {(i*13)%503}." for i in range(900)]
            lines.insert(431, "Record X: the secret launch number is 74913.")
            m, f, u = chat([{"role": "user", "content": "\n".join(lines) + "\n\nWhat is the secret launch number? Reply with the number only."}])
            return ("74913" in (m.get("content") or ""), f"prompt_tokens={u.get('prompt_tokens')} answer={m.get('content')!r}")
        check("long prompt, finds a detail", long)
        def anthropic():
            d = json.loads(http("/v1/messages", {"model": MODEL, "max_tokens": 3000, "messages": [{"role": "user", "content": "What is 8+9? Number only."}]}, headers={"anthropic-version": "2023-06-01"}))
            t = "".join(b.get("text", "") for b in d.get("content", [])); return ("17" in t, f"text={t!r}")
        check("Anthropic-style API (Claude Code uses it)", anthropic)
        def abort():
            r = http("/v1/chat/completions", {"model": MODEL, "stream": True, "max_tokens": 3000, "messages": [{"role": "user", "content": "Count from 1 to 500, one per line."}]}, raw=True)
            for i, _ in enumerate(r):
                if i > 20: break
            r.close(); m, _, _ = chat([{"role": "user", "content": "What is 5+6? Number only."}])
            return ("11" in (m.get("content") or ""), f"next answer={m.get('content')!r}")
        check("works after a cancelled reply", abort)
        def repeat():
            bad = 0
            for i in range(10):
                m, _, _ = chat([{"role": "user", "content": f"What is {i+11}+{i+30}? Number only."}])
                bad += str(2*i+41) not in (m.get("content") or "")
            return (bad == 0, f"{10-bad}/10 correct")
        check("10 requests in a row", repeat)
        def logs():
            t = open(f"{OUT}/{label}.server.log", errors="replace").read()
            if os.path.exists(engine_log) and os.path.getmtime(engine_log) >= t0: t += open(engine_log, errors="replace").read()
            return t
        def found(pat):
            g = re.findall(pat, logs()); return (bool(g), f"{len(g)} log lines, last: {g[-1][:200] if g else None!r}")
        if "STRATA_TURN_TIMING" in FEAT: check("turn timing is logged", lambda: found(r"turn timing:.*"))
        if "STRATA_PARSE_CACHE" in FEAT:
            def parsec():
                for _ in range(2): chat([{"role": "user", "content": "What is 21+21? Number only."}])
                time.sleep(2); return found(r"turn timing:.*render_ms=0\.0 .*encode_ms=0\.0.*")
            check("parse cache hits on an identical request", parsec)
        if "STRATA_GRAMMAR_EXT" in FEAT:
            rd = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "mode": {"type": "string", "enum": ["r", "w"]}}, "required": ["path", "mode"]}}}]
            def forced():
                got = []
                for _ in range(4):
                    m, f, _ = chat([{"role": "user", "content": "Read a.txt with mode banana"}], tools=rd, tool_choice="required", temperature=1.0)
                    tc = m.get("tool_calls") or []
                    got.append(json.loads(tc[0]["function"]["arguments"]) if tc else None)
                return (all(a and a.get("mode") in ("r", "w") for a in got), f"calls={got}")
            check("grammar: forced tool call stays in the schema", forced)
            def history():
                m, f, _ = chat([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "old_tool", "arguments": "{}"}}]},
                                {"role": "tool", "tool_call_id": "c1", "content": "done"}, {"role": "user", "content": "Call old_tool again with x=1"}], tools=rd)
                tc = m.get("tool_calls") or []; return (bool(tc) and tc[0]["function"]["name"] == "old_tool", f"calls={[t['function'] for t in tc]} content={(m.get('content') or '')[:80]!r}")
            check("grammar: a tool seen only in history can be called", history)
            def opened():
                st = {"type": "function", "function": {"name": "store", "parameters": {"type": "object", "additionalProperties": True}}}
                m, f, _ = chat([{"role": "user", "content": "Call store with key=a and value=b"}], tools=rd + [st])
                tc = m.get("tool_calls") or []; a = json.loads(tc[0]["function"]["arguments"]) if tc else {}
                return ("key" in a and "value" in a, f"args={a}")
            check("grammar: free-form tool arguments", opened)
            check("grammar is active in the engine", lambda: found(r"strata grammar: \d+ windows checked.*"))
            check("engine accepted every grammar", lambda: (lambda g: (not g, f"{len(g)} refusals {g[:1]}"))(re.findall(r"refused this request's grammar.*", logs())))
        if "STRATA_PREFILL_TYPING" in FEAT:
            def typing():
                p = subprocess.run([env["PANCAKE_PYTHON"], "-B", f"{REPO}/tools/pancake/prefill_typing_bench.py", "--port", str(PORT), "--sizes", "4k,8k", "--out", f"{OUT}/{label}.typing.json"], capture_output=True, text=True, timeout=900)
                open(f"{OUT}/{label}.typing.txt", "w").write(p.stdout + p.stderr)
                return (p.returncode == 0, (p.stdout + p.stderr)[-390:])
            check("read-while-typing benchmark runs", typing)
            check("the engine pinned the warmed prefix", lambda: found(r"pin=\d+.*"))
        if "STRATA_PLE_ADMIT_GATHER" in FEAT: check("PLE gather at admission ran", lambda: found(r"ple admit:.*"))
        if "STRATA_PROMPT_TAIL" in FEAT: check("prompt tail reseed ran", lambda: found(r"STRATA_PROMPT_TAIL: \d+-token prompt.*"))
        if "STRATA_PREFILL_NO_TAIL_CHUNK" in FEAT: print("INFO no tail chunk:", found(r"prefill no tail chunk:.*")[1])
        if EXTRA: check("lookup clamp message", lambda: found(r"--lookup-max-t \d+ is clamped to 8.*"))
        note("engine still alive at the end", srv.poll() is None, f"exit code {srv.poll()}")
finally:
    try: os.killpg(srv.pid, signal.SIGTERM)
    except ProcessLookupError: pass
    try: srv.wait(90)
    except subprocess.TimeoutExpired: os.killpg(srv.pid, signal.SIGKILL)
    json.dump(res, open(f"{OUT}/{label}.result.json", "w"), indent=1)
    print(f"SUMMARY {label}: {sum(r['ok'] for r in res)}/{len(res)} passed", flush=True)
