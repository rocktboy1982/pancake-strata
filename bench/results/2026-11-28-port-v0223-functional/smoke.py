#!/usr/bin/env python3
"""Functional check of one preset, started the way the owner starts it (run-pancake-v0223.sh). Usage: smoke.py stock|port"""
import ast, json, os, re, signal, subprocess, sys, time, urllib.request
REPO = "/home/dan/clone-of-d/src/port-v0223/wt/integ"
OUT = "/home/dan/auto-runs/port0223/func"
variant = sys.argv[1]; PORT = 8080; B = f"http://127.0.0.1:{PORT}"; MODEL = "qwen3.8-flash-next-iq2_xs"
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
log = open(f"{OUT}/{variant}.server.log", "w")
t0 = time.time()
srv = subprocess.Popen(["sh", f"{REPO}/run-pancake-v0223.sh", variant], cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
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
        note("engine still alive at the end", srv.poll() is None, f"exit code {srv.poll()}")
finally:
    try: os.killpg(srv.pid, signal.SIGTERM)
    except ProcessLookupError: pass
    try: srv.wait(90)
    except subprocess.TimeoutExpired: os.killpg(srv.pid, signal.SIGKILL)
    json.dump(res, open(f"{OUT}/{variant}.result.json", "w"), indent=1)
    print(f"SUMMARY {variant}: {sum(r['ok'] for r in res)}/{len(res)} passed", flush=True)
