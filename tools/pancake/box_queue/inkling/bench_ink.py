#!/usr/bin/env python3
"""bench_ink.py - HTTP bench client for a RUNNING Inkling-2-Mini server (starts nothing). stdlib only.

Talks to the OpenAI endpoint of `terminal/serve/server.py --engine strata --config <inkling config>` (POST /v1/chat/completions, stream, usage chunk).
For each point (the case names short, edit, or a prompt length in tokens) it sends `--reps` requests with a UNIQUE first line (no prefix-cache reuse between
repetitions or lengths) and measures:
  ttft_s        request sent -> first streamed token (content or reasoning delta)
  prefill_tps   prompt_tokens / ttft_s   (usage.prompt_tokens; includes the first decode step, about 0.02 s)
  decode_tps    (completion_tokens - 1) / (last token time - first token time)   (usage.completion_tokens)
Prompts are deterministic: source files of --corpus (sorted, concatenated, repeated with a pass header if too short), cut to the length by calibrating against
POST /v1/messages/count_tokens (the server tokenizes, the model does not run); a point is accepted within 3 % of its target.  Needs one warm-up request (not counted).
Prints a table and writes JSON (--out).  Usage:
  python3 bench_ink.py --url http://127.0.0.1:8099 --corpus <repo>/bench/corpus/src --label off --out r.json [--points short,edit,4096,16384,32768,65536,118000] [--reps 3] [--gen 256]
"""
import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SHORT = "Write a detailed explanation of how a hash map works, with an example in Python."
EDIT = "Rewrite the following C++ file, renaming every variable to snake_case. Output only the full code.\n\n"
SUMMARIZE = "Summarize the following source code in a few sentences.\n\n"


def corpus_text(root, need_chars):
    files = [p for p in sorted(Path(root).rglob("*")) if p.suffix in (".cpp", ".hpp", ".h", ".cc", ".py") and p.is_file() and "test" not in p.name.lower()]
    if not files:
        raise SystemExit(f"no source files under {root}")
    parts, n, k = [], 0, 0
    while n < need_chars:
        for p in files:
            t = p.read_text(encoding="utf-8", errors="replace")
            t = f"// ---- {p.name} (pass {k}) ----\n{t}\n"
            parts.append(t)
            n += len(t)
            if n >= need_chars:
                break
        k += 1
    return "".join(parts)


def post(url, body, timeout=3600):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def count_tokens(base, text):
    body = {"model": "x", "messages": [{"role": "user", "content": text}]}
    return json.load(post(base + "/v1/messages/count_tokens", body, 600))["input_tokens"]


def build_prompt(base, corpus, target, nonce, cpt):
    """a prompt of about `target` tokens; returns (text, estimated tokens, chars per token used)"""
    head = f"Request id {nonce}.\n{SUMMARIZE}"
    big = corpus_text(corpus, int(target * 6))
    off = (nonce * 7919) % max(1, len(big) // 4)    # a different cut per repetition
    big = big[off:] + big[:off]
    cpt_now, n = cpt, None
    for _ in range(4):
        text = head + big[: int(target * cpt_now)]
        try:
            n = count_tokens(base, text)
        except Exception:                                  # noqa: BLE001 - no count endpoint: the usage of the request tells
            return text, None, cpt_now
        if abs(n / target - 1) <= 0.03:
            break
        cpt_now *= target / max(n, 1)
    return text, n, cpt_now


def stream_request(base, text, gen):
    body = {"model": "inkling-2-mini", "messages": [{"role": "user", "content": text}], "max_tokens": gen, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    t0 = time.time()
    first = last = None
    chunks, usage = 0, None
    with post(base + "/v1/chat/completions", body) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                j = json.loads(data)
            except ValueError:
                continue
            if j.get("usage"):
                usage = j["usage"]
            for ch in j.get("choices") or []:
                d = ch.get("delta") or {}
                if any(v for k, v in d.items() if k != "role"):      # content, reasoning_content, reasoning, tool_calls: any streamed token
                    now = time.time()
                    if first is None:
                        first = now
                    last = now
                    chunks += 1
    t_end = time.time()
    if first is None:
        raise RuntimeError("no token streamed")
    pt = (usage or {}).get("prompt_tokens")
    ct = (usage or {}).get("completion_tokens") or chunks
    dec = (ct - 1) / (last - first) if last and last > first and ct > 1 else None
    return {"ttft_s": first - t0, "prompt_tokens": pt, "completion_tokens": ct, "chunks": chunks, "decode_tps": dec, "total_s": t_end - t0,
            "decode_s": (last - first) if last else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--points", default="short,edit,4096,16384,32768,65536,118000")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--label", default="arm")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    base = a.url.rstrip("/")
    try:
        stream_request(base, "Say hello.", 16)                      # warm-up (graph capture, caches), not counted
    except Exception as e:                                         # noqa: BLE001
        print(f"warm-up failed: {e}", file=sys.stderr)
        return 2
    results, cpt = [], 3.2
    for pt in a.points.split(","):
        for rep in range(1, a.reps + 1):
            nonce = 1000 * (len(results) + 1) + rep
            if pt == "short":
                text, est, tgt = SHORT + f" (request {nonce})", None, None
            elif pt == "edit":
                text, est, tgt = f"Request id {nonce}.\n" + EDIT + corpus_text(a.corpus, 6000)[:6000], None, None
            else:
                tgt = int(pt)
                text, est, cpt = build_prompt(base, a.corpus, tgt, nonce, cpt)
            try:
                r = stream_request(base, text, a.gen)
            except Exception as e:                                 # noqa: BLE001
                print(f"{a.label} {pt} rep {rep}: FAILED {type(e).__name__}: {e}", flush=True)
                results.append({"label": a.label, "point": pt, "rep": rep, "error": str(e)})
                continue
            r.update(label=a.label, point=pt, rep=rep, target_tokens=tgt)
            pp = r["prompt_tokens"]
            r["prefill_tps"] = pp / r["ttft_s"] if pp and r["ttft_s"] > 0 else None
            if tgt and pp and abs(pp / tgt - 1) > 0.08:
                r["warning"] = f"prompt {pp} tokens, target {tgt}"
            results.append(r)
            print(f"{a.label:9s} {pt:>7s} rep {rep}: prompt {pp} ttft {r['ttft_s']:.2f}s prefill {r['prefill_tps'] or 0:.0f} tok/s | gen {r['completion_tokens']} decode "
                  f"{r['decode_tps'] or 0:.2f} tok/s" + (f"  WARNING {r['warning']}" if r.get("warning") else ""), flush=True)
    print(f"\n{'arm':9s} {'point':>7s} {'n':>2s} | {'prompt':>7s} | {'TTFT s':>8s} | {'prefill tok/s med (min-max)':>28s} | {'decode tok/s med (min-max)':>27s}")
    for pt in a.points.split(","):
        rs = [r for r in results if r["point"] == pt and "error" not in r]
        if not rs:
            continue
        pf = [r["prefill_tps"] for r in rs if r["prefill_tps"]]
        dc = [r["decode_tps"] for r in rs if r["decode_tps"]]
        fmt = lambda v: f"{statistics.median(v):9.1f} ({min(v):.1f}-{max(v):.1f})" if v else "n/a"          # noqa: E731
        print(f"{a.label:9s} {pt:>7s} {len(rs):2d} | {rs[0]['prompt_tokens'] or 0:7d} | {statistics.median([r['ttft_s'] for r in rs]):8.2f} | {fmt(pf):>28s} | {fmt(dc):>27s}")
    if a.out:
        Path(a.out).write_text(json.dumps({"label": a.label, "gen": a.gen, "reps": a.reps, "results": results}, indent=1))
    return 0 if all("error" not in r for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
