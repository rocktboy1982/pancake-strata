#!/usr/bin/env python3
"""ink_cmb_agree.py - greedy text agreement over HTTP with the DFlash 2 drafter on (the verify-window path), for the Inkling combination gate (stdlib only; talks to a RUNNING server).

  run    --url U --ik IK --corpus DIR --label ARM --lens 4096,32768 --prompts 2 --gen 64 --cache DIR --out JSON
         per (length, prompt k): the SAME prompt text for every arm (built once through bench_ink.build_prompt = the server's own count_tokens calibration, nonce 7000+k, cached in --cache),
         one NON-stream chat request, temperature 0, max_tokens gen; stores the generated text (reasoning + content), usage, finish reason.
  report --dir DIR --prefix P --arms "a b c" --base stock --floor stock2 --out FILE
         per arm and key: common-prefix characters against the base text, as a percentage of the base text, and SAME when identical; the floor line is stock2 vs stock (the run-to-run noise of the
         drafted decode: acceptance patterns can change batch shapes); a switch is judged against that floor.
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path


def post_json(url, body, timeout=3600):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def chat(base, text, gen):
    j = post_json(base + "/v1/chat/completions", {"model": "inkling-2-mini", "messages": [{"role": "user", "content": text}], "max_tokens": gen, "temperature": 0, "stream": False})
    ch = (j.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    out = (msg.get("reasoning_content") or msg.get("reasoning") or "") + "\u241e" + (msg.get("content") or "")
    return out, j.get("usage") or {}, ch.get("finish_reason")


def cmd_run(a):
    sys.path.insert(0, a.ik)
    import bench_ink                                   # noqa: PLC0415
    base = a.url.rstrip("/")
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    try:
        chat(base, "Say hello.", 16)                  # warm-up
    except Exception as e:                              # noqa: BLE001
        print(f"warm-up failed: {e}", file=sys.stderr)
        return 2
    res, cpt = [], 3.2
    for n in [int(x) for x in a.lens.split(",")]:
        for k in range(1, a.prompts + 1):
            key = f"{n}-{k}"
            pf = cache / f"prompt-{key}.txt"
            if pf.is_file():
                text = pf.read_text(encoding="utf-8")
            else:
                text, _est, cpt = bench_ink.build_prompt(base, a.corpus, n, 7000 + k, cpt)
                pf.write_text(text, encoding="utf-8")
            try:
                out, usage, fin = chat(base, text, a.gen)
            except Exception as e:                      # noqa: BLE001
                print(f"{a.label} {key}: FAILED {type(e).__name__}: {e}", flush=True)
                res.append({"key": key, "error": str(e)})
                continue
            res.append({"key": key, "text": out, "usage": usage, "finish": fin})
            print(f"{a.label} {key}: prompt {usage.get('prompt_tokens')} gen {usage.get('completion_tokens')} chars {len(out)} finish {fin}", flush=True)
    Path(a.out).write_text(json.dumps({"label": a.label, "gen": a.gen, "results": res}, indent=1), encoding="utf-8")
    return 0 if all("error" not in r for r in res) else 1


def common(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def cmd_report(a):
    docs = {}
    for m in dict.fromkeys(a.arms.split() + [a.base, a.floor]):
        p = Path(a.dir) / f"{a.prefix}{m}.json"
        if p.is_file():
            try:
                docs[m] = {r["key"]: r for r in json.loads(p.read_text(encoding="utf-8"))["results"] if "error" not in r}
            except (ValueError, KeyError):
                pass
    lines = []
    if a.base not in docs:
        lines.append(f"base arm {a.base} has no result: nothing to compare")
        txt = "\n".join(lines) + "\n"
        print(txt)
        if a.out:
            Path(a.out).write_text(txt)
        return 1
    keys = sorted(docs[a.base], key=lambda k: [int(x) for x in k.split("-")])
    for m in a.arms.split():
        if m == a.base or m not in docs:
            if m != a.base:
                lines.append(f"HTTPAGREE arm={m} no result")
            continue
        worst = 100.0
        cells = []
        for k in keys:
            if k not in docs[m]:
                cells.append(f"{k}:missing")
                continue
            b, t = docs[a.base][k]["text"], docs[m][k]["text"]
            c = common(b, t)
            pct = 100.0 * c / max(len(b), 1) if b != t else 100.0
            worst = min(worst, pct)
            cells.append(f"{k}:{'SAME' if b == t else f'{c}/{len(b)} chars ({pct:.0f}%)'}")
        tag = "FLOOR" if m == a.floor else "ARM"
        lines.append(f"HTTPAGREE {tag} arm={m} vs {a.base}: worst={worst:.0f}%  " + "  ".join(cells))
    txt = "\n".join(lines) + "\n"
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--ik", required=True)
    r.add_argument("--corpus", required=True)
    r.add_argument("--label", required=True)
    r.add_argument("--lens", default="4096,32768")
    r.add_argument("--prompts", type=int, default=2)
    r.add_argument("--gen", type=int, default=64)
    r.add_argument("--cache", required=True)
    r.add_argument("--out", required=True)
    p = sub.add_parser("report")
    p.add_argument("--dir", required=True)
    p.add_argument("--prefix", required=True)
    p.add_argument("--arms", required=True)
    p.add_argument("--base", default="stock")
    p.add_argument("--floor", default="stock2")
    p.add_argument("--out", default="")
    a = ap.parse_args()
    return cmd_run(a) if a.cmd == "run" else cmd_report(a)


if __name__ == "__main__":
    sys.exit(main())
