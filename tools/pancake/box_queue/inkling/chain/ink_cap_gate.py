#!/usr/bin/env python3
"""ink_cap_gate.py - quality side of the ink-cap arms (see ink_cap_gate.sh for what exists and the decision rule).  NOT RUN (PC session 2026-12-03).  stdlib + the dev line's task_gate.py.

  ink_cap_gate.py run    --url http://127.0.0.1:8099 --label ecap2 --out F.json --dev <checkout with tools/pancake/task_gate.py and bench/tasks/default.json> --corpus <src dir> --reps 3 --runs-dir DIR
      (1) greedy agreement texts: the 18 task prompts + 6 long source prompts, temperature 0, 128 new tokens -> F.json {"label", "texts": {id: text}}
      (2) the task gate runs (task_gate.run_tasks, thinking off, temperature 0.2) -> DIR/runs-<label>.jsonl
  ink_cap_gate.py report --dir RES --dev <checkout> --runs-dir DIR --arms "stock stock2 ecap1 ..."
      agreement of every arm against stock (and stock2 against stock = the floor), then `task_gate.py --from-runs DIR`.
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

LONG_CHARS = (8000, 32000, 128000, 256000, 400000, 600000)   # about 2K, 8K, 32K, 64K, 100K, 150K characters of source text: tokens differ by the tokenizer, the 6 prompts are fixed text


def corpus_text(root, need):
    files = [p for p in sorted(Path(root).rglob("*")) if p.suffix in (".cpp", ".hpp", ".h", ".cc", ".py") and p.is_file() and "test" not in p.name.lower()]
    parts, n, k = [], 0, 0
    while n < need:
        for p in files:
            t = f"// ---- {p.name} (pass {k}) ----\n" + p.read_text(encoding="utf-8", errors="replace") + "\n"
            parts.append(t); n += len(t)
            if n >= need:
                break
        k += 1
    return "".join(parts)[:need]


def chat_text(url, messages, max_tokens, timeout=3600):
    body = {"model": "x", "messages": messages, "max_tokens": max_tokens, "temperature": 0, "seed": 1,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=timeout))
    ch = r["choices"][0]["message"]
    return (ch.get("content") or "") + "".join(json.dumps(c.get("function", {})) for c in (ch.get("tool_calls") or []))


def load_task_gate(dev):
    sys.path.insert(0, str(Path(dev) / "tools" / "pancake"))
    import task_gate  # noqa: PLC0415
    return task_gate


def run(a):
    tg = load_task_gate(a.dev)
    tasks = tg.load_tasks(str(Path(a.dev) / "bench" / "tasks" / "default.json"), None)
    texts, t0 = {}, time.time()
    for t in tasks:
        msgs = tg.messages_of(t, {})
        try:
            texts["task:" + t["id"]] = chat_text(a.url, msgs, 128)
        except Exception as e:   # noqa: BLE001
            texts["task:" + t["id"]] = "ERROR " + str(e)[:100]
    for n in LONG_CHARS:
        head = "Summarize the following source code in two sentences.\n\n"
        try:
            texts[f"long:{n}"] = chat_text(a.url, [{"role": "user", "content": head + corpus_text(a.corpus, n)}], 128)
        except Exception as e:   # noqa: BLE001
            texts[f"long:{n}"] = "ERROR " + str(e)[:100]
    Path(a.out).write_text(json.dumps({"label": a.label, "texts": texts, "seconds": round(time.time() - t0)}, indent=1))
    print(f"{a.label}: {len(texts)} greedy texts in {time.time() - t0:.0f} s")
    runs = Path(a.runs_dir); runs.mkdir(parents=True, exist_ok=True)
    spec = {"max_tokens": 1024, "temperature": 0.2, "thinking": False}
    with open(runs / f"runs-{a.label}.jsonl", "w") as sink:
        recs = tg.run_tasks(a.url, tasks, spec, a.label, a.reps, 900, sink)
    print(f"{a.label}: task runs {'ok' if recs is not None else 'server gone'}")


def common_prefix(x, y):
    n = min(len(x), len(y)); i = 0
    while i < n and x[i] == y[i]:
        i += 1
    return i


def report(a):
    res = Path(a.dir)
    arms = a.arms.split()
    data = {}
    for arm in arms:
        p = res / f"inkcapgate-{arm}.json"
        if p.exists():
            data[arm] = json.loads(p.read_text())["texts"]
    if "stock" not in data:
        print("no stock texts: nothing to compare")
        return
    print(f"{'arm':8s} {'exact':>7s} {'mean common prefix / length':>30s}   (24 prompts at temperature 0; stock2 vs stock is the floor)")
    for arm in arms:
        if arm == "stock" or arm not in data:
            continue
        ex, fr = 0, []
        for k, s in data["stock"].items():
            t = data[arm].get(k, "")
            ex += (s == t)
            fr.append(common_prefix(s, t) / max(1, len(s)))
        print(f"{arm:8s} {ex:3d}/{len(data['stock']):<3d} {sum(fr) / len(fr):28.3f}")
    print()
    r = subprocess.run([sys.executable, "-I", str(Path(a.dev) / "tools" / "pancake" / "task_gate.py"), "--from-runs", a.runs_dir], capture_output=True, text=True)
    print(r.stdout[-6000:] or r.stderr[-2000:])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", required=True); r.add_argument("--label", required=True); r.add_argument("--out", required=True)
    r.add_argument("--dev", required=True); r.add_argument("--corpus", required=True); r.add_argument("--reps", type=int, default=3); r.add_argument("--runs-dir", required=True)
    p = sub.add_parser("report")
    p.add_argument("--dir", required=True); p.add_argument("--dev", required=True); p.add_argument("--runs-dir", required=True); p.add_argument("--arms", required=True)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else report(a)


if __name__ == "__main__":
    main()
