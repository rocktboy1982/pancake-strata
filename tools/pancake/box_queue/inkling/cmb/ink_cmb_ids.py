#!/usr/bin/env python3
"""ink_cmb_ids.py - writes token-id prompt files for the Inkling combination program (CPU only, no engine, no server).

Builds the same tokenizer the server builds (terminal/serve/server.py: vocab.json / merges.txt / token_type.json / tokenizer.json of the pack's tokenizer dir, tools/strata_tokenizer.py),
encodes the bench corpus (bench_ink.corpus_text: sorted source files, pass headers) and writes ONE long id list; the file for length N is its first N ids, so every shorter prompt is a
prefix of the longer ones (same text, nested contexts).  The first id is BOS (200028 = <|begin_of_text|>, tools/inkling_tokenizer.py DEFAULT_BOS).
Output: <out>/ids-<N>.txt (comma separated, one line, exactly N ids; the format of the engine's --prompt-ids @file) and <out>/ids.manifest.txt (N, sha256, first/last id).
Usage: python3 -I ink_cmb_ids.py --wt WT --ik IK --tok TOKDIR --corpus DIR --lens 3000,4096,... --out DIR [--bos 200028]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def load_tokenizer(wt, tokdir):
    sys.path.insert(0, str(Path(wt) / "terminal" / "tools"))
    import strata_tokenizer as ST                      # noqa: PLC0415 (same module the server imports)
    t = Path(tokdir)
    vocab = json.loads((t / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for tk, i in vocab.items():
        tokens[i] = tk
    merges = [m for m in (t / "merges.txt").read_text(encoding="utf-8").split("\n") if m]
    types = json.loads((t / "token_type.json").read_text())
    tcfg = {}
    try:
        tcfg = json.loads((t / "tokenizer.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wt", required=True)
    ap.add_argument("--ik", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--lens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bos", type=int, default=200028)
    a = ap.parse_args()
    lens = sorted({int(x) for x in a.lens.replace(",", " ").split()})
    need = max(lens)
    sys.path.insert(0, a.ik)
    import bench_ink                                   # noqa: PLC0415 (stdlib only)
    tok = load_tokenizer(a.wt, a.tok)
    chars, ids = need * 5, []
    for _ in range(6):
        text = bench_ink.corpus_text(a.corpus, chars)
        ids = [a.bos] + tok.encode(text, parse_special=False)
        if len(ids) >= need:
            break
        chars = int(chars * need / max(len(ids), 1) * 1.2) + 1000
    if len(ids) < need:
        print(f"ERROR: only {len(ids)} ids from {chars} characters, need {need}", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in lens:
        body = ",".join(str(i) for i in ids[:n])
        p = out / f"ids-{n}.txt"
        tmp = out / f"ids-{n}.txt.tmp"
        with open(tmp, "w", encoding="ascii", newline="\n") as fh:
            fh.write(body + "\n")
        tmp.replace(p)
        rows.append(f"{n} sha256={hashlib.sha256(body.encode()).hexdigest()} first={ids[0]} last={ids[n - 1]}")
        print("wrote", p, n, "ids")
    with open(out / "ids.manifest.txt", "w", encoding="ascii", newline="\n") as fh:
        fh.write("\n".join(rows) + f"\ncorpus_ids_total {len(ids)} chars {chars}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
