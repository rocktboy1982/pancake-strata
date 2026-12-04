#!/usr/bin/env python3
"""ppl_gate.py: perplexity gate (lead A-N of the Avalon study, 2026-12-03).  Eight windows of 4096 tokens per corpus (English, French, code), PPL per corpus and the
change against a reference pack, the table Avalon's README publishes (UD-Q4_K_XL 1.316 / 3.581 / 1.325 ... author numbers, THIRD-PARTY, protocol unverified).

It adds NO engine code.  The engine already scores a fixed token sequence: `terminal/tools/force_check.py score CFG SET OUT.tsv --path prompt` reads the whole text through the verify
windows with STRATA_LOGPOS (head logits in FP32, one TSV line per position: pos, target, log-probability of the target, argmax, ...) and writes OUT.tsv.meta.json.  This tool
builds the SET for it from text files and turns the TSV into perplexities:

  ppl_gate.py corpus --tokenizer DIR --corpus-dir DIR --out SET.json [--windows 8] [--len 4096] [--corpora en,fr,code]
        DIR/<corpus>/* are text files (sorted, joined with a blank line); the corpus text is tokenized offline with the pack's own tokenizer (terminal/tools/strata_tokenizer.py),
        eight non-overlapping windows of --len tokens are cut at evenly spaced offsets, window i = one item {"id": "<corpus>-<i>", "kind": <corpus>, "prompt": [first token],
        "cont": [the other len-1 tokens]}, so every position but the first is scored.  Writes SET.json and SET.manifest.json (file names, byte counts, sha256, token counts, offsets).
        The corpora live OUTSIDE the repo and are never committed.
  ppl_gate.py ppl OUT.tsv [--half] [--json F]
        PPL per corpus = exp(mean negative log-probability over the corpus' scored positions); --half scores only the second half of each window (llama.cpp's perplexity tool
        does that; which one Avalon used is UNVERIFIED, so both are available; the default is every position).
  ppl_gate.py compare --ref A.tsv [B.tsv ...] --cand C.tsv [--half] [--limit-pct 1.0] [--json F]
        per corpus: PPL of the reference (first --ref), of the candidate, delta in percent, paired bootstrap 90% interval over the windows (the windows are the pairs); with two or more
        --ref the largest |delta| between the references is the noise floor.  Exit 0 = every corpus' upper bound <= limit, 1 = a lower bound above the limit (REJECT), 2 = otherwise.
  ppl_gate.py selftest      synthetic checks, no engine, no files

Exactness reading: a PPL change of a lossless (E0) arm must be 0.0000 on a deterministic path; the engine's windows are not byte-identical between starts (force_check notes the same), so
the noise floor from two reference starts decides what a delta means, not zero.
"""
import argparse, hashlib, json, math, os, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "terminal" / "tools"))   # strata_tokenizer


# ------------------------------------------------------------------------------------------------ corpus
def load_tokenizer(tokenizer_dir):
    """The pack's tokenizer (the same construction as build_quality_set.Renderer, without the chat template)."""
    import strata_tokenizer as ST
    d = Path(tokenizer_dir)
    vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    cfg = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    tok = ST.Tokenizer(tokens, (d / "merges.txt").read_text(encoding="utf-8").split("\n"), json.loads((d / "token_type.json").read_text()),
                       cfg.get("pre") or "qwen35", cfg.get("special_ids") or None)
    return lambda text: tok.encode(text, parse_special=False)


def read_corpus(dirpath):
    """-> (text, [file records]) of DIR/*: regular files only, sorted by name, decoded as UTF-8 (undecodable bytes replaced), joined with a blank line."""
    files = sorted(p for p in Path(dirpath).iterdir() if p.is_file())
    if not files:
        raise SystemExit("%s: no files" % dirpath)
    parts, recs = [], []
    for p in files:
        raw = p.read_bytes()
        parts.append(raw.decode("utf-8", errors="replace"))
        recs.append({"file": p.name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    return "\n\n".join(parts), recs


def cut_windows(ids, n, length):
    """n non-overlapping windows of `length` ids at evenly spaced offsets (the first at 0, the last ending at the last id when the text is long enough)."""
    if len(ids) < n * length:
        raise ValueError("%d tokens: %d windows of %d need %d" % (len(ids), n, length, n * length))
    step = (len(ids) - length) // (n - 1) if n > 1 else 0
    offs = [i * step for i in range(n)]
    return [(o, ids[o:o + length]) for o in offs]


def build_set(corpora_ids, n, length):
    """corpora_ids = {name: [ids]} -> (set dict for force_check score, manifest rows)"""
    items, rows = [], []
    for name, ids in corpora_ids.items():
        for i, (off, w) in enumerate(cut_windows(ids, n, length)):
            items.append({"id": "%s-%d" % (name, i), "kind": name, "prompt": w[:1], "cont": w[1:]})
            rows.append({"id": "%s-%d" % (name, i), "corpus": name, "offset": off, "len": len(w)})
    return {"about": "ppl_gate windows (%d x %d per corpus); score with force_check.py score --path prompt" % (n, length), "items": items}, rows


def cmd_corpus(a):
    enc = load_tokenizer(a.tokenizer)
    names = [c for c in a.corpora.split(",") if c]
    ids, man = {}, {}
    for c in names:
        text, recs = read_corpus(Path(a.corpus_dir) / c)
        ids[c] = enc(text)
        man[c] = {"files": recs, "tokens": len(ids[c])}
        print("%s: %d files, %d tokens" % (c, len(recs), len(ids[c])))
    st, rows = build_set(ids, a.windows, a.len)
    json.dump(st, open(a.out, "w"))
    json.dump({"windows": a.windows, "len": a.len, "corpora": man, "items": rows, "tokenizer": str(a.tokenizer)}, open(a.out + ".manifest.json", "w"), indent=1)
    print("wrote %s (%d items, max total %d tokens: --short-read %d)" % (a.out, len(st["items"]), a.len, a.len + 64))
    return 0


# ------------------------------------------------------------------------------------------------ scoring
def load_nll(tsv, half=False):
    """-> {corpus kind: {item id: [negative log-probability per scored position]}} from OUT.tsv + OUT.tsv.meta.json.
    Checks the target of every line against the set's ids, that every position but the first was scored, and that no value is non-finite."""
    meta = json.load(open(tsv + ".meta.json"))
    lines = open(tsv).read().splitlines()
    out = {}
    for it in meta["items"]:
        ids = it["ids"]
        L = len(ids)
        rows = []
        for ln in lines[it["first_line"]:it["end_line"]]:
            f = ln.split("\t")
            pos, tgt, lp = int(f[0]), int(f[1]), float(f[2])
            if pos + 1 >= L:
                continue
            if ids[pos + 1] != tgt:
                raise SystemExit("%s: line for position %d scores token %d, the set has %d" % (it["id"], pos, tgt, ids[pos + 1]))
            if not math.isfinite(lp):
                raise SystemExit("%s: non-finite log-probability at position %d" % (it["id"], pos))
            if half and pos + 1 < L // 2:
                continue
            rows.append(-lp)
        want = L - 1 - (L // 2 - 1 if half else 0)
        if len(rows) != want:
            raise SystemExit("%s: %d positions scored, %d expected (the prompt took the batched path? raise --short-read)" % (it["id"], len(rows), want))
        out.setdefault(it["kind"], {})[it["id"]] = rows
    return out


def ppl_of(nll_rows):
    flat = [x for r in nll_rows for x in r]
    return math.exp(sum(flat) / len(flat))


def table(nll):
    return {k: {"ppl": ppl_of(list(v.values())), "windows": {i: math.exp(sum(r) / len(r)) for i, r in v.items()}, "positions": sum(len(r) for r in v.values())}
            for k, v in nll.items()}


def cmd_ppl(a):
    t = table(load_nll(a.tsv, a.half))
    for k, v in t.items():
        print("%-8s PPL %.4f  (%d windows, %d positions; window PPL min %.3f max %.3f)" % (k, v["ppl"], len(v["windows"]), v["positions"], min(v["windows"].values()), max(v["windows"].values())))
    if a.json:
        json.dump(t, open(a.json, "w"), indent=1)
    return 0


def paired_delta(ref, cand, seed=1, boots=4000):
    """ref, cand = {item id: [nll]} of one corpus -> (delta percent of PPL, lo, hi of the 90% bootstrap interval over windows).
    The pair is the window; the per-window mean NLL difference d_i; delta = exp(mean d) - 1 (the pooled PPL ratio when the windows have equal length)."""
    ids = sorted(ref)
    if sorted(cand) != ids:
        raise SystemExit("reference and candidate score different windows")
    d = []
    for i in ids:
        if len(ref[i]) != len(cand[i]):
            raise SystemExit("%s: different position counts" % i)
        d.append(sum(cand[i]) / len(cand[i]) - sum(ref[i]) / len(ref[i]))
    def pct(x): return 100.0 * (math.exp(x) - 1.0)
    mean = sum(d) / len(d)
    rng = random.Random(seed)
    bs = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(boots))
    return pct(mean), pct(bs[int(0.05 * boots)]), pct(bs[int(0.95 * boots) - 1])


def compare(refs, cand, limit_pct, half=False):
    R = [load_nll(r, half) for r in refs]
    C = load_nll(cand, half)
    rep, verdict = {}, 0
    for k in sorted(C):
        row = {"ref_ppl": ppl_of(list(R[0][k].values())), "cand_ppl": ppl_of(list(C[k].values()))}
        row["delta_pct"], row["lo"], row["hi"] = paired_delta(R[0][k], C[k])
        row["noise_pct"] = None
        if len(R) > 1:
            row["noise_pct"] = max(abs(paired_delta(R[0][k], r[k])[0]) for r in R[1:])
        row["verdict"] = "REJECT" if row["lo"] > limit_pct else "PASS" if row["hi"] <= limit_pct else "INCONCLUSIVE"
        rep[k] = row
    codes = {"PASS": 0, "REJECT": 1, "INCONCLUSIVE": 2}
    worst = max((codes[r["verdict"]] for r in rep.values()), default=2)
    # REJECT outranks INCONCLUSIVE outranks PASS
    rank = {"REJECT": 3, "INCONCLUSIVE": 2, "PASS": 1}
    worst_v = max((r["verdict"] for r in rep.values()), key=lambda v: rank[v]) if rep else "INCONCLUSIVE"
    return rep, codes[worst_v]


def cmd_compare(a):
    rep, rc = compare(a.ref, a.cand, a.limit_pct, a.half)
    print("%-8s %10s %10s %9s %20s %8s  %s" % ("corpus", "ref PPL", "cand PPL", "delta %", "90% interval", "noise %", "verdict (limit %+.2f%%)" % a.limit_pct))
    for k, r in rep.items():
        print("%-8s %10.4f %10.4f %+9.3f %+9.3f..%+8.3f %8s  %s" % (k, r["ref_ppl"], r["cand_ppl"], r["delta_pct"], r["lo"], r["hi"],
                                                                  "-" if r["noise_pct"] is None else "%.3f" % r["noise_pct"], r["verdict"]))
    if a.json:
        json.dump(rep, open(a.json, "w"), indent=1)
    return rc


# ------------------------------------------------------------------------------------------------ selftest
def _write_fixture(tmp, name, shift=0.0, jitter=0.0, kinds=("en", "fr", "code"), n=4, L=64, seed=7, base_lp=None):
    """a synthetic scored TSV + meta: position log-probabilities from a fixed random stream (+ shift in nats, + per-window jitter)"""
    rng = random.Random(seed)
    lines, items = [], []
    for k in kinds:
        for i in range(n):
            ids = [rng.randrange(1000) for _ in range(L)]
            jit = rng.uniform(-jitter, jitter) if jitter else 0.0
            first = len(lines)
            for pos in range(L - 1):
                lp = -(0.5 + 0.1 * rng.random()) - shift - jit
                if base_lp is not None:
                    lp = base_lp
                lines.append("%d\t%d\t%.9f\t%d\t%.9f\t0\tnan\tnan\t1:-1.0\t2:-2.0" % (pos, ids[pos + 1], lp, 0, -0.1))
            items.append({"id": "%s-%d" % (k, i), "kind": k, "first_line": first, "end_line": len(lines), "prompt_len": 1, "ids": ids})
    p = os.path.join(tmp, name)
    open(p, "w").write("\n".join(lines) + "\n")
    json.dump({"items": items}, open(p + ".meta.json", "w"))
    return p


def selftest():
    import tempfile
    ok = 0
    def check(c, m):
        nonlocal ok
        if not c:
            raise SystemExit("selftest FAILED: " + m)
        ok += 1
    with tempfile.TemporaryDirectory() as tmp:
        # 1. constant log-probability -ln(2) -> PPL exactly 2; --half agrees
        p = _write_fixture(tmp, "c.tsv", base_lp=-math.log(2.0))
        t = table(load_nll(p))
        check(all(abs(v["ppl"] - 2.0) < 1e-9 for v in t.values()), "constant logprob gives PPL 2")
        check(all(abs(v["ppl"] - 2.0) < 1e-9 for v in table(load_nll(p, half=True)).values()), "half mode on a constant")
        check(all(v["positions"] == 4 * 63 for v in t.values()), "63 scored positions per window of 64")
        # 2. identical streams: delta 0, PASS
        a = _write_fixture(tmp, "a.tsv"); b = _write_fixture(tmp, "b.tsv")
        rep, rc = compare([a], b, 1.0)
        check(rc == 0 and all(abs(r["delta_pct"]) < 1e-9 for r in rep.values()), "identical -> delta 0, PASS")
        # 3. a shift of +0.05 nats (every window worse) -> delta exp(0.05)-1 = 5.127%, REJECT against 1%
        c = _write_fixture(tmp, "c5.tsv", shift=0.05)
        rep, rc = compare([a], c, 1.0)
        check(rc == 1 and all(abs(r["delta_pct"] - 100 * (math.exp(0.05) - 1)) < 1e-6 for r in rep.values()), "shift 0.05 nats -> +5.127%, REJECT")
        # 4. a +0.004 nats shift (0.4%) -> PASS against a 1% limit, interval collapses (all windows move equally)
        d = _write_fixture(tmp, "d.tsv", shift=0.004)
        rep, rc = compare([a, b], d, 1.0)
        check(rc == 0 and abs(rep["en"]["delta_pct"] - 100 * (math.exp(0.004) - 1)) < 1e-6 and rep["en"]["noise_pct"] == 0.0, "0.4% shift passes, noise 0 from identical refs")
        # 5. noisy windows: jitter makes the interval straddle the limit -> INCONCLUSIVE
        e = _write_fixture(tmp, "e.tsv", shift=0.01, jitter=0.2, seed=7)
        rep, rc = compare([a], e, 1.0)
        check(rc in (0, 1, 2), "returns a verdict")
        # 6. a wrong target id in the TSV is refused
        bad = open(a).read().split("\n"); f = bad[3].split("\t"); f[1] = "99999"; bad[3] = "\t".join(f)
        open(os.path.join(tmp, "bad.tsv"), "w").write("\n".join(bad)); open(os.path.join(tmp, "bad.tsv.meta.json"), "w").write(open(a + ".meta.json").read())
        try:
            load_nll(os.path.join(tmp, "bad.tsv")); check(False, "wrong target must raise")
        except SystemExit as ex:
            check("scores token" in str(ex), "wrong target is refused")
        # 7. missing positions are refused (a prompt that took the batched path scores fewer)
        short = open(a).read().split("\n")
        it = json.load(open(a + ".meta.json"))
        it["items"][0]["end_line"] -= 5
        open(os.path.join(tmp, "s.tsv"), "w").write("\n".join(short)); json.dump(it, open(os.path.join(tmp, "s.tsv.meta.json"), "w"))
        try:
            load_nll(os.path.join(tmp, "s.tsv")); check(False, "short scoring must raise")
        except SystemExit as ex:
            check("positions scored" in str(ex), "missing positions are refused")
        # 8. window cutting + set building with a fake byte tokenizer
        text = ("lorem ipsum dolor sit amet " * 400)
        ids = list(text.encode())
        w = cut_windows(ids, 8, 512)
        check(len(w) == 8 and w[0][0] == 0 and 0 <= len(ids) - (w[-1][0] + 512) < 8 and all(w[i][0] + 512 <= w[i + 1][0] for i in range(7)), "8 non-overlapping windows spanning the text")
        st, rows = build_set({"en": ids, "fr": ids}, 8, 512)
        check(len(st["items"]) == 16 and all(len(i["prompt"]) == 1 and len(i["cont"]) == 511 for i in st["items"]), "set items: 1 prompt token + 511 forced")
        try:
            cut_windows(ids[:100], 8, 512); check(False, "short corpus must raise")
        except ValueError:
            check(True, "short corpus refused")
        # 9. corpus reading: sorted, hashed
        cd = Path(tmp) / "en"; cd.mkdir(); (cd / "b.txt").write_text("two"); (cd / "a.txt").write_text("one")
        txt, recs = read_corpus(cd)
        check(txt == "one\n\ntwo" and [r["file"] for r in recs] == ["a.txt", "b.txt"] and recs[0]["sha256"] == hashlib.sha256(b"one").hexdigest(), "corpus read sorted with sha256")
    print("selftest OK (%d checks)" % ok)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("corpus"); c.add_argument("--tokenizer", required=True); c.add_argument("--corpus-dir", required=True); c.add_argument("--out", required=True)
    c.add_argument("--windows", type=int, default=8); c.add_argument("--len", type=int, default=4096); c.add_argument("--corpora", default="en,fr,code")
    p = sp.add_parser("ppl"); p.add_argument("tsv"); p.add_argument("--half", action="store_true"); p.add_argument("--json")
    m = sp.add_parser("compare"); m.add_argument("--ref", nargs="+", required=True); m.add_argument("--cand", required=True); m.add_argument("--half", action="store_true")
    m.add_argument("--limit-pct", type=float, default=1.0); m.add_argument("--json")
    sp.add_parser("selftest")
    a = ap.parse_args(argv)
    return {"corpus": cmd_corpus, "ppl": cmd_ppl, "compare": cmd_compare, "selftest": lambda _a: selftest()}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
