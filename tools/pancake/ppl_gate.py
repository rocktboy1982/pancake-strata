#!/usr/bin/env python3
"""ppl_gate.py - the perplexity gate (A-N, architecture item B7): PPL on 8 x 4096-token blocks per corpus (English, French, code), delta against a reference pack.

A weight-quality gate for pack changes (hybrid packs, requants), NOT an ECAP / verify-cap gate: the verify windows are not exercised (token forcing and
--kld-eval never exercise them either; see verify_run.window_kl_spec).  Method after the Avalon README (THIRD-PARTY: IQ3_S ISTA 1.469 / 3.932 / 1.338 against a
hybrid 1.443 / 3.857 / 1.331; those numbers are the author's, quant-confounded, and are NOT a reference for this tool).

It reuses the engine's existing scoring path and writes nothing new into the engine: terminal/tools/force_check.py `score --path prompt` reads each block as ONE prompt
through the windows with STRATA_LOGPOS (FP32 head logits of every position) and writes one TSV line per position: position, forced token id, log p(forced token), ...
(the same TSV quality_gate.py / force_check.py `check` read).  Perplexity = exp(-mean log p(token_i | tokens_<i)) over the positions of the blocks (token weighted per
corpus; per-block values reported too).  The first position of a block has no context and is scored as the block's prompt: it is never counted (positions 1..N-1).

The corpora live OUTSIDE the repo (public-domain text and repo code are the intent; nothing private, nothing committed here): this script takes PATHS.  A corpus file is
TOKEN IDS of the model under test (the engine takes ids; tokenise with the model's own tokenizer first): a JSON list, {"ids": [...]}, or comma / whitespace separated
integers (the force_check.py `cut` id-file format).  Blocks are consecutive, non-overlapping, 4096 ids each, from --offset (default 0): the same ids for every arm.

    ppl_gate.py set --corpus english=EN.ids --corpus french=FR.ids --corpus code=CODE.ids --out DIR [--blocks 8 --size 4096 --offset 0 --vocab 248320]
        -> DIR/ppl-set.json (a force_check set: 8 items per corpus, prompt = first id, cont = the rest, kind = corpus name) with the sha1 of every block
    ppl_gate.py score CONFIG DIR/ppl-set.json OUT.tsv [--go] [--env K=V ...]
        the force_check.py score command (one engine start, all 24 blocks); without --go it prints the command and stops
    ppl_gate.py report OUT.tsv [--ref REF.json ...] [--json OUT.json] [--min-positions 0.99]
        per-corpus PPL (and per block), delta % against REF (a report.json of this tool, or {"english": 5.3, ...}); a second --ref gives the noise floor of the reference
    ppl_gate.py run SPEC --out DIR --set DIR/ppl-set.json [--go]
        the same blocks through every arm of a spec (the first arm = the reference, scored twice for the floor); without --go the plan only
Void-run guards of the report: positions per block below --min-positions of the block, a position whose token is not the set's, a duplicated position, a non-finite
or positive log-probability: the report says VOID and gives no PPL for that corpus.  Exit 0 report written, 1 problems, 2 usage.
"""
import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FORCE_CHECK = ROOT / "terminal" / "tools" / "force_check.py"
VOCAB = 248320            # quality_gate.VOCAB: ids must be below this (the Qwen3.x tokenizer); --vocab overrides for another model
BLOCKS, SIZE = 8, 4096
CORPORA = ("english", "french", "code")


def load_ids(path):
    """Token ids of a corpus file: JSON list, {"ids": [...]}, or integers separated by commas / whitespace."""
    text = Path(path).read_text(encoding="utf-8-sig").strip()
    if text[:1] in "[{":
        d = json.loads(text)
        d = d["ids"] if isinstance(d, dict) else d
    else:
        d = [int(x) for x in re.split(r"[,\s]+", text) if x]
    if not all(isinstance(x, int) and not isinstance(x, bool) for x in d):
        raise ValueError(f"{path}: not a list of integer token ids")
    return d


def cut_blocks(ids, blocks=BLOCKS, size=SIZE, offset=0, vocab=VOCAB):
    """`blocks` consecutive non-overlapping blocks of `size` ids from `offset`; ValueError when the corpus is too short or an id is out of range."""
    need = offset + blocks * size
    if len(ids) < need:
        raise ValueError(f"{len(ids)} ids, need {need} ({blocks} x {size} from offset {offset})")
    out = [ids[offset + i * size: offset + (i + 1) * size] for i in range(blocks)]
    bad = [x for b in out for x in b if not 0 <= x < vocab]
    if bad:
        raise ValueError(f"id {bad[0]} outside 0..{vocab - 1}")
    return out


def build_set(corpora, blocks=BLOCKS, size=SIZE, offset=0, vocab=VOCAB):
    """corpora: {name: ids} -> a force_check set (items prompt = [first id], cont = the rest) plus the 'ppl' manifest (sha1 of each block, for the record)."""
    items, manifest = [], {}
    for name, ids in corpora.items():
        bl = cut_blocks(ids, blocks, size, offset, vocab)
        manifest[name] = {"offset": offset, "blocks": blocks, "size": size, "sha1": [hashlib.sha1(",".join(map(str, b)).encode()).hexdigest()[:16] for b in bl]}
        for i, b in enumerate(bl):
            items.append({"id": f"{name}-{i}", "kind": name, "prompt": b[:1], "cont": b[1:]})
    return {"items": items, "ppl": manifest}


def read_tsv(tsv, meta=None):
    """-> {item id: [(position, token, logp), ...]} from a force_check score TSV (+ its .meta.json), plus {item id: kind}.  Raises ValueError on a position whose
    scored token is not the one the set holds at position + 1."""
    meta = meta or json.loads(Path(str(tsv) + ".meta.json").read_text())
    lines = Path(tsv).read_text().splitlines()
    rows, kinds = {}, {}
    for it in meta["items"]:
        ids, got = it["ids"], []
        for ln in lines[it["first_line"]:it["end_line"]]:
            f = ln.split("\t")
            pos, tgt, lp = int(f[0]), int(f[1]), float(f[2])
            if pos + 1 >= len(ids):
                continue
            if ids[pos + 1] != tgt:
                raise ValueError(f"{it['id']}: the line for position {pos} scores token {tgt}, the set has {ids[pos + 1]}")
            got.append((pos, tgt, lp))
        rows[it["id"]], kinds[it["id"]] = got, it["kind"]
    return rows, kinds


def block_problems(item_id, rows, size, min_frac):
    """Void-run guards of one block -> [problem]."""
    probs = []
    pos = [r[0] for r in rows]
    if len(set(pos)) != len(pos):
        probs.append(f"{item_id}: {len(pos) - len(set(pos))} duplicated position(s)")
    want = size - 1
    if len(set(pos)) < min_frac * want:
        probs.append(f"{item_id}: {len(set(pos))} positions scored of {want} (partial scoring: the prompt took the batched path, or the engine stopped)")
    if any((not math.isfinite(r[2])) or r[2] > 1e-6 for r in rows):
        probs.append(f"{item_id}: a non-finite or positive log-probability")
    return probs


def ppl_report(rows, kinds, size=SIZE, min_frac=0.99):
    """{corpus: {ppl, blocks: [per-block ppl], tokens, problems}}.  A corpus with a problem gets ppl None (VOID)."""
    out = {}
    for iid, rs in rows.items():
        c = out.setdefault(kinds[iid], {"blocks": [], "tokens": 0, "problems": [], "_sum": 0.0})
        probs = block_problems(iid, rs, size, min_frac)
        c["problems"] += probs
        if rs:
            uniq = {r[0]: r[2] for r in rs}
            lp = list(uniq.values())
            c["blocks"].append(round(math.exp(-sum(lp) / len(lp)), 4))
            c["tokens"] += len(lp)
            c["_sum"] += sum(lp)
    for c in out.values():
        c["ppl"] = None if c["problems"] or not c["tokens"] else round(math.exp(-c.pop("_sum") / c["tokens"]), 4)
        c.pop("_sum", None)
        c["state"] = "VOID" if c["ppl"] is None else "OK"
    return out


def load_ref(path):
    """{corpus: ppl} from a report.json of this tool or a plain {"english": 5.3, ...}."""
    d = json.loads(Path(path).read_text())
    d = d.get("corpora", d)
    return {k: (v["ppl"] if isinstance(v, dict) else v) for k, v in d.items()}


def add_deltas(report, refs):
    """delta_pct of every corpus against refs[0]; with a second reference scoring, floor_pct = |ref1 / ref2 - 1| (the noise of the reference itself)."""
    for name, c in report.items():
        if not refs or c["ppl"] is None or refs[0].get(name) is None:
            continue
        c["ref_ppl"] = refs[0][name]
        c["delta_pct"] = round((c["ppl"] / refs[0][name] - 1) * 100, 3)
        if len(refs) > 1 and refs[1].get(name):
            c["floor_pct"] = round(abs(refs[0][name] / refs[1][name] - 1) * 100, 3)
    return report


def report_text(report):
    lines = ["corpus      state  tokens   ppl        blocks (ppl each)                          ref       delta %   floor %"]
    for name, c in report.items():
        lines.append(f"{name:11s} {c['state']:5s} {c['tokens']:7d}  {c['ppl'] if c['ppl'] is not None else '-':<9}  {c['blocks']}  "
                     f"{c.get('ref_ppl', '-')}  {c.get('delta_pct', '-')}  {c.get('floor_pct', '-')}")
        lines += [f"    PROBLEM {p}" for p in c["problems"]]
    return "\n".join(lines) + "\n"


def score_command(config, set_path, tsv, env=()):
    cmd = [sys.executable, str(FORCE_CHECK), "score", str(config), str(set_path), str(tsv), "--path", "prompt"]
    for e in env:
        cmd += ["--env", e]
    return cmd


def cmd_set(a):
    corpora = {}
    for spec in a.corpus:
        name, _, path = spec.partition("=")
        if not path:
            print(f"ppl_gate: --corpus NAME=PATH (got {spec!r})", file=sys.stderr)
            return 2
        corpora[name] = load_ids(path)
    try:
        st = build_set(corpora, a.blocks, a.size, a.offset, a.vocab)
    except ValueError as e:
        print(f"ppl_gate: {e}", file=sys.stderr)
        return 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ppl-set.json").write_text(json.dumps(st, separators=(",", ":")))
    desc = ", ".join("%s %d x %d" % (k, v["blocks"], v["size"]) for k, v in st["ppl"].items())
    print(f"{out / 'ppl-set.json'}: {len(st['items'])} blocks ({desc})")
    return 0


def cmd_score(a):
    cmd = score_command(a.config, a.set, a.out, a.env or ())
    print(" ".join(cmd))
    if not a.go:
        print("plan only (no --go): no engine was started")
        return 0
    return subprocess.run(cmd, cwd=ROOT).returncode


def cmd_report(a):
    try:
        rows, kinds = read_tsv(a.tsv)
    except (OSError, ValueError) as e:
        print(f"ppl_gate: {e}", file=sys.stderr)
        return 1
    size = a.size
    rep = add_deltas(ppl_report(rows, kinds, size, a.min_positions), [load_ref(r) for r in a.ref or []])
    sys.stdout.write(report_text(rep))
    if a.json:
        Path(a.json).write_text(json.dumps({"tsv": str(a.tsv), "size": size, "corpora": rep}, indent=1) + "\n")
    return 1 if any(c["state"] == "VOID" for c in rep.values()) else 0


def cmd_run(a):
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8-sig"))
    arms = list(spec["arms"])
    base = spec["base"] if Path(spec["base"]).is_absolute() else str(ROOT / spec["base"])
    out = Path(a.out)
    plan = [(arms[0], "a"), (arms[0], "b")] + [(x, "") for x in arms[1:]]
    for arm, tag in plan:
        env = [f"{k}={v}" for k, v in ((spec["arms"][arm].get("env")) or {}).items()]
        tsv = out / f"{arm}{'-' + tag if tag else ''}.tsv"
        cmd = score_command(base, a.set, tsv, env)
        print(f"{arm}{' (' + tag + ')' if tag else ''}: " + " ".join(cmd))
        if a.go:
            out.mkdir(parents=True, exist_ok=True)
            if subprocess.run(cmd, cwd=ROOT).returncode:
                print(f"  {arm}: scoring FAILED")
    if not a.go:
        print("plan only (no --go): no engine was started; every arm needs its own preflight (verify_run.py preflight): a quality-gate-style runner that hardcodes "
              "LD_LIBRARY_PATH would put a 10.2 arm on the 10.0 libraries")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("set")
    p.add_argument("--corpus", action="append", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--blocks", type=int, default=BLOCKS)
    p.add_argument("--size", type=int, default=SIZE)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--vocab", type=int, default=VOCAB)
    p = sp.add_parser("score")
    p.add_argument("config")
    p.add_argument("set")
    p.add_argument("out")
    p.add_argument("--env", action="append")
    p.add_argument("--go", action="store_true")
    p = sp.add_parser("report")
    p.add_argument("tsv")
    p.add_argument("--ref", action="append")
    p.add_argument("--json")
    p.add_argument("--size", type=int, default=SIZE)
    p.add_argument("--min-positions", type=float, default=0.99)
    p = sp.add_parser("run")
    p.add_argument("spec")
    p.add_argument("--out", required=True)
    p.add_argument("--set", required=True)
    p.add_argument("--go", action="store_true")
    a = ap.parse_args(argv)
    return {"set": cmd_set, "score": cmd_score, "report": cmd_report, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
