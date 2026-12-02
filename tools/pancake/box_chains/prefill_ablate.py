#!/usr/bin/env python3
"""prefill_ablate.py - spec writer, block slicer and table for bench-prefill-ablate.v1.sh (T-1221): which flags / groups of the
`updated` arm carry its prompt tok/s gain over stock upstream v0.2.16 (prefill only, gfx1100).

  prefill_ablate.py spec  --race final-long.json --table-path T --out-dir bench/specs [--up EXE] [--us EXE] [--base CONFIG]
      writes 360-prefill-ablate-loo.json (stage A: leave-one-out of 8 coarse groups from the full `updated` arm of the final race, T-1030),
      361-prefill-ablate-add.json (stage B: add-one-from-stock on the build-us binary with the stock config, plus stock and stock+table),
      362-prefill-ablate-split.json (stage C: single groups / flags inside the coarse groups, run only for the groups stage A or B flags).
      Each spec holds every arm plus `ablate_blocks`: the arm names of each block in start order, a base start after every 2 arms (AGENTS.md
      flag protocol rule 2: blocks of <= 4 arms, `<base>`, a, a, `<base>-m1`, a, a, `<base>-late`).
  prefill_ablate.py blocks SPEC.json --out-dir DIR [--only g1,g2]
      writes one abtest spec per block (DIR/<stem>-b01.json ...) and prints their names; --only keeps the blocks that hold one of those arms.
  prefill_ablate.py table --jsonl FILE [FILE...] [--base full] [--kind loo|add]
      per arm and case (long1k, long3k, long64k): mean prompt tok/s of the clean starts, the effect against the mean of the base starts next to it
      in the same round (loo: gain of having the group ON = base / arm - 1; add: arm / base - 1), spread of the paired deltas, n.
  prefill_ablate.py selftest

The metric is `prompt_tps`, the engine's own log line for ONE cold prompt (the unique first line of every case keeps each read cold).
Arms start from the race's `updated` arm exactly (env and args, values as in T-1030); a leave-one-out arm DELETES the group's keys (the engine
default or the plain-upstream config's value takes over: the 'minus' semantic of sweep.py).  POOL_FUSE_PHASES is out of the full arm (owner
order T-1197, GATED) and is an arm of the split spec only.  Exactness is not part of this test (speed attribution; the lossy list is T-1029 / T-1032)."""
import argparse
import copy
import json
import math
import os
import statistics
import sys

CASES = ("long1k", "long3k", "long64k")
EXCLUDED = {"STRATA_POOL_FUSE_PHASES": "owner order T-1197: GATED, out of every updated-arm definition; own arm in spec 362"}

# fine groups: every key of the race arm lands in exactly one (checked by `spec`); the value is the group name
FINE = {
    "table": ["STRATA_HIPBLASLT_TUNING"],
    "rdna-gr": ["STRATA_GR_RDNA", "STRATA_GR_RDNA_Q8", "STRATA_GR_RDNA_A8", "STRATA_GR_INJ_UP", "STRATA_GR_FUSED"],
    "rdna-q6k-mmvq": ["STRATA_RDNA_Q6K", "STRATA_RDNA_MMVQ_WAVE"],
    "pf-gemm": ["STRATA_PF_GEMM", "STRATA_PF_PAD", "STRATA_HIP_WMMA", "STRATA_SELECT_WMMA"],
    "pf-moe": ["STRATA_PF_FUSED", "STRATA_PF_F16", "STRATA_QFUSE", "STRATA_PF_BK64"],
    "pf-hc": ["STRATA_HC_UPMIX", "STRATA_PF_HCDOWN", "STRATA_PF_HC_REGION", "STRATA_HC_Q8"],
    "pf-attn": ["STRATA_PROMPT_ATTN_IMMA", "STRATA_PA_FAST", "STRATA_QSA_ROWS", "STRATA_ATTN_MERGE_V2", "STRATA_ATTN_V3", "STRATA_ATTN_DAILY", "STRATA_NORM_ROPE"],
    "gdn": ["STRATA_GDN_HEAD", "STRATA_GDN_CHUNKED", "STRATA_GDN_PP", "STRATA_GDN_CONVL2", "STRATA_GDN_NOY", "STRATA_FUSE_CONVAB"],
    "staging": ["STRATA_PF_GROUP_SCRATCH", "STRATA_PREFILL_RING", "STRATA_STAGER_RING", "STRATA_PREFILL_HELP", "STRATA_SH_STREAM", "STRATA_SH_FORK_LATE", "STRATA_STAGE_TRIM"],
    "cpu-share": ["STRATA_PREFILL_CPU_SHARE", "STRATA_PREFILL_CPU_SHARE_MAX", "STRATA_PREFILL_AUTO_MAX"],
    "placement": ["--expert-profile", "--adapt-swaps", "--pool-affinity", "--pcie-frac", "STRATA_ADAPT_OVERLAP"],
    "datapath": ["STRATA_KV_PREFETCH", "STRATA_KV_HOST_DMA", "STRATA_EMB_REUSE_ACCOUNT", "GPU_MAX_HW_QUEUES", "STRATA_ENGINE_NICE",
                 "--conversation-cache-mib", "--conversation-cache-min-tokens"],
    "rest": ["STRATA_ROUTE_TAIL_SKIP", "STRATA_EXPDEC", "STRATA_EXPDEC_DOWN", "STRATA_EXCHANGE_ROTATE", "STRATA_VERIFY_QDEDUP", "STRATA_VERIFY_ECAP",
             "STRATA_VERIFY_ECAP_MIN_ROWS", "STRATA_HEAD_MIX_MULTI", "STRATA_MTP_TOP2", "STRATA_COMBINE_CPU", "STRATA_WAIT_FUSE", "STRATA_ROUTE_PUBLISH",
             "STRATA_NO_MULTI_GR", "STRATA_OLD_Q80_SCALED", "STRATA_SMALL_UNR", "STRATA_TOPK_ACTIVE_ANY", "STRATA_TSUM", "STRATA_XN_F16"],
}
# stage A: 8 coarse groups (the fine groups merged); stage C splits the coarse ones back
COARSE = {
    "table": ["table"],
    "rdna-kernels": ["rdna-gr", "rdna-q6k-mmvq"],
    "pf-kernels": ["pf-gemm", "pf-moe", "pf-hc", "pf-attn"],
    "gdn": ["gdn"],
    "staging": ["staging"],
    "cpu-share": ["cpu-share"],
    "placement-data": ["placement", "datapath"],
    "rest": ["rest"],
}
PREFILL_COARSE = [g for g in COARSE if g != "rest"]   # the groups that can plausibly act on a prompt (rest = decode / CPU-pool keys, a by-reading assumption: its LOO arm is the control)


def keys_of(groups, fine=FINE):
    out = []
    for g in groups:
        out += fine[g]
    return out


def split_arm(full, keys):
    """a copy of arm `full` without the given keys (env and args; a '--name' key is an args key)."""
    a = copy.deepcopy(full)
    for k in keys:
        (a.setdefault("args", {}) if k.startswith("--") else a.setdefault("env", {})).pop(k, None)
    for part in ("env", "args"):
        if part in a and not a[part]:
            del a[part]
    return a


def only_keys(full, keys):
    """an arm that holds ONLY the given keys of `full` (same exe)."""
    a = {"exe": full["exe"]}
    for k in keys:
        part = "args" if k.startswith("--") else "env"
        src = full.get(part, {})
        if k in src:
            a.setdefault(part, {})[k] = src[k]
    return a


def check_partition(full):
    have = set(full.get("env", {})) | set(full.get("args", {}))
    seen = {}
    for g, ks in FINE.items():
        for k in ks:
            if k in seen:
                raise SystemExit(f"key {k} is in two groups: {seen[k]} and {g}")
            seen[k] = g
    missing = sorted(have - set(seen) - set(EXCLUDED))
    extra = sorted(set(seen) - have)
    if missing:
        raise SystemExit("keys of the race arm in no group: " + ", ".join(missing))
    if extra:
        raise SystemExit("group keys the race arm does not set: " + ", ".join(extra))


def layout(base, arms, per_block=4):
    """block layouts: [base, a, a, base-m1, a, a, base-late], at most `per_block` arms each (AGENTS.md flag protocol rule 2)."""
    blocks = []
    for i in range(0, len(arms), per_block):
        chunk = arms[i:i + per_block]
        seq = [base]
        for j, a in enumerate(chunk):
            seq.append(a)
            if j % 2 == 1 and j != len(chunk) - 1:
                seq.append(f"{base}-m{len(seq)}")
        seq.append(f"{base}-late")
        blocks.append(seq)
    return blocks


def with_bases(arms, blocks, base):
    """add the base clones (names base-mN, base-late) that the layouts use."""
    for seq in blocks:
        for n in seq:
            if n not in arms and n.startswith(base + "-"):
                arms[n] = copy.deepcopy(arms[base])
    return arms


def mk_spec(base_cfg, arms, blocks, note, reps=3):
    return {"drift_check": False, "base": base_cfg, "lossy": True, "prefill": True, "cases": list(CASES), "reps": reps,
            "arms": arms, "ablate_blocks": blocks, "note": note}


def cmd_spec(a):
    race = json.load(open(a.race, encoding="utf-8"))
    full = copy.deepcopy(race["arms"]["updated"])
    full["exe"] = a.us or full["exe"]
    check_partition(full)
    for k in EXCLUDED:
        full["env"].pop(k, None)
    up = {"exe": a.up or race["arms"]["plain-upstream"]["exe"]}
    table_key = "STRATA_HIPBLASLT_TUNING"
    base_cfg = a.base or race["base"]
    # ---- 360 stage A
    arms = {"full": full}
    order = []
    for g, fine in COARSE.items():
        arms["minus-" + g] = split_arm(full, keys_of(fine))
        order.append("minus-" + g)
    blocks = layout("full", order)
    arms = with_bases(arms, blocks, "full")
    note = ("T-1221 stage A, PREPARED NOT RUN: prompt tok/s ablation of the race arm `updated` (T-1030, minus POOL_FUSE_PHASES per T-1197): `full` = that arm, "
            "minus-<group> = the group's keys deleted. Cases cold long1k / long3k / long64k, 3 reps (one start per rep, ABBA rounds, forward / reverse / forward). "
            "Gain of the group = full / minus-<group> - 1. Groups: " + "; ".join(f"{g} = {', '.join(keys_of(f))}" for g, f in COARSE.items()))
    specs = {"360-prefill-ablate-loo.json": mk_spec(base_cfg, arms, blocks, note)}
    # ---- 361 stage B: bare = the build-us binary with the stock config and NO env (source-level difference), add-one on it
    bare = {"exe": full["exe"]}
    arms = {"bare": bare, "stock": up, "stock-table": {"exe": up["exe"], "env": {table_key: full["env"][table_key]}}}
    add_groups = ["table", "rdna-kernels", "pf-kernels", "gdn", "cpu-share"]
    for g in add_groups:
        arms["plus-" + g] = only_keys(full, keys_of(COARSE[g]))
    arms["plus-all-prefill"] = only_keys(full, keys_of([f for g in PREFILL_COARSE for f in COARSE[g]]))
    names = ["stock", "stock-table"] + ["plus-" + g for g in add_groups] + ["plus-all-prefill"]
    blocks = layout("bare", names)
    arms = with_bases(arms, blocks, "bare")
    note = ("T-1221 stage B, PREPARED NOT RUN: add-one from stock. `bare` = the build-us binary (updated-strata, v0.2.16 + our ported code) with the plain-upstream "
            "config and no env or args of ours (the source-level difference alone); `stock` = build-up (upstream v0.2.16); `stock-table` = stock + the gfx1100 hipBLASLt "
            "table (a stock binary can only take that one of our flags); plus-<group> = bare + only that group's keys from the race arm; plus-all-prefill = every group "
            "but `rest`. Effect = arm / bare - 1. Stock arms inside an ablation are an owner order of 2026-11-29 (AGENTS.md rule 8 keeps them out of flag screens).")
    specs["361-prefill-ablate-add.json"] = mk_spec(base_cfg, arms, blocks, note)
    # ---- 362 stage C: fine groups and single flags; leave-one-out (minus-) of each fine group of the coarse groups, plus single-flag minus arms of the prompt groups
    arms = {"full": full}
    order = []
    for g in FINE:
        if g in ("rest",):
            continue
        arms["minus-" + g] = split_arm(full, FINE[g])
        order.append("minus-" + g)
    for g in ("table", "rdna-gr", "rdna-q6k-mmvq", "pf-gemm", "pf-moe", "pf-hc", "pf-attn", "gdn", "staging", "cpu-share", "placement"):
        for k in FINE[g]:
            if len(FINE[g]) == 1:
                continue
            nm = "minus-" + k.lstrip("-").replace("STRATA_", "")
            arms[nm] = split_arm(full, [k])
            order.append(nm)
    arms["plus-pool-fuse-phases"] = copy.deepcopy(full)
    arms["plus-pool-fuse-phases"].setdefault("env", {})["STRATA_POOL_FUSE_PHASES"] = race["arms"]["updated"]["env"]["STRATA_POOL_FUSE_PHASES"]
    order.append("plus-pool-fuse-phases")
    blocks = layout("full", order)
    arms = with_bases(arms, blocks, "full")
    note = ("T-1221 stage C, PREPARED NOT RUN, CONDITIONAL: split of the coarse groups that stage A / B flags (|gain| >= 5% on a case, or the groups' sum off the "
            "whole by >= 10 points). Run only the blocks that hold such arms (`prefill_ablate.py blocks ... --only a,b`); the single-flag arms follow the AGENTS.md flag "
            "protocol (run 1, rescreen run 2 of every HIGH >= +2% on a case). `plus-pool-fuse-phases` = full + the gated key, to see what it did in the race.")
    specs["362-prefill-ablate-split.json"] = mk_spec(base_cfg, arms, blocks, note, reps=2)
    os.makedirs(a.out_dir, exist_ok=True)
    for fn, sp in specs.items():
        json.dump(sp, open(os.path.join(a.out_dir, fn), "w", encoding="utf-8"), indent=1)
        n = len(sp["arms"])
        starts = sum(len(b) for b in sp["ablate_blocks"]) * sp["reps"]
        print(f"{fn}: {n} arms, {len(sp['ablate_blocks'])} blocks, {starts} engine starts at {sp['reps']} reps (~{starts * 4.5 / 60:.1f} h at 4.5 min a start)")
    return 0


def cmd_blocks(a):
    sp = json.load(open(a.spec, encoding="utf-8"))
    only = set(filter(None, (a.only or "").split(",")))
    stem = os.path.splitext(os.path.basename(a.spec))[0]
    os.makedirs(a.out_dir, exist_ok=True)
    names = []
    for i, seq in enumerate(sp["ablate_blocks"], 1):
        if only and not (only & set(seq) or any(o in n for o in only for n in seq)):
            continue
        b = {k: v for k, v in sp.items() if k not in ("arms", "ablate_blocks")}
        b["arms"] = {n: sp["arms"][n] for n in seq}
        fn = f"{stem}-b{i:02d}"
        json.dump(b, open(os.path.join(a.out_dir, fn + ".json"), "w", encoding="utf-8"), indent=1)
        names.append(fn)
    print("\n".join(names))
    return 0


def load(paths):
    """{(rep, arm_name_sequence): ...}: records in start order per file: [(t, rep, arm, {case: mean prompt_tps})], clean starts only."""
    recs = []
    for p in paths:
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("clean") is False or (r.get("regime") or {}).get("discarded"):
                continue
            vals = {}
            for row in r.get("rows", []):
                if row.get("case") in CASES and row.get("prompt_tps"):
                    vals.setdefault(row["case"], []).append(float(row["prompt_tps"]))
            if vals:
                recs.append((r.get("t", ""), r.get("rep", 0), r["arm"], {c: statistics.mean(v) for c, v in vals.items()}, p))
    return recs


def base_of(name, base):
    return name == base or name.startswith(base + "-m") or name == base + "-late"


def paired(recs, base, kind):
    """{arm: {case: [delta %, ...]}} each non-base start against the mean of the nearest base start before and after it in its own file and rep."""
    out = {}
    groups = {}
    for t, rep, arm, v, p in recs:
        groups.setdefault((p, rep), []).append((t, arm, v))
    for seq in groups.values():
        seq.sort(key=lambda x: x[0])
        for i, (t, arm, v) in enumerate(seq):
            if base_of(arm, base):
                continue
            near = []
            for j in range(i - 1, -1, -1):
                if base_of(seq[j][1], base):
                    near.append(seq[j][2]); break
            for j in range(i + 1, len(seq)):
                if base_of(seq[j][1], base):
                    near.append(seq[j][2]); break
            for c, x in v.items():
                bs = [n[c] for n in near if c in n]
                if not bs:
                    continue
                b = statistics.mean(bs)
                d = (b / x - 1.0) * 100.0 if kind == "loo" else (x / b - 1.0) * 100.0
                out.setdefault(arm, {}).setdefault(c, []).append(d)
    return out


def ci95(v):
    if len(v) < 2:
        return float("nan")
    t = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31}.get(len(v), 2.0)
    return t * statistics.stdev(v) / math.sqrt(len(v))


def cmd_table(a):
    recs = load(a.jsonl)
    if not recs:
        print("no clean rows"); return 2
    means = {}
    for t, rep, arm, v, p in recs:
        for c, x in v.items():
            means.setdefault((arm, c), []).append(x)
    eff = paired(recs, a.base, a.kind)
    arms = sorted({r[2] for r in recs}, key=lambda n: (not base_of(n, a.base), n))
    print(f"prompt tok/s per arm and case (mean of the clean starts); effect = {'gain of the group ON = base / arm - 1' if a.kind == 'loo' else 'arm / base - 1'}"
          f" against the base starts around it, % (mean +- 95% of the paired deltas, n)")
    print(f"{'arm':28s}" + "".join(f"{c:>34s}" for c in CASES))
    for arm in arms:
        cells = []
        for c in CASES:
            m = means.get((arm, c))
            if not m:
                cells.append(f"{'-':>34s}"); continue
            e = eff.get(arm, {}).get(c, [])
            es = f"{statistics.mean(e):+6.1f} +-{ci95(e):4.1f} n={len(e)}" if e else "base"
            cells.append(f"{statistics.mean(m):9.1f} {es:>24s}")
        print(f"{arm:28s}" + "".join(cells))
    return 0


def selftest():
    import tempfile
    race = {"base": "b.json", "arms": {"plain-upstream": {"exe": "/up"}, "updated": {"exe": "/us", "env": {k: "1" for g in FINE.values() for k in g if not k.startswith("--")}
            | {"STRATA_POOL_FUSE_PHASES": "1"}, "args": {k: "1" for g in FINE.values() for k in g if k.startswith("--")}}}}
    d = tempfile.mkdtemp()
    rp = os.path.join(d, "race.json"); json.dump(race, open(rp, "w"))
    ns = argparse.Namespace(race=rp, table_path=None, out_dir=d, up=None, us=None, base=None)
    assert cmd_spec(ns) == 0
    s = json.load(open(os.path.join(d, "360-prefill-ablate-loo.json")))
    assert "STRATA_POOL_FUSE_PHASES" not in s["arms"]["full"]["env"]
    assert "STRATA_HIPBLASLT_TUNING" not in s["arms"]["minus-table"]["env"] and "STRATA_HIPBLASLT_TUNING" in s["arms"]["full"]["env"]
    assert len(s["ablate_blocks"]) == 2 and s["ablate_blocks"][0][:4] == ["full", "minus-table", "minus-rdna-kernels", "full-m3"], s["ablate_blocks"]
    b = json.load(open(os.path.join(d, "361-prefill-ablate-add.json")))
    assert set(b["arms"]["plus-table"]["env"]) == {"STRATA_HIPBLASLT_TUNING"} and "env" not in b["arms"]["bare"]
    # table: fake rows, round r: base 1000, minus-table 800 -> gain +25%
    rows = []
    for rep in range(3):
        for i, arm in enumerate(["full", "minus-table", "full-m3", "full-late"]):
            v = 800.0 if arm == "minus-table" else 1000.0
            rows.append({"t": f"2026-11-29 10:0{i}:00", "rep": rep, "arm": arm, "clean": True,
                         "rows": [{"case": c, "prompt_tps": v, "prompt": 1000, "pass": 1} for c in CASES]})
    jp = os.path.join(d, "x.jsonl"); open(jp, "w").write("\n".join(json.dumps(r) for r in rows))
    e = paired(load([jp]), "full", "loo")
    assert abs(statistics.mean(e["minus-table"]["long64k"]) - 25.0) < 1e-9, e
    cmd_table(argparse.Namespace(jsonl=[jp], base="full", kind="loo"))
    print("selftest ok")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("spec"); s.add_argument("--race", required=True); s.add_argument("--table-path"); s.add_argument("--out-dir", required=True)
    s.add_argument("--up"); s.add_argument("--us"); s.add_argument("--base")
    b = sub.add_parser("blocks"); b.add_argument("spec"); b.add_argument("--out-dir", required=True); b.add_argument("--only")
    t = sub.add_parser("table"); t.add_argument("--jsonl", nargs="+", required=True); t.add_argument("--base", default="full"); t.add_argument("--kind", choices=("loo", "add"), default="loo")
    sub.add_parser("selftest")
    a = ap.parse_args()
    return {"spec": cmd_spec, "blocks": cmd_blocks, "table": cmd_table, "selftest": lambda _: selftest()}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
