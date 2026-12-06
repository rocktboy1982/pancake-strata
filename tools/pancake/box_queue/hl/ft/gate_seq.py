#!/usr/bin/env python3
"""gate_seq.py - group-sequential early stopping for the TASK gate (non-inferiority, 5-pt margin), and its replay on real gate files.

Rule (what it decides at a look; one candidate arm vs ref, units = TASKS, paired by task, all reps of a task averaged):
  d   = mean over tasks of (cand success rate - ref success rate)                     (in points, x100)
  se  = sd(per-task diff) / sqrt(n tasks)
  Z   = (d + margin) / se                       non-inferiority statistic (margin 5 pts)
  look k of K (information fraction t = k / K), boundary c_k = C / sqrt(t)            (O'Brien-Fleming-type; C = 2.04 for K = 5 two-sided 5%)
  PASS-stop  : Z >= c_k                         (lower bound d - c_k se >= -margin)
  FAIL-stop  : (d - margin ... ) d + c_k se < -margin   (the upper bound is already below the margin: clearly inferior)
  FUTILE-stop: from look 2 on, conditional power of reaching PASS at the last look, under the observed drift, < CP_MIN (default 0.10)
  otherwise continue; at look K without a stop: the fixed-sample interval decides, as today (PASS / FAIL / INCONCLUSIVE)
Why this is safe: the O'Brien-Fleming boundary spends almost no alpha early, so the type-I error of the whole sequence stays at the nominal level,
and the last look is the ordinary fixed gate.  The simulator below replays the rule at every look on real result files and reports whether the early
verdict ever differs from the full-data verdict (a FLIP) and how many runs it would have saved.

    python3 gate_seq.py replay RESULT_DIR_OR_FILES... [--looks 5] [--margin 5] [--c 2.04]    # RESULT_DIR holds runs-<arm>.jsonl (ref first: runs-ref.jsonl)
    python3 gate_seq.py decide RUNS_REF.jsonl RUNS_ARM.jsonl [--looks 5]                       # one arm, all data so far: the decision NOW + the next look size
    python3 gate_seq.py selftest
"""
import argparse
import glob
import json
import math
import os
import random
import statistics as S
import sys


def phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def load(path):
    rows = []
    for line in open(path, errors="replace"):
        line = line.strip()
        if line:
            r = json.loads(line)
            rows.append((r["task"], r.get("rep", 0), 1.0 if r.get("ok") else 0.0))
    return rows


def per_task(rows):
    d = {}
    for t, _, ok in rows:
        d.setdefault(t, []).append(ok)
    return {t: sum(v) / len(v) for t, v in d.items()}


def diffs(ref_rows, arm_rows):
    a, b = per_task(ref_rows), per_task(arm_rows)
    common = sorted(set(a) & set(b))
    return [100.0 * (b[t] - a[t]) for t in common]


MIN_TASKS = 30      # no early stop before this many tasks have a paired result (the sd of a few deterministic tasks is 0 and would lie)
PRIOR_SD = 15.0     # points: per-task paired-difference sd seen in the real 12-03..12-05 gates (se 1.5 pts at 100 tasks = sd 15)
PRIOR_N = 30        # weight of the prior in task units: se uses (n s^2 + PRIOR_N PRIOR_SD^2) / (n + PRIOR_N), so an early look cannot claim a tiny se


def stats(ds, shrink=True):
    n = len(ds)
    if n < 3:
        return None
    d = S.mean(ds)
    v = S.variance(ds)
    if shrink:
        v = (n * v + PRIOR_N * PRIOR_SD ** 2) / (n + PRIOR_N)
    return d, math.sqrt(v / n), n


def boundary(k, K, C):
    return C / math.sqrt(k / K)


def look_decision(ds, k, K, margin=5.0, C=2.04, cp_min=0.10):
    st = stats(ds)
    if st is None or (k < K and st[2] < MIN_TASKS):
        return "CONTINUE", None
    d, se, n = st
    c = boundary(k, K, C)
    z = (d + margin) / se
    info = {"d": d, "se": se, "n_tasks": n, "z": z, "c": c, "lo": d - c * se, "hi": d + c * se}
    if z >= c:
        return "PASS", info
    if d + c * se < -margin:
        return "FAIL", info
    if k >= 2 and k < K:
        t = k / K
        theta = z / math.sqrt(t)                                  # observed drift on the Z scale per unit information
        b = z * math.sqrt(t)
        cp = 1.0 - phi((C - (b + theta * (1 - t))) / math.sqrt(1 - t)) if t < 1 else 0.0
        info["cp"] = cp
        if cp < cp_min:
            return "FUTILE", info
    return "CONTINUE", info


def final_verdict(ds, margin=5.0, z=1.96):
    st = stats(ds, shrink=False)
    if st is None:
        return "INCONCLUSIVE"
    d, se, n = st
    lo, hi = d - z * se, d + z * se
    if lo >= -margin:
        return "PASS"
    if hi < -margin:
        return "FAIL"
    return "INCONCLUSIVE"


def prefix(rows, frac):
    n = max(1, int(round(len(rows) * frac)))
    return rows[:n]


def replay_dir(rdir, K, margin, C, quiet=False):
    ref = os.path.join(rdir, "runs-ref.jsonl")
    if not os.path.exists(ref):
        return []
    ref_rows = load(ref)
    out = []
    for f in sorted(glob.glob(os.path.join(rdir, "runs-*.jsonl"))):
        arm = os.path.basename(f)[5:-6]
        if arm == "ref":
            continue
        arm_rows = load(f)
        n = min(len(ref_rows), len(arm_rows))
        full = final_verdict(diffs(ref_rows[:n], arm_rows[:n]), margin)
        stopped, runs_used = None, n
        trace = []
        for k in range(1, K + 1):
            m = int(round(n * k / K))
            ds = diffs(ref_rows[:m], arm_rows[:m])
            dec, info = look_decision(ds, k, K, margin, C)
            trace.append((k, m, dec, info))
            if dec != "CONTINUE":
                stopped, runs_used = dec, m
                break
        early = stopped if stopped else full
        # the verdict an early stop implies, on the same scale as the full verdict
        mapped = {"PASS": "PASS", "FAIL": "FAIL", "FUTILE": "NOT-PASS", None: full}[stopped]
        flip = (mapped != full) and not (mapped == "NOT-PASS" and full in ("FAIL", "INCONCLUSIVE"))
        out.append({"dir": rdir, "arm": arm, "n_runs": n, "full": full, "early": early, "stop_run": runs_used, "saved_pct": 100.0 * (1 - runs_used / n),
                    "flip": flip, "trace": trace})
    return out


def cmd_replay(a):
    dirs = []
    for p in a.paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                if "runs-ref.jsonl" in files:
                    dirs.append(root)
        else:
            dirs.append(os.path.dirname(p))
    dirs = sorted(set(dirs))
    allr = []
    for d in dirs:
        allr += replay_dir(d, a.looks, a.margin, a.c)
    print("%-34s %-8s %5s %-12s %-9s %9s %7s %s" % ("gate dir", "arm", "runs", "full verdict", "early", "stop at", "saved%", "FLIP"))
    for r in allr:
        print("%-34s %-8s %5d %-12s %-9s %9d %6.0f%% %s" % (os.path.relpath(r["dir"], os.path.commonpath(dirs) if len(dirs) > 1 else os.path.dirname(r["dir"]))[:34], r["arm"], r["n_runs"], r["full"], r["early"], r["stop_run"], r["saved_pct"], "FLIP!" if r["flip"] else "-"))
    big = [r for r in allr if r["n_runs"] >= 250]
    small = [r for r in allr if r["n_runs"] < 250]
    for name, grp in (("history gates (>= 250 runs)", big), ("standard gates (< 250 runs)", small)):
        if grp:
            tot = sum(r["n_runs"] for r in grp)
            used = sum(r["stop_run"] for r in grp)
            print("%s: %d arm gates, runs %d -> %d (saved %.1f%%), stops before the last look %d, FLIPS %d" % (
                name, len(grp), tot, used, 100 * (1 - used / tot), sum(1 for r in grp if r["stop_run"] < r["n_runs"]), sum(r["flip"] for r in grp)))
    return allr


def cmd_decide(a):
    ref, arm = load(a.ref), load(a.arm)
    n = min(len(ref), len(arm))
    K = a.looks
    ds = diffs(ref[:n], arm[:n])
    dec, info = look_decision(ds, max(1, min(K, int(round(K * n / a.planned)))) if a.planned else K, K, a.margin, a.c)
    print(json.dumps({"runs": n, "decision": dec, "info": info, "fixed_sample_verdict": final_verdict(ds, a.margin)}, default=float))


def selftest():
    random.seed(7)
    # 1: a truly equal arm passes by the last look, never fails early (type I check by Monte Carlo of the FAIL path)
    def make(p_ref, p_arm, ntask=100, reps=3):
        ref, arm = [], []
        probs = [min(0.98, max(0.02, random.betavariate(0.35, 0.35))) for _ in range(ntask)]
        for rep in range(reps):
            for i, p in enumerate(probs):
                ref.append((f"t{i}", rep, 1.0 if random.random() < min(1, p * p_ref) else 0.0))
                arm.append((f"t{i}", rep, 1.0 if random.random() < min(1, p * p_arm) else 0.0))
        return ref, arm
    K, fails, passes, runs = 5, 0, 0, 0
    for _ in range(300):
        ref, arm = make(1.0, 1.0)
        for k in range(1, K + 1):
            m = int(round(len(ref) * k / K))
            dec, _ = look_decision(diffs(ref[:m], arm[:m]), k, K)
            if dec != "CONTINUE":
                break
        fails += dec == "FAIL"
        passes += dec == "PASS"
        runs += m
    assert fails == 0, fails
    assert passes > 60, passes
    # 2: a clearly worse arm (-15 pts) is stopped FAIL/FUTILE early
    stop = 0
    for _ in range(50):
        ref, arm = make(1.0, 0.7)
        for k in range(1, K + 1):
            m = int(round(len(ref) * k / K))
            dec, _ = look_decision(diffs(ref[:m], arm[:m]), k, K)
            if dec != "CONTINUE":
                break
        stop += dec in ("FAIL", "FUTILE") and k < K
    assert stop > 20, stop
    # 3: boundaries
    assert abs(boundary(5, 5, 2.04) - 2.04) < 1e-9 and boundary(1, 5, 2.04) > 4.5
    print("gate_seq selftest OK (equal arms: %d/300 PASS-stopped, avg runs %.0f of 300; worse arm stopped early %d/50)" % (passes, runs / 300, stop))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay")
    r.add_argument("paths", nargs="+")
    r.add_argument("--looks", type=int, default=5)
    r.add_argument("--margin", type=float, default=5.0)
    r.add_argument("--c", type=float, default=2.04)
    d = sub.add_parser("decide")
    d.add_argument("ref")
    d.add_argument("arm")
    d.add_argument("--looks", type=int, default=5)
    d.add_argument("--planned", type=int, default=0, help="planned runs per arm (to know the look number)")
    d.add_argument("--margin", type=float, default=5.0)
    d.add_argument("--c", type=float, default=2.04)
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "replay":
        cmd_replay(a)
    elif a.cmd == "decide":
        cmd_decide(a)
    else:
        selftest()


if __name__ == "__main__":
    main()
