#!/usr/bin/env python3
"""pf_estimate.py - ESTIMATE CALIBRATOR: predict a stage's minutes from MEASURED rates instead of guesses, and warn when a declared estimate or cap is off by more than 2x.
PC-written 2026-12-05, python3 stdlib only.  Reads files; starts nothing.

MODEL (per model key, e.g. q6 / orn):  seconds of one case = c1*N + c2*N^2 + d*new_tokens      (N = prompt tokens, c1 = linear prefill cost, c2 = attention growth, d = decode seconds per token), c1 c2 d >= 0,
  fitted by non-negative least squares on RELATIVE errors over MEASURED rows (prompt_tokens, new_tokens, seconds) taken from a finished or partial run's stdout lines
      [arm] agree N: 128 tokens in S s          [arm] needle N@depth#seed: HIT|MISS (S s)      (q36kv_gate.py: agree = 128 new tokens, needle = 24)
  plus start_s = seconds of one engine start (load + ready; ESTIMATE unless --measured-total-min is given for a finished run: then start_s = (total - sum of cases) / starts).
STAGE FORMULA kv_gate ang:  starts = KV widths (3) + 1 when --control-repeat;  per start: agree at every --agree-lens (128 new tokens);  needle at every --needle-lens x --needle-depths x seeds (seeds A:B = A at the first length, B at each later one; 24 new tokens);
  the control repeat start runs the agree cases only (MEASURED in kvw-g-q6.stdout: fp32b has no needle lines).
Usage:
  pf_estimate.py fit   --stdout FILE [--stdout FILE2 ...] [--first-arm-only]            print the fitted rates
  pf_estimate.py kv    --stdout FILE [--first-arm-only] [--script kv_gate.sh | --args 'AGREE;N;NEEDLE;DEPTHS;A:B;CONTROL'] [--start-s S | --measured-total-min M] [--declared A[-B]] [--cap-min C] [--real-min R]
  pf_estimate.py scan  --stages FILE --script-dir DIR --rates rates.json [--only NAME ...]   every stage line that runs kv_gate*.sh: predicted minutes vs the script's own timeout (and vs '# est A-B min' comments above the line)
  pf_estimate.py mkrates --key q6=FILE[,FILE] --key orn=FILE [--first-arm-only] --out rates.json      store the MEASURED rows per model key
  Warnings: 'WARN estimate off Nx' when the declared midpoint differs from the prediction by more than 2x; 'WARN cap' when the prediction exceeds the stage's own timeout.
"""
import argparse
import itertools
import re
import sys

AGREE = re.compile(r"^\[(\S+)\] agree (\d+): (\d+) tokens in (\d+) s")
NEEDLE = re.compile(r"^\[(\S+)\] needle (\d+)@[0-9.]+#\d+: \w+ \((\d+) s\)")


def rows_from_stdout(text, first_arm_only=False):
    rows, arm0 = [], None
    for l in text.splitlines():
        m = AGREE.match(l)
        if m:
            arm, n, new, s = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
        else:
            m = NEEDLE.match(l)
            if not m:
                continue
            arm, n, new, s = m.group(1), int(m.group(2)), 24, int(m.group(3))
        if arm0 is None:
            arm0 = arm
        if first_arm_only and arm != arm0:
            continue
        rows.append((n, new, float(s)))
    return rows


def _solve(A, b):
    n = len(b)
    M = [r[:] + [b[i]] for i, r in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-18:
            return None
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] for i in range(n)]


def fit(rows):
    """NNLS over columns [N, N^2, new] on relative errors -> (c1, c2, d, rel_rmse)"""
    cols = lambda r: [r[0], r[0] ** 2, float(r[1])]
    X = [[v / r[2] for v in cols(r)] for r in rows]          # divide by t: relative error
    y = [1.0] * len(rows)
    best = None
    for k in (1, 2, 3):
        for idx in itertools.combinations(range(3), k):
            A = [[sum(X[i][a] * X[i][b] for i in range(len(rows))) for b in idx] for a in idx]
            bb = [sum(X[i][a] * y[i] for i in range(len(rows))) for a in idx]
            sol = _solve(A, bb)
            if sol is None or any(v < 0 for v in sol):
                continue
            co = [0.0, 0.0, 0.0]
            for a, v in zip(idx, sol):
                co[a] = v
            err = sum((sum(co[j] * X[i][j] for j in range(3)) - 1.0) ** 2 for i in range(len(rows))) / len(rows)
            if best is None or err < best[3] ** 2:
                best = (co[0], co[1], co[2], err ** 0.5)
    return best


def case_s(co, n, new):
    return co[0] * n + co[1] * n * n + co[2] * new


def parse_gate_args(text):
    """kv_gate.sh / kv_gate_lean.sh: the 'ang)' line -> (agree_lens, agree_n, needle_lens, depths, seeds(A,B), control)"""
    m = re.search(r"ang\)\s*A=\"([^\"]*)\"", text)
    if not m:
        raise SystemExit("no 'ang) A=\"...\"' line in the gate script")
    a = m.group(1)
    g = lambda k, d=None: (re.search(r"--%s (\S+)" % k, a) or [None, d])[1]
    seeds = (g("needle-seeds", "1:1")).split(":")
    return ([int(x) for x in g("agree-lens").split(",")], int(g("agree-n", "128")), [int(x) for x in g("needle-lens").split(",")],
            len(g("needle-depths").split(",")), (int(seeds[0]), int(seeds[1])), "--control-repeat" in a)


def stage_kv(co, start_s, agree_lens, agree_n, needle_lens, depths, seeds, control, kv_widths=3):
    per_agree = sum(case_s(co, n, agree_n) for n in agree_lens)
    per_needle = 0.0
    for i, n in enumerate(needle_lens):
        per_needle += case_s(co, n, 24) * depths * (seeds[0] if i == 0 else seeds[1])
    total = kv_widths * (start_s + per_agree + per_needle)
    if control:
        total += start_s + per_agree
    return total, per_agree, per_needle


def midpoint(s):
    v = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
    return sum(v[:2]) / len(v[:2]) if v else None


def mkrates(a):
    import json
    db = {}
    for kv in a.key or []:
        k, files = kv.split("=", 1)
        rows = []
        for f in files.split(","):
            rows += rows_from_stdout(open(f, encoding="utf-8", errors="replace").read(), a.first_arm_only)
        db[k] = {"rows": rows, "source": files, "start_s": 150.0}
    json.dump(db, open(a.out, "w"), indent=1)
    print("rates for %s written to %s" % (",".join(sorted(db)), a.out))
    return 0


def scan(a):
    import json, os
    db = json.load(open(a.rates))
    lines = open(a.stages, encoding="utf-8").read().split(chr(10))
    rc = 0
    prev_comment = ""
    for l in lines:
        if l.startswith("#"):
            prev_comment = l
            continue
        name = l.split("|", 1)[0]
        m = re.search(r"(kv_gate\w*\.sh) (\S+) (\S+) (ang|kl)\b", l)
        if not m or (a.only and name not in a.only):
            prev_comment = ""
            continue
        script, label, key, mode = m.groups()
        if mode != "ang":
            print("SKIP %s: mode %s has no model here" % (name, mode))
            continue
        if key not in db:
            print("UNVERIFIED %s: no measured rates for model key %s" % (name, key))
            continue
        sp = os.path.join(a.script_dir, script)
        txt = open(sp, encoding="utf-8").read()
        g = parse_gate_args(txt)
        co = fit([tuple(r) for r in db[key]["rows"]])
        tot, pa, pn = stage_kv(co, db[key].get("start_s", 150.0), *g)
        mins = tot / 60
        capm = re.search(r"timeout -k \d+ (\d+) ", txt)
        cap = float(capm.group(1)) / 60 if capm else None
        dm = re.search(r"est\w*\s+([0-9.]+(?:\s*-\s*[0-9.]+)?)\s*min", prev_comment)
        msg = "%-14s %-18s predicted %5.0f min" % (name, script, mins)
        if cap:
            msg += "  own timeout %4.0f min%s" % (cap, "  WARN cap: predicted exceeds it" if mins > cap else "")
            if mins > cap:
                rc = 3
        if dm:
            r = mins / midpoint(dm.group(1))
            msg += "  declared %s%s" % (dm.group(1), ("  WARN estimate off %.1fx" % (r if r > 1 else 1 / r)) if (r > 2 or r < 0.5) else "")
        print(msg)
        prev_comment = ""
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("fit", "kv", "scan", "mkrates"))
    ap.add_argument("--stdout", action="append")
    ap.add_argument("--stages")
    ap.add_argument("--script-dir")
    ap.add_argument("--rates")
    ap.add_argument("--only", action="append")
    ap.add_argument("--key", action="append")
    ap.add_argument("--out")
    ap.add_argument("--first-arm-only", action="store_true")
    ap.add_argument("--script")
    ap.add_argument("--args")
    ap.add_argument("--start-s", type=float)
    ap.add_argument("--measured-total-min", type=float)
    ap.add_argument("--declared")
    ap.add_argument("--cap-min", type=float)
    ap.add_argument("--real-min", type=float)
    a = ap.parse_args(argv)
    if a.mode == "mkrates":
        return mkrates(a)
    if a.mode == "scan":
        return scan(a)
    if not a.stdout:
        print("REFUSED: --stdout needed")
        return 2
    rows = []
    for f in a.stdout:
        rows += rows_from_stdout(open(f, encoding="utf-8", errors="replace").read(), a.first_arm_only)
    if len(rows) < 3:
        print("REFUSED: %d measured rows (need >= 3)" % len(rows))
        return 2
    co = fit(rows)
    print("fit: %d MEASURED rows; prefill linear %.3g s/token (%.0f tok/s), attention term %.3g s/token^2, decode %.3g s/token (%.1f tok/s); relative rmse %.1f%%" % (
        len(rows), co[0], (1 / co[0]) if co[0] else float("inf"), co[1], co[2], (1 / co[2]) if co[2] else float("inf"), co[3] * 100))
    if a.mode == "fit":
        return 0
    if a.script:
        g = parse_gate_args(open(a.script, encoding="utf-8").read())
        capm = re.search(r"timeout -k \d+ (\d+) ", open(a.script, encoding="utf-8").read())
        cap = float(capm.group(1)) / 60 if capm and a.cap_min is None else a.cap_min
    elif a.args:
        p = a.args.split(";")
        s = p[4].split(":")
        g = ([int(x) for x in p[0].split(",")], int(p[1]), [int(x) for x in p[2].split(",")], int(p[3]), (int(s[0]), int(s[1])), p[5] == "1")
        cap = a.cap_min
    else:
        print("REFUSED: --script or --args needed")
        return 2
    starts = 3 + (1 if g[5] else 0)
    if a.start_s is not None:
        start_s, how = a.start_s, "given"
    elif a.measured_total_min:
        _, pa, pn = stage_kv(co, 0.0, *g)
        start_s, how = max(0.0, (a.measured_total_min * 60 - (stage_kv(co, 0.0, *g)[0])) / starts), "derived from the measured total"
    else:
        start_s, how = 150.0, "ASSUMED 150 s (no measured start time)"
    tot, pa, pn = stage_kv(co, start_s, *g)
    print("stage: %d starts x %.0f s (%s) + agree %s x%d tokens (%.0f s per start) + needle %s x %d depths x seeds %d:%d (%.0f s per start, 3 widths)" % (
        starts, start_s, how, g[0], g[1], pa, g[2], g[3], g[4][0], g[4][1], pn))
    mins = tot / 60
    print("PREDICTED %.0f min (%.1f h)" % (mins, mins / 60))
    rc = 0
    if a.real_min:
        print("real %.0f min -> predicted/real = %.2f" % (a.real_min, mins / a.real_min))
    if a.declared:
        dm = midpoint(a.declared)
        r = mins / dm if dm else None
        if r and (r > 2 or r < 0.5):
            print("WARN estimate off %.1fx: declared %s min, predicted %.0f min" % (r if r > 1 else 1 / r, a.declared, mins))
            rc = 3
        else:
            print("declared %s min is within 2x of the prediction" % a.declared)
    if cap:
        if mins > cap:
            print("WARN cap: predicted %.0f min exceeds the stage's own timeout %.0f min: the stage would be killed with no result" % (mins, cap))
            rc = 3
        else:
            print("cap %.0f min ok (%.0f%% of it)" % (cap, 100 * mins / cap))
    return rc


if __name__ == "__main__":
    sys.exit(main())
