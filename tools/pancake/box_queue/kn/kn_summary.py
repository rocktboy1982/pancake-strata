#!/usr/bin/env python3
"""kn_summary.py - summaries of the kernels screen (read-only: reads result files, runs nothing).

    kn_summary.py micro MICRO_TXT OUT_TXT        the output of `rdna_unr_parity --time`: per row (format, shape, columns) the best unroll count against the tree's
                                                 default; verdict KEEP (exit 0) when the MEDIAN row's best count is >= 3% faster, KILL (exit 3) otherwise
                                                 (best-bets R12 rule: kill below 3% in the microbench), exit 2 when no row parses
    kn_summary.py screen RESULTS_DIR LABEL ARMS STDOUT_FILE
                                                 proof lines of every arm's engine log (RESULTS_DIR/kn-logs/1700-ARM.log) + the tail of the abtest output
                                                 -> RESULTS_DIR/LABEL-summary.txt ('PROOF PROBLEM' lines when an arm did not run its switch: an INERT arm is not a result)
Proof: t192 / t256 need 'native_h11p tile group of N tokens on (STRATA_NH_TILE=N)'; rq-unr8 / rq-unr4 need 'RDNA dense GEMV unroll N on (STRATA_RDNA_UNR=N, up to 8
columns)'; warmup / ref / ref-late / rq / t* / rq-* must not show the line of a switch they do not carry."""
import re
import statistics
import sys
from pathlib import Path

ROW = re.compile(r"^(\S+) (\d+)x(\d+) nc (\d+):(.*)$")
CELL = re.compile(r"unr (?:default )?(\d+): ([0-9.]+) us")
TILE = re.compile(r"native_h11p tile group of (\d+) tokens on \(STRATA_NH_TILE=(\d+)\)")
UNR = re.compile(r"RDNA dense GEMV unroll (\d+) on \(STRATA_RDNA_UNR=(\d+), up to 8 columns\)")


def micro(src, out):
    rows = []
    for line in Path(src).read_text(errors="replace").splitlines():
        m = ROW.match(line.strip())
        if not m:
            continue
        cells = {int(u): float(us) for u, us in CELL.findall(m.group(5))}
        if 0 not in cells or len(cells) < 2:
            continue
        best_u = min((u for u in cells if u), key=lambda u: cells[u])
        rows.append((m.group(1), m.group(2) + "x" + m.group(3), int(m.group(4)), cells[0], best_u, cells[best_u], cells[0] / cells[best_u] - 1.0))
    if not rows:
        Path(out).write_text("MICRO: no row parsed from %s (the test printed nothing or skipped)\n" % src)
        return 2
    lines = ["format shape nc | default us | best unroll us | gain"]
    for f, sh, nc, d, bu, b, g in rows:
        lines.append("%-7s %-10s nc %d | %8.2f | unr %d %8.2f | %+6.1f%%" % (f, sh, nc, d, bu, b, 100 * g))
    gains = [r[6] for r in rows]
    med = statistics.median(gains)
    per_fmt = {}
    for r in rows:
        per_fmt.setdefault(r[0], []).append(r[6])
    lines.append("per format median gain: " + ", ".join("%s %+.1f%%" % (k, 100 * statistics.median(v)) for k, v in sorted(per_fmt.items())))
    lines.append("rows %d, rows >= +3%%: %d, median best-count gain %+.1f%% (the noise of one launch loop is about 1%%: read gains under 2%% as zero)" % (len(rows), sum(1 for g in gains if g >= 0.03), 100 * med))
    verdict = "KEEP" if med >= 0.03 else "KILL"
    lines.append("MICRO: %s (median row %+.1f%%, rule: KEEP at >= +3.0%%; ESTIMATE of the engine effect = this x the dense share of the window, below the noise of an engine screen)" % (verdict, 100 * med))
    Path(out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-3:]))
    return 0 if verdict == "KEEP" else 3


def proof(arm, text):
    tiles = TILE.findall(text)
    unrs = UNR.findall(text)
    probs = []
    m = re.fullmatch(r"t(192|256)", arm)
    if m:
        if not any(a == b == m.group(1) for a, b in tiles):
            probs.append("no 'native_h11p tile group of %s tokens on' line (STRATA_PF_F16=2 not taken, or the switch is inert)" % m.group(1))
    elif tiles:
        probs.append("a tile-group line in an arm that does not carry STRATA_NH_TILE: %s" % tiles[0][0])
    m = re.fullmatch(r"rq-unr(4|8)", arm)
    if m:
        if not any(a == b == m.group(1) for a, b in unrs):
            probs.append("no 'RDNA dense GEMV unroll %s on' line (STRATA_RDNA_Q6K off, or the switch is inert)" % m.group(1))
    elif unrs:
        probs.append("an unroll line in an arm that does not carry STRATA_RDNA_UNR: %s" % unrs[0][0])
    return probs


def screen(res, label, arms, stdout_file):
    res = Path(res)
    out = ["KERNELS SCREEN %s: arms %s" % (label, arms)]
    bad = 0
    for arm in arms.split(","):
        lg = res / "kn-logs" / ("1700-%s.log" % arm)
        if not lg.exists() or lg.stat().st_size == 0:
            out.append("PROOF PROBLEM %-9s no engine log %s" % (arm, lg)); bad += 1; continue
        probs = proof(arm, lg.read_text(errors="replace"))
        if probs:
            bad += 1
            out.extend("PROOF PROBLEM %-9s %s" % (arm, p) for p in probs)
        else:
            out.append("PROOF OK      %-9s" % arm)
    out.append("PROOF %s" % ("PROBLEM: an arm without its proof line is INERT, do not read it" if bad else "OK: every arm ran what its name says"))
    try:
        tail = Path(stdout_file).read_text(errors="replace").splitlines()[-70:]
        out.append("---- tail of the abtest output (the table: arm vs ref per case; ref vs ref-late = the null test, > 5% = order effect) ----")
        out.extend(tail)
    except OSError as e:
        out.append("no abtest output: %s" % e)
    (res / (label + "-summary.txt")).write_text("\n".join(out) + "\n")
    print("\n".join(out[:12]))
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "micro":
        sys.exit(micro(sys.argv[2], sys.argv[3]))
    if len(sys.argv) == 6 and sys.argv[1] == "screen":
        sys.exit(screen(*sys.argv[2:6]))
    sys.exit(__doc__)
