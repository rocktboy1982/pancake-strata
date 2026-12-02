#!/usr/bin/env python3
"""box_numbers.py - parse the `rep N <arm> ...` rows of a box harness log (<stage>.stdout) into a table and compare arms.

Per start (one engine launch of one arm) the row gives, per case, the decode tok/s (edit and short carry two values: cold and warm turn;
long* carry `decode/prefill-p`), the `foreign CPU N%` and the harness NOISY flag.  Regime rule (MOD_PLAN.md 'Box regime note'): a start is
SLOW when its cold prefill is below the stage limit (default 1900 tok/s, taken from a REGIME-PAUSE line `limits N tok/s` when the log has
one; the spec limits are 1780-2000) when its pack load is below 0.8 GiB/s, or when a REGIME-PAUSE / REGIME-STILL-SLOW line follows it.  Rows without a long case have no prefill and are FAST unless paused.
The FAST row of an arm is its last FAST start (after REGIME-RECOVERED, or the single start); deltas are per case against the FAST row of
`base` and of `base-late` (metric: see Start.decode).

    python tools/pancake/box_numbers.py STAGE.stdout [--tsv]      print the per-start table, the fast rows and the deltas
Tests: python -m pytest -q tools/pancake/test_box_numbers.py
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field

DEFAULT_LIMIT = 1900.0
ROW = re.compile(r"^rep (\d+) (\S+)\s+(.*)$")
NUM = re.compile(r"^-?\d+(\.\d+)?$")
LONG = re.compile(r"^(-?\d+(?:\.\d+)?)/(\d+)p$")
FCPU = re.compile(r"foreign CPU (\d+)%")
LIMIT = re.compile(r"limits (\d+) tok/s")
LOAD = re.compile(r"^STARTLOAD .* rate=(\d+(?:\.\d+)?)")
LOAD_LIMIT = 0.8  # GiB/s: a pack load below this is the slow box state (MOD_PLAN.md 'Box regime note')


@dataclass
class Start:
    idx: int
    rep: int
    arm: str
    cases: dict = field(default_factory=dict)     # case -> list of decode values
    prefill: dict = field(default_factory=dict)   # case -> cold prefill tok/s
    foreign: int | None = None
    noisy: bool = False
    paused: bool = False
    slow: bool = False
    load: float | None = None   # GiB/s of the pack load of this start (STARTLOAD line)

    def decode(self, case):
        """The harness metric of a case: decode tok/s (mean of cold and warm for edit/short, first number for longdec*),
        prefill tok/s for a plain long* case (long32k, long64k, long100k: the harness judges those by prompt speed)."""
        v = self.cases.get(case)
        if not v:
            return None
        if case.startswith("long") and not case.startswith("longdec"):
            return self.prefill.get(case)
        return v[0] if case.startswith("long") else sum(v) / len(v)

    def cold_prefill(self):
        """Cold prefill tok/s of the regime probe: the long (32K, 64K, 100K) cases only; a 3K prompt prefills slower by nature."""
        v = [x for c, x in self.prefill.items() if re.search(r"(32|64|100)k", c)]
        return min(v) if v else None


def parse_row(text: str):
    """Return (cases, prefill, foreign, noisy) for the part of a row after the arm name."""
    head = text.split("foreign CPU")[0]
    cases, prefill, cur = {}, {}, None
    for tok in head.split():
        m = LONG.match(tok)
        if m and cur:
            cases.setdefault(cur, []).append(float(m.group(1)))
            prefill[cur] = float(m.group(2))
        elif NUM.match(tok) and cur:
            cases.setdefault(cur, []).append(float(tok))
        elif re.match(r"^\d+t$", tok):
            continue
        else:
            cur = tok
    f = FCPU.search(text)
    return cases, prefill, int(f.group(1)) if f else None, "NOIS" in text


def parse_stdout(text: str):
    starts, limit, load = [], None, None
    for line in text.splitlines():
        lm0 = LOAD.match(line)
        if lm0:
            load = float(lm0.group(1))
        m = ROW.match(line)
        if m and "attempt" not in m.group(3)[:12] and not m.group(3).startswith(("prompt", "arm")) and m.group(2) != "arm":
            cases, prefill, fcpu, noisy = parse_row(m.group(3))
            if cases:
                st = Start(len(starts), int(m.group(1)), m.group(2), cases, prefill, fcpu, noisy)
                st.load, load = load, None
                starts.append(st)
                continue
        if line.startswith("REGIME-STILL-SLOW") and starts:
            starts[-1].paused = True
        if line.startswith("REGIME-PAUSE"):
            lm = LIMIT.search(line)
            if lm:
                limit = float(lm.group(1))
            if starts:
                starts[-1].paused = True
    lim = limit or DEFAULT_LIMIT
    for s in starts:
        cp = s.cold_prefill()
        s.slow = s.paused or (cp is not None and cp < lim) or (s.load is not None and s.load < LOAD_LIMIT)
    return starts, lim


def fast_rows(starts):
    out = {}
    for s in starts:
        if not s.slow:
            out[s.arm] = s
    for s in starts:
        out.setdefault(s.arm, s)  # no fast start: keep the last start (flagged by .slow)
    return out


def pct(a, b):
    return None if a is None or not b else (a / b - 1) * 100


def deltas(fast, ref):
    r = fast.get(ref)
    res = {}
    if not r:
        return res
    for arm, s in fast.items():
        res[arm] = {c: pct(s.decode(c), r.decode(c)) for c in s.cases if c in r.cases}
    return res


VERDICT = re.compile(r"^  (\S+)\s+((?:\S+ [+-]\d+(?:\.\d+)?%\s*)+)\s*(?:->.*)?$")
DRIFT = re.compile(r"base drift \(late base run vs early\): (.*?)(?:\s+->|$)")
PCT = re.compile(r"(\S+) ([+-]\d+(?:\.\d+)?)%")
TABLE = re.compile(r"^  (\S+)\s+(\S+)\s+(\d+(?:\.\d+)?) \+-\s*\S+\s+\(n=(\d+)\)(?:\s+vs base:\s+([+-]\d+(?:\.\d+)?)%)?")
TURN = re.compile(r"^\s+\[\s*(\d+)/(\d+)\] (\w+)\s+(\S+)\s+(\d+) tok .* prompt\s+(\d+(?:\.\d+)?) s ttft\s+\S+ s decode\s+(\d+(?:\.\d+)?) tok/s wall\s+(\S+) s .*?(?:case (\S+))?$")


def parse_verdict(text: str):
    """The harness 'screen verdict' block: ({case: base-drift %}, {arm: {case: %}}); arms are judged against the mean of both base runs."""
    drift, arms, on = {}, {}, False
    for line in text.splitlines():
        if line.startswith("screen verdict"):
            on = True
            continue
        if not on:
            continue
        m = DRIFT.search(line)
        if m:
            drift = {c: float(v) for c, v in PCT.findall(m.group(1))}
            continue
        m = VERDICT.match(line)
        if m and not line.startswith("  base"):
            arms[m.group(1)] = {c: float(v) for c, v in PCT.findall(m.group(2))}
    return drift, arms


def parse_table(text: str):
    """The harness summary table: {(case, arm): (mean, n, delta-vs-base % or None)}."""
    out, on = {}, False
    for line in text.splitlines():
        if line.startswith("summary"):
            on = True
        elif line.startswith("generated text"):
            on = False
        m = TABLE.match(line) if on else None
        if m:
            out[(m.group(1), m.group(2))] = (float(m.group(3)), int(m.group(4)), float(m.group(5)) if m.group(5) else None)
    return out


def parse_turns(text: str):
    """Per-turn lines `[ n/13] ... decode X tok/s ... case C` of the LAST attempt of every arm: {arm: {case: (decode tok/s, prompt s)}}."""
    res, arm = {}, None
    for line in text.splitlines():
        m = re.match(r"^rep \d+ arm (\S+) \(attempt (\d+)\)", line)
        if m:
            arm = m.group(1)
            res[arm] = {}
            continue
        t = TURN.match(line)
        if t and arm and t.group(9):
            res[arm][t.group(9)] = (float(t.group(7)), float(t.group(6)))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stdout")
    ap.add_argument("--tsv", action="store_true")
    a = ap.parse_args()
    starts, lim = parse_stdout(open(a.stdout, encoding="utf-8", errors="replace").read())
    print(f"# limit {lim:g} tok/s; {len(starts)} starts")
    for s in starts:
        regime = "slow" if s.slow else "fast"
        for c, v in s.cases.items():
            print("\t".join(map(str, [s.idx, s.arm, c, "/".join(f"{x:g}" for x in v), s.prefill.get(c, ""), regime, s.foreign])))
    fast = fast_rows(starts)
    for ref in ("base", "base-late"):
        for arm, d in deltas(fast, ref).items():
            print(f"vs {ref}\t{arm}\t" + "  ".join(f"{c} {x:+.1f}%" for c, x in d.items() if x is not None))
    return 0


if __name__ == "__main__":
    sys.exit(main())
