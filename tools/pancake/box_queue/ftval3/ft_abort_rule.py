#!/usr/bin/env python3
"""ft_abort_rule.py - the early-abort rule of the fast-start driver (abtest_ft2.py), as a pure, testable policy.  Stdlib only, no GPU.

WHY (MEASURED 2026-12-06, stage ftval2 = results/ftval1.*): abtest_ft.py aborted EVERY start whose pack load ran below 0.8 GiB/s and redid it after 5 s, up to 3 times,
for every arm.  The box was in a slow-load state (7 of the 12 starts of that stage loaded at 0.39-0.67 GiB/s; the slow state came in runs of 3 and 4 starts, i.e.
5-7 minutes); the abort fires only AFTER the whole load ("loaded X GiB at Y GiB/s" is printed when the load ends, ~65-110 s), so each abort threw away a full load (777 s
in total = 12.9 min = the whole excess of the stage) and the 5 s redo landed in the same slow run.  After the 3rd redo the 4th slow start was aborted as well and its slot was
LOST (no record, although the doc said 'then the start is kept').  Aborts were printed as START-FAILED, which the comparator counted as failures.

THE RULE (all numbers are arguments; defaults below):
  * never judge a load shorter than min_window_s (a small pack cannot be 'confirmed slow': gib / rate must be >= min_window_s);
  * anchor / base arms (names base*, warmup, the arms passed with --early-anchor) are never aborted while they hold fewer than anchor_floor kept starts: the first start
    of such an arm is KEPT and flagged slow_load (the comparison needs it; a missing base is worse than a slow one);
  * at most max_slot aborts per slot (default 1): the start after the cap is KEPT and flagged (never discarded, the slot cannot be lost);
  * at most max_stage aborts and max_waste_s seconds of discarded loads per run (defaults 2 and 300 s): past it every slow start is KEPT and flagged;
  * an aborted start is 'NOT-MEASURED' (never a result, never START-FAILED); every kept slow start is printed SLOW-KEPT and carries slow_load=<rate> in its record;
  * the end of the run prints EARLY-REPORT and, when a planned arm has no record, EARLY-FAIL with the reason (rc 2).
"""
import re

LOADED = re.compile(r"loaded ([0-9.]+) GiB at ([0-9.]+) GiB/s")
KEEP, KEEP_SLOW, ABORT = "keep", "keep-slow", "abort"


def parse_load(text):
    """(GiB, GiB/s) of the LAST 'loaded X GiB at Y GiB/s' in the text, or (None, None)."""
    m = LOADED.findall(text or "")
    if not m:
        return None, None
    return float(m[-1][0]), float(m[-1][1])


def is_anchor(name, anchors=(), warm="warmup", drift="base-late"):
    """Anchor / base arms: the names the comparison is judged against, plus the arms the caller names."""
    n = str(name)
    return n == warm or n == drift or n.startswith("base") or n in set(anchors) or n == "shared start"


class AbortPolicy:
    def __init__(self, rate=0.8, max_slot=1, max_stage=2, max_waste_s=300.0, min_window_s=20.0, anchor_floor=1, anchors=()):
        self.rate, self.max_slot, self.max_stage = float(rate), int(max_slot), int(max_stage)
        self.max_waste_s, self.min_window_s, self.anchor_floor = float(max_waste_s), float(min_window_s), int(anchor_floor)
        self.anchors = tuple(anchors)
        self.slot_aborts = {}
        self.kept = {}
        self.aborts = 0
        self.waste_s = 0.0
        self.slow_kept = 0
        self.log = []   # (slot, arm, action, reason, rate)

    def decide(self, slot, arm, rate, gib=None):
        """(action, reason) for the start of `slot` (any hashable) of arm `arm` that just finished loading at `rate` GiB/s (gib = pack GiB, None = unknown)."""
        if self.rate <= 0 or rate is None or rate >= self.rate:
            return self._rec(slot, arm, KEEP, "healthy or no load rate", rate)
        load_s = (gib / rate) if (gib and rate > 0) else None
        if load_s is not None and load_s < self.min_window_s:
            return self._rec(slot, arm, KEEP, f"load of {load_s:.0f} s is shorter than the {self.min_window_s:g} s observation window", rate)
        if is_anchor(arm, self.anchors) and self.kept.get(arm, 0) < self.anchor_floor:
            return self._rec(slot, arm, KEEP_SLOW, f"anchor/base arm {arm} holds {self.kept.get(arm, 0)} of {self.anchor_floor} kept start(s): never aborted below the floor", rate)
        if self.slot_aborts.get(slot, 0) >= self.max_slot:
            return self._rec(slot, arm, KEEP_SLOW, f"slot redo cap {self.max_slot} reached: the start is kept, never discarded", rate)
        if self.aborts >= self.max_stage:
            return self._rec(slot, arm, KEEP_SLOW, f"stage abort budget {self.max_stage} used", rate)
        if load_s is not None and self.waste_s + load_s > self.max_waste_s:
            return self._rec(slot, arm, KEEP_SLOW, f"stage time budget {self.max_waste_s:g} s of discarded loads would be exceeded", rate)
        self.slot_aborts[slot] = self.slot_aborts.get(slot, 0) + 1
        self.aborts += 1
        self.waste_s += load_s or 0.0
        return self._rec(slot, arm, ABORT, f"confirmed slow load {rate:g} < {self.rate:g} GiB/s after {load_s:.0f} s" if load_s else f"slow load {rate:g} < {self.rate:g} GiB/s", rate)

    def note_kept(self, arm, n=1):
        """A record of `arm` was written (the anchor floor counts these)."""
        self.kept[arm] = self.kept.get(arm, 0) + n

    def _rec(self, slot, arm, action, reason, rate):
        if action == KEEP_SLOW:
            self.slow_kept += 1
        self.log.append((slot, arm, action, reason, rate))
        return action, reason

    def report(self):
        return (f"EARLY-REPORT aborts={self.aborts} not_measured_s={self.waste_s:.0f} slow_kept={self.slow_kept} "
                f"(rate {self.rate:g}, per-slot cap {self.max_slot}, stage cap {self.max_stage}, budget {self.max_waste_s:g} s, window {self.min_window_s:g} s, anchor floor {self.anchor_floor})")


# ---- replay of a saved driver stdout (tests, and reading a finished stage) -------------------------------------------------------------------------------------------
START_FAILED = re.compile(r"^START-FAILED (\S+) (.*)$", re.M)


def starts_of(stdout):
    """One dict per engine start of a saved driver stdout, in order: {t, rate, outcome, arm}.  outcome = kept | early-abort | other-failure.
    A start is the span from a STARTDIAG line to the next one; the arm is the one named by the closing 'rep N arm' / 'EARLY-ABORT arm' line."""
    out, cur = [], None
    for line in (stdout or "").splitlines():
        if line.startswith("STARTDIAG "):
            if cur:
                out.append(cur)
            m = re.match(r"STARTDIAG (\S+)", line)
            cur = {"t": m.group(1) if m else "", "rate": None, "outcome": None, "arm": None, "pack_gib": None}
            continue
        if cur is None:
            continue
        m = re.match(r"STARTLOAD \S+ loaded ([0-9.]+) GiB at ([0-9.]+) GiB/s", line)
        if m:
            cur["pack_gib"], cur["rate"] = float(m[1]), float(m[2])
            continue
        m = re.match(r"EARLY-ABORT (\S+): pack load ([0-9.]+) GiB/s", line)
        if m and cur["outcome"] is None:
            cur["outcome"], cur["arm"] = "early-abort", m[1]
            continue
        m = re.match(r"rep \d+ (\S+?):? +(short|edit|long|prefill|cold|FAILED)", line)
        if m and cur["outcome"] is None:
            cur["arm"] = m[1].rstrip(":")
            cur["outcome"] = "other-failure" if m[2] == "FAILED" else "kept"
    if cur:
        out.append(cur)
    return out


def classify(stdout):
    """{'kept': n, 'early-abort': n, 'other-failure': n, 'unclassified': n, 'wasted_s': seconds of the aborted starts (STARTDIAG to the next STARTDIAG)}."""
    import datetime as dt
    st = starts_of(stdout)
    res = {"kept": 0, "early-abort": 0, "other-failure": 0, "unclassified": 0, "wasted_s": 0.0}
    for i, s in enumerate(st):
        res[s["outcome"] or "unclassified"] = res.get(s["outcome"] or "unclassified", 0) + 1
        if s["outcome"] == "early-abort" and i + 1 < len(st):
            f = "%Y-%m-%dT%H:%M:%S"
            res["wasted_s"] += (dt.datetime.strptime(st[i + 1]["t"], f) - dt.datetime.strptime(s["t"], f)).total_seconds()
    return res
