"""ft_abort_rule.py - the early-abort rule of the fast-start driver (abtest_ft2/3.py), as a pure, testable policy.  Stdlib only, no GPU.

WHY (MEASURED 2026-12-06, stage ftval2 = results/ftval1.*): abtest_ft.py aborted EVERY start whose pack load ran below 0.8 GiB/s and redid it after 5 s, up to 3 times, for every arm.  The
box was in a slow-load state (7 of 12 starts loaded at 0.39-0.67 GiB/s; slow states come in RUNS of 3-4 starts = 5-7 minutes); the abort fires only AFTER the whole load ("loaded X GiB
at Y GiB/s" is printed when the load ends, 65-110 s), so each abort threw away a full load (777 s = the whole excess of that stage) and the 5 s redo landed in the same slow run; the
4th slow start of a slot was aborted too and its slot was LOST.  ftval3 (2026-12-07) then showed the opposite cost: ftval2's fix KEPT the first slow start of an anchor arm, and that slow
anchor made ecap-ref MUDDY (edit +13.6) while the same-session stock driver, which re-runs slow starts, got a clean PROMOTE (+36.4).  OWNER ORDER 2026-12-07: redo slow anchor starts.

THE RULE (one function, decision(); every number is an argument):
  1 a load at or above `rate` GiB/s (or with no rate, or the rule off) is KEPT;
  2 a load shorter than min_window_s (gib / rate) is never judged slow: KEPT;
  3 an ANCHOR arm (base*, warmup, base-late, the --early-anchor arms) is REDONE up to anchor_redos (2) times per slot: ABORT = the load is NOT-MEASURED (never START-FAILED, never a
    result); every other arm is aborted at most max_slot (1) time per slot; past the cap the start is KEPT and flagged slow_load (a slot is never lost);
  4 at most max_stage aborts and max_waste_s seconds of discarded loads per run; past either every slow start is KEPT and flagged;
  5 a slow start KEPT on an ANCHOR arm (all tries slow, or the budget gone) is flagged SLOW-KEPT and the verdict layer (ft_dv2.py) calls the run INCONCLUSIVE-REGIME: such an anchor can
    never produce PROMOTE / MUDDY by itself.
NUMBERS (anchor_redos 2, max_slot 1, max_stage 8, max_waste_s 900): loads are 65-110 s; one anchor slot costs at most 2 discarded loads (~220 s), a non-anchor slot at most 1 (~110 s);
the ftval run has 3 anchor slots (ecap-ref, base, base-late) = 6 aborts = ~660 s, plus 2 other aborts = ~220 s: 8 aborts, ~880 s = 14.7 min is the WORST CASE of wasted time and 900 s
covers it.  A slow run lasts 3-7 min, so 2 redos (~4 min apart from the start) often leave the run; when they do not, the third load is kept and flagged.
The end of the run prints EARLY-REPORT and, when a planned arm has no record, EARLY-FAIL (rc 2).
BOX-STATE GATE (FastLoadGate, driver flag --gate-fast-loads N, default off): before the first measured start, wait for N consecutive FAST engine loads (load-only probes), at most W minutes.
"""
import re
from typing import NamedTuple

LOADED = re.compile(r"loaded ([0-9.]+) GiB at ([0-9.]+) GiB/s")
KEEP, KEEP_SLOW, ABORT = "keep", "keep-slow", "abort"
GO, WAIT, GIVE_UP = "go", "wait", "give-up"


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


class Decision(NamedTuple):
    action: str
    reason: str


def decision(rate, gib, limit, min_window_s, anchor, slot_aborts, cap, aborts, max_stage, waste_s, max_waste_s):
    """THE decision function (pure): the action for a start that loaded at `rate` GiB/s (gib = pack GiB or None) against the slow limit `limit`.
    anchor = the arm is an anchor, slot_aborts = discarded loads of this slot so far, cap = aborts allowed for this slot (anchor_redos or max_slot),
    aborts / waste_s = the run's totals so far."""
    if limit <= 0 or rate is None or rate >= limit:
        return Decision(KEEP, "healthy or no load rate")
    load_s = (gib / rate) if (gib and rate > 0) else None
    if load_s is not None and load_s < min_window_s:
        return Decision(KEEP, "load of %.0f s is shorter than the %g s observation window" % (load_s, min_window_s))
    who = "anchor/base" if anchor else "arm"
    if slot_aborts >= cap:
        return Decision(KEEP_SLOW, "%s redo cap %d reached (%d discarded): the start is kept and flagged, never discarded" % (who, cap, slot_aborts))
    if aborts >= max_stage:
        return Decision(KEEP_SLOW, "run abort budget %d used" % max_stage)
    if load_s is not None and waste_s + load_s > max_waste_s:
        return Decision(KEEP_SLOW, "run time budget %g s of discarded loads would be exceeded" % max_waste_s)
    return Decision(ABORT, ("confirmed slow load %g < %g GiB/s after %.0f s" % (rate, limit, load_s)) if load_s else "slow load %g < %g GiB/s" % (rate, limit))


class AbortPolicy:
    """Counters around decision().  decide(slot, arm, rate, gib) -> Decision (a 2-tuple: action, reason)."""

    def __init__(self, rate=0.8, max_slot=1, anchor_redos=2, max_stage=8, max_waste_s=900.0, min_window_s=20.0, anchors=()):
        self.rate, self.max_slot, self.anchor_redos, self.max_stage = float(rate), int(max_slot), int(anchor_redos), int(max_stage)
        self.max_waste_s, self.min_window_s, self.anchors = float(max_waste_s), float(min_window_s), tuple(anchors)
        self.slot_aborts = {}
        self.aborts, self.waste_s, self.slow_kept = 0, 0.0, 0
        self.slow_anchor = []   # anchor arms whose slow start was KEPT: the verdict layer must call them INCONCLUSIVE-REGIME
        self.log = []           # (slot, arm, action, reason, rate)

    @property
    def max_redos(self):
        """the largest per-slot redo count the driver's loop must allow."""
        return max(self.max_slot, self.anchor_redos)

    def decide(self, slot, arm, rate, gib=None):
        anchor = is_anchor(arm, self.anchors)
        d = decision(rate, gib, self.rate, self.min_window_s, anchor, self.slot_aborts.get(slot, 0), self.anchor_redos if anchor else self.max_slot,
                     self.aborts, self.max_stage, self.waste_s, self.max_waste_s)
        if d.action == ABORT:
            self.slot_aborts[slot] = self.slot_aborts.get(slot, 0) + 1
            self.aborts += 1
            self.waste_s += (gib / rate) if (gib and rate) else 0.0
        elif d.action == KEEP_SLOW:
            self.slow_kept += 1
            if anchor:
                self.slow_anchor.append(arm)
        self.log.append((slot, arm, d.action, d.reason, rate))
        return d

    def report(self):
        return ("EARLY-REPORT aborts=%d not_measured_s=%.0f slow_kept=%d slow_anchor=%s (rate %g, anchor redos %d, other-arm cap %d, run cap %d aborts / %g s, window %g s)" % (
            self.aborts, self.waste_s, self.slow_kept, ",".join(self.slow_anchor) or "none", self.rate, self.anchor_redos, self.max_slot, self.max_stage, self.max_waste_s, self.min_window_s))


class FastLoadGate:
    """Box-state gate: feed(rate, elapsed_s) after each load-only probe.  GO after n consecutive loads at or above `rate`; GIVE_UP (proceed, flagged) once elapsed_s >= max_wait_s;
    otherwise WAIT.  A probe that failed (rate None) counts as slow."""

    def __init__(self, n, rate=0.8, max_wait_s=900.0):
        self.n, self.rate, self.max_wait_s = int(n), float(rate), float(max_wait_s)
        self.run, self.probes, self.log = 0, 0, []

    def feed(self, rate, elapsed_s):
        self.probes += 1
        self.run = self.run + 1 if (rate is not None and rate >= self.rate) else 0
        if self.run >= self.n:
            d = Decision(GO, "%d consecutive fast loads (last %g GiB/s)" % (self.run, rate))
        elif elapsed_s >= self.max_wait_s:
            d = Decision(GIVE_UP, "waited %.0f s of %g s, %d of %d fast loads in a row: the run goes on FLAGGED (gate timeout)" % (elapsed_s, self.max_wait_s, self.run, self.n))
        else:
            d = Decision(WAIT, "%d of %d fast loads in a row (rate %s)" % (self.run, self.n, "none" if rate is None else "%g" % rate))
        self.log.append((self.probes, rate, d))
        return d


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
