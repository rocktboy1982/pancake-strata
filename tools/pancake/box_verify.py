#!/usr/bin/env python3
"""box_verify.py - check the numbers that TEST_LEDGER.md / MOD_PLAN.md / LEADS.md quote about the box runs of 2026-12-02 against the raw archive
bench/results/2026-12-02-box (see box_numbers.py for how a raw row is read) and write bench/results/2026-12-02-box/verification.tsv.

One row per claim: doc, row id, claim (as written), claimed value, raw value, ref (which raw number it was compared to: fast row against the
fast base row `fast/base`, against base-late `fast/late`, the harness verdict line `verdict`, the harness table `table`, a raw field `raw`),
match yes (the claimed number is the raw number rounded to the decimals written) / approx (within 1 tok/s or 1 percentage point) / no, note.
For a claim the best of the candidate references is taken and named; the `note` says when only the harness verdict (not the fast row the
docs say they judge) agrees.

    python tools/pancake/box_verify.py            writes verification.tsv and prints the MISMATCHES
Tests: python -m pytest -q tools/pancake/test_box_verify.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import box_numbers as bn  # noqa: E402

BOX = Path(__file__).resolve().parents[2] / "bench/results/2026-12-02-box"
_cache: dict = {}


def stage(name):
    if name not in _cache:
        p = BOX / name / f"{name}.stdout"
        text = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
        starts, lim = bn.parse_stdout(text)
        _cache[name] = dict(text=text, starts=starts, fast=bn.fast_rows(starts), verdict=bn.parse_verdict(text), table=bn.parse_table(text), limit=lim)
    return _cache[name]


def fv(st, arm, case, k=None):
    """Fast-row value: metric of the case (k=None), or the k-th raw number (0 cold / 1 warm)."""
    s = stage(st)["fast"][arm]
    return s.decode(case) if k is None else s.cases[case][k]


def pf(st, arm, case):
    return stage(st)["fast"][arm].prefill[case]


def fd(st, arm, case, ref="base", k=None):
    f = stage(st)["fast"]
    a, b = f[arm], f[ref]
    if k is None:
        return bn.pct(a.decode(case), b.decode(case))
    return bn.pct(a.cases[case][k], b.cases[case][k])


def vd(st, arm, case):
    return stage(st)["verdict"][1][arm][case]


def drift(st, case):
    return stage(st)["verdict"][0][case]


def td(st, arm, case):
    return stage(st)["table"][(case, arm)][2]


def tm(st, arm, case):
    return stage(st)["table"][(case, arm)][0]


def fcr(st, only_fast=False):
    v = [s.foreign for s in stage(st)["starts"] if s.foreign is not None and (not only_fast or not s.slow)]
    return min(v), max(v)


ROWS: list = []


def decimals(c: str) -> int:
    m = re.search(r"\.(\d+)", c)
    return len(m.group(1)) if m else 0


def chk(docs, claim, claimed, cands, note="", strict=False):
    """docs: 'ledger T-1927' or a list of such labels; cands: list of (ref, raw value) tried in order."""
    if isinstance(docs, str):
        docs = [docs]
    cs = str(claimed)
    cv = float(cs.replace("+", ""))
    d = decimals(cs)
    best = None
    for ref, raw in cands:
        if raw is None:
            continue
        diff = abs(cv - raw)
        ok = "yes" if round(raw, d) == round(cv, d) or diff <= 0.5 * 10 ** -d + 1e-9 else ("approx" if diff <= 1.0 and not strict else "no")
        rank = {"yes": 0, "approx": 1, "no": 2}[ok]
        if best is None or rank < best[0] or (rank == best[0] and diff < best[3] - 0.05):
            best = (rank, ok, ref, diff, raw)
    for doc in docs:
        dname, _, rid = doc.partition(" ")
        if best is None:
            ROWS.append((dname, rid, claim, cs, "", "", "no", "no raw value found"))
        else:
            n = note
            if cands and best[2] != cands[0][0]:
                n = (n + "; " if n else "") + f"agrees with {best[2]} only"
            ROWS.append((dname, rid, claim, cs, f"{best[4]:.2f}", best[2], best[1], n))


def pc(st, arm, case, claimed, docs, ref=("base", "late"), k=None, claim=None, note="", verdict=True):
    cands = []
    for r in ref:
        rr = "base-late" if r == "late" else "base"
        try:
            cands.append((f"fast/{r}", fd(st, arm, case, rr, k)))
        except KeyError:
            pass
    if verdict:
        try:
            cands.append(("verdict", vd(st, arm, case)))
        except KeyError:
            pass
        try:
            cands.append(("table", td(st, arm, case)))
        except KeyError:
            pass
    chk(docs, claim or f"{st} {arm} {case}" + (" cold" if k == 0 else " warm" if k == 1 else "") + " %", claimed, cands, note)


def val(st, arm, case, claimed, docs, k=None, claim=None, note=""):
    chk(docs, claim or f"{st} {arm} {case} value", claimed, [("fast/raw", fv(st, arm, case, k))], note)


def raw(docs, claim, claimed, rawv, ref="raw", note=""):
    chk(docs, claim, claimed, [(ref, rawv)], note)


L = "ledger "
M = "MOD_PLAN "


def claims():
    # ---- T-1927 sc1
    T = L + "T-1927"
    MP = M + "results-table(sc1)"
    val("sc1", "base", "edit", "77.9", T, 0, "base edit cold")
    val("sc1", "base", "edit", "124.3", T, 1, "base edit warm")
    raw(T, "base edit mean (101)", "101", tm("sc1", "base", "edit"), "table")
    val("sc1", "base", "longdec32k", "61.2", T)
    raw(T, "base short mean (92.7)", "92.7", tm("sc1", "base", "short"), "table")
    pc("sc1", "plus-ecap0-from5", "edit", "+45", [T, MP], ref=("base",), claim="ECAP edit % (harness table +44.8)")
    val("sc1", "plus-ecap0-from5", "edit", "137.4", T, 0, "ECAP edit cold")
    val("sc1", "plus-ecap0-from5", "edit", "155.3", T, 1, "ECAP edit warm")
    pc("sc1", "plus-ecap0-from5", "longdec32k", "+5.9", [T, MP])
    pc("sc1", "plus-ecap0-from5", "short", "+8.3", [T, MP])
    pc("sc1", "plus-defer", "edit", "-3.5", [T, MP], claim="deferral alone edit %")
    pc("sc1", "plus-ecap0-from5-defer", "edit", "+52", [T, MP], claim="combo edit % (harness table; the fast row is lower)",
       note="the +52% is the harness table (mean of a slow and a fast start); fast row is +47.1%")
    pc("sc1", "plus-ecap0-from5-defer", "longdec32k", "+6.9", [T, MP], claim="combo longdec32k % on the fast row", ref=("base",), verdict=False)
    raw([T, MP], "combo longdec32k -20.8% in the harness table", "-20.8", td("sc1", "plus-ecap0-from5-defer", "longdec32k"), "table")
    val("sc1", "plus-ecap0-from5-defer", "longdec32k", "65.4", T, claim="combo fast longdec32k row")
    # ---- s753 family
    raw(L + "T-1928", "ple-early prompt time %", "+8.9", _replay("s753", "plus-ple-early"), "replay verdict")
    raw(L + "T-1928", "cache-1g prompt time %", "-12.6", _replay("s753", "plus-ple-early-cache-1g"), "replay verdict")
    raw(L + "T-1931", "ple-early prompt time %", "+17.1", _replay("s753q", "plus-ple-early"), "replay verdict")
    raw(L + "T-1931", "cache-1g prompt time %", "+6.9", _replay("s753q", "plus-ple-early-cache-1g"), "replay verdict")
    T = L + "T-1929"
    pc("s753b", "plus-ple-early", "short", "-13.9", T, ref=(), verdict=True)
    raw(T, "ple-early long32k first-start prefill row (slow)", "1437", stage("s753b")["starts"][1].prefill["long32k"], "raw prefill")
    pc("s753b", "plus-ple-early-cache-1g", "short", "+0.5", T)
    pc("s753b", "plus-ple-early-cache-1g", "long32k", "-0.8", T)
    T = [L + "T-1930", M + "results-table(s753r)"]
    pc("s753c", "plus-ple-early", "short", "-2.6", T, ref=(), note="stage is s753c in the raw archive (docs say s753r)")
    pc("s753c", "plus-ple-early", "long32k", "-0.9", T, ref=())
    pc("s753c", "plus-ple-early-cache-1g", "short", "-3.1", T, ref=())
    pc("s753c", "plus-ple-early-cache-1g", "long32k", "-0.9", T, ref=())
    pfs = [pf("s753c", a, "long32k") for a in ("base", "plus-ple-early", "plus-ple-early-cache-1g", "base-late")]
    raw(L + "T-1930", "fast rows 2086 (min of the prefill)", "2086", min(pfs), "raw prefill")
    raw(L + "T-1930", "fast rows 2107 (max of the prefill)", "2107", max(pfs), "raw prefill")
    # ---- s522
    T = [L + "T-1932", M + "results-table(s522)"]
    pc("s522", "plus-spec-adapt", "edit", "-1.7", T, ref=())
    pc("s522", "plus-spec-adapt", "short", "+9.8", T, ref=())
    pc("s522", "plus-spec-adapt", "longdec32k", "-3.9", T, ref=())
    # ---- s512 / s512c
    T = [L + "T-1933", M + "results-table(s512)"]
    pc("s512", "plus-tail-auto", "edit", "+8.6", T)
    pc("s512", "plus-tail-auto", "long64k", "-0.8", T)
    pc("s512", "plus-tail-auto", "longdec32k", "-2.5", T,
       note="fast row is -4.6% against base and -0.2% against base-late; -2.5 is the harness verdict")
    raw(T, "base drift longdec32k -4.5", "-4.5", drift("s512", "longdec32k"), "verdict drift")
    T = [L + "T-1934", M + "results-table(s512c)"]
    pc("s512c", "plus-tail-auto", "edit", "+2.4", T, ref=("base",), claim="tail-auto edit % (STILL-SLOW arm)")
    pc("s512c", "plus-tail-auto-clock", "edit", "+7.0", T, ref=("base",))
    pc("s512c", "plus-tail-auto-clock", "long64k", "-1.9", T, ref=("base",), verdict=False)
    pc("s512c", "plus-tail-auto-clock", "longdec32k", "-2.0", T, ref=("base",), verdict=False)
    raw(L + "T-1934", "tail-auto arm STILL-SLOW (no fast start)", "1", float(stage("s512c")["fast"]["plus-tail-auto"].slow), "raw regime")
    # ---- s525 / s525c
    T = L + "T-1935"
    pc("s525", "plus-df2-ring-f16", "edit", "+12", T, ref=(), claim="harness edit %", note="harness verdict +12.4")
    pc("s525", "plus-df2-ring-f16", "short", "+18", T, ref=())
    pc("s525", "plus-df2-ring-f16", "longdec32k", "+23", T, ref=())
    T = [L + "T-1936", M + "results-table(s525c)"]
    pc("s525c", "plus-df2-ring-f16", "edit", "-1.6", T, ref=("base",), verdict=False)
    pc("s525c", "plus-df2-ring-f16", "short", "+0.3", T, ref=("base",), verdict=False)
    pc("s525c", "plus-df2-ring-f16", "longdec32k", "-6.2", T, ref=("base",), verdict=False)
    pc("s525c", "plus-df2-ring-f16", "longdec32k", "+7", L + "T-1936", ref=("late",), verdict=False, claim="longdec32k against base-late %")
    # ---- s523
    T = [L + "T-1937", M + "results-table(s523)"]
    pc("s523", "plus-df2-gemm-ncols", "edit", "+0.9", T, ref=())
    pc("s523", "plus-df2-gemm-ncols", "longdec32k", "+0.4", T, ref=())
    raw(T, "base drift edit 4-5% (4.7)", "4.7", drift("s523", "edit"), "verdict drift", note="doc says 4-5%")
    raw(T, "base drift longdec32k (4.0)", "4.0", drift("s523", "longdec32k"), "verdict drift")
    # ---- s524b
    T = [L + "T-1938", M + "results-table(s524b)"]
    pc("s524b", "plus-prefix-1", "edit", "-3", T, ref=("late", "base"), verdict=False, note="fast row against base-late -3.7%; against base -0.5%")
    pc("s524b", "plus-prefix-1", "longdec32k", "-0.8", T, ref=("late", "base"), verdict=False)
    # ---- s610
    T = [L + "T-1939", M + "results-table(s610)"]
    pc("s610", "plus-restore-2", "short", "+3.2", T, ref=())
    pc("s610", "plus-restore-2", "long64k", "-3.9", T, ref=())
    pc("s610", "plus-restore-2", "long100k", "+3.4", T, ref=())
    # ---- s950
    T = [L + "T-1940", M + "results-table(s950)"]
    pc("s950", "plus-ktune-topk", "short", "+0.6", T, ref=("base",), k=0, verdict=False, claim="short cold %", note="doc says 'two arms': there is one arm, the two numbers are cold / warm")
    pc("s950", "plus-ktune-topk", "short", "+2.8", T, ref=("base",), k=1, verdict=False, claim="short warm %")
    pc("s950", "plus-ktune-topk", "long64k", "+0.5", T, ref=("base",), verdict=False, claim="long64k prefill %")
    # ---- gpuprof
    gp = (BOX / "gpuprof/gpuprof.stdout").read_text(encoding="utf-8", errors="replace")
    ph = gp.split("== phase prefill64k")[1].split("== phase")[0]

    def share(pat):
        m = re.search(r"^\s+" + pat + r"\s+[\d.]+\s+([\d.]+)%", ph, re.M)
        return float(m.group(1)) if m else None
    T = [L + "T-1941", M + "results-table(gpuprof)"]
    raw(T, "prefill 25.4%", "25.4", share(r"strata::prefill::"), "gpuprof prefill64k")
    raw(T, "prefill::fused 23.7%", "23.7", share(r"strata::prefill::fused::"), "gpuprof prefill64k")
    raw(T, "kernels 21.5%", "21.5", share(r"strata::kernels::"), "gpuprof prefill64k")
    raw(T, "pfg::kernel_bk64 21.1%", "21.1", share(r"pfg::kernel_bk64"), "gpuprof prefill64k")
    raw(T, "hipBLASLt MT96x96x32 5.4%", "5.4", share(r"Cijk_\S*MT96x96x32_MI"), "gpuprof prefill64k")
    # ---- s951
    T = [L + "T-1947", M + "results-table(s951)"]
    pc("s951", "plus-ktune-scores", "edit", "-7.4", T, ref=())
    pc("s951", "plus-ktune-scores", "longdec32k", "-1.7", T, ref=())
    bl = [x.prefill["longdec32k"] for x in stage("s951")["starts"] if x.arm == "base-late"]
    raw(L + "T-1947", "base-late slow starts prompt tok/s low 1240", "1240", min(bl), "raw prefill")
    raw(L + "T-1947", "base-late slow starts prompt tok/s high 1451", "1451", max(bl), "raw prefill")
    # ---- cpk1 / cpk1c
    T = L + "T-1948"
    val("cpk1", "base", "edit", "74.2", T, 0)
    val("cpk1", "base", "edit", "119.6", T, 1)
    val("cpk1", "base", "longdec32k", "57.3", T)
    for arm, e0, e1, lg in (("plus-iq2xs-sctab", "+0.1", "+0.6", "+2.4"), ("plus-iq2xs-gupair", "+0.3", "+2.2", "+5.4"), ("plus-silu-vexp", "+0.3", "+1.2", "+3.0")):
        pc("cpk1", arm, "edit", e0, T, ref=("base",), k=0, verdict=False, claim=f"{arm} edit cold %")
        pc("cpk1", arm, "edit", e1, T, ref=("base",), k=1, verdict=False, claim=f"{arm} edit warm %")
        pc("cpk1", arm, "longdec32k", lg, T, ref=("base",), verdict=False, claim=f"{arm} longdec32k %")
    pc("cpk1", "plus-iq2xs-gupair", "longdec32k", "+1.5", T, ref=("late",), verdict=False, claim="gupair longdec32k against base-late %")
    val("cpk1", "base-late", "longdec32k", "59.5", T, claim="base-late longdec32k")
    raw(T, "drift longdec32k +31.6 (slow early base)", "31.6", drift("cpk1", "longdec32k"), "verdict drift")
    T = L + "T-1949"
    val("cpk1c", "base", "edit", "76.7", T, 0)
    val("cpk1c", "base", "edit", "123.5", T, 1)
    val("cpk1c", "base", "longdec32k", "57.8", T)
    for arm, e0, e1, lg in (("plus-iq2xs-sctab", "-1.0", "-0.6", "+1.7"), ("plus-iq2xs-gupair", "-4.8", "-1.5", "+1.7"), ("plus-silu-vexp", "-3.1", "+1.5", "-1.4")):
        pc("cpk1c", arm, "edit", e0, T, ref=("base",), k=0, verdict=False, claim=f"{arm} edit cold %")
        pc("cpk1c", arm, "edit", e1, T, ref=("base",), k=1, verdict=False, claim=f"{arm} edit warm %")
        pc("cpk1c", arm, "longdec32k", lg, T, ref=("base",), verdict=False, claim=f"{arm} longdec32k %")
    raw(T, "drift edit -19% (slow base-late)", "-19.2", drift("cpk1c", "edit"), "verdict drift", note="doc says -19%")
    raw(T, "base prefill 2113", "2113", pf("cpk1c", "base", "longdec32k"), "raw prefill")
    # ---- s537 / s537c
    T = [L + "T-1950", M + "results-table(s537)"]
    val("s537", "plus-kmiss-2-4", "edit", "88.5", T, 0)
    val("s537", "plus-kmiss-2-4", "edit", "124.7", T, 1)
    val("s537", "base", "edit", "82.7", T, 0)
    val("s537", "base", "edit", "127.2", T, 1)
    pc("s537", "plus-kmiss-2-4", "edit", "+7", T, ref=("base",), k=0, verdict=False, claim="edit cold %")
    pc("s537", "plus-kmiss-2-4", "edit", "-2", T, ref=("base",), k=1, verdict=False, claim="edit warm %")
    val("s537", "plus-kmiss-2-4", "longdec32k", "65.9", T)
    val("s537", "base", "longdec32k", "59.0", T)
    pc("s537", "plus-kmiss-2-4", "longdec32k", "+11.7", T, ref=("base",), verdict=False)
    pc("s537", "plus-kmiss-2-4", "longdec32k", "+15", T, ref=("late",), verdict=False, claim="longdec32k against base-late %")
    val("s537", "base-late", "longdec32k", "57.1", T)
    raw(L + "T-1950", "first start slow prefill 1612", "1612", stage("s537")["starts"][1].prefill["longdec32k"], "raw prefill")
    raw(L + "T-1950", "recovered start prefill 2018", "2018", pf("s537", "plus-kmiss-2-4", "longdec32k"), "raw prefill")
    T = [L + "T-1951", M + "results-table(s537c)"]
    pc("s537c", "plus-kmiss-2-4", "edit", "+4.1", T, ref=("base",), verdict=False)
    pc("s537c", "plus-kmiss-2-4", "longdec32k", "+2.3", T, ref=("base",), verdict=False)
    pc("s537c", "plus-kmiss-2-4", "longdec32k", "+7.8", T, ref=("late",), verdict=False, claim="longdec32k against base-late %")
    chk(L + "T-1951", "harness edit +3.8", "+3.8", [("verdict", vd("s537c", "plus-kmiss-2-4", "edit"))])
    chk(L + "T-1951", "harness longdec32k +5.0", "+5.0", [("verdict", vd("s537c", "plus-kmiss-2-4", "longdec32k"))])
    raw(L + "T-1951", "drift edit +0.7", "+0.7", drift("s537c", "edit"), "verdict drift")
    raw(L + "T-1951", "drift longdec32k -5.2", "-5.2", drift("s537c", "longdec32k"), "verdict drift")
    # ---- s504
    T = [L + "T-1952", M + "results-table(s504)"]
    pc("s504", "plus-cpu-reduce-miss", "edit", "+1.7", T, ref=(), note="harness verdict; the fast row is -8.2% against base")
    pc("s504", "plus-cpu-reduce-miss", "longdec32k", "-3.8", T, ref=())
    raw(L + "T-1952", "drift edit -0.7", "-0.7", drift("s504", "edit"), "verdict drift")
    raw(L + "T-1952", "drift longdec32k -3.9", "-3.9", drift("s504", "longdec32k"), "verdict drift")
    # ---- s500
    T = [L + "T-1953", M + "results-table(s500)"]
    pc("s500", "plus-q36-requant-down", "edit", "+3.7", T, ref=())
    pc("s500", "plus-q36-requant-down", "short", "+1.7", T, ref=())
    lo, hi = fcr("s500")
    raw(L + "T-1953", "foreign CPU min 16%", "16", lo, "raw foreign CPU")
    raw(L + "T-1953", "foreign CPU max 20%", "20", hi, "raw foreign CPU")
    # ---- r501f
    raw(L + "T-1954", "prompt time %", "+45.8", _replay("r501f", "plus-snapshot-pin-pool0", "base-pool0"), "replay verdict")
    # ---- m974
    T = [L + "T-1961", M + "results-table(m974)"]
    for a, c, k, v in (("base", "short", 0, "99.2"), ("base", "short", 1, "95.7"), ("base", "edit", 0, "76.1"), ("base", "edit", 1, "127.4"),
                       ("plus-mtp-drafting", "short", 0, "99.3"), ("plus-mtp-drafting", "short", 1, "91.2"), ("plus-mtp-drafting", "edit", 0, "79.7"),
                       ("plus-mtp-drafting", "edit", 1, "111.0"), ("plus-dual-learn", "short", 0, "98.7"), ("plus-dual-learn", "short", 1, "96.0"),
                       ("plus-dual-learn", "edit", 0, "76.0"), ("plus-dual-learn", "edit", 1, "124.9")):
        val("m974", a, c, v, T, k, f"{a} {c} {'cold' if k == 0 else 'warm'}")
    for a, c, v in (("base", "longdec32k", "58.9"), ("base", "longdec64k", "79.9"), ("plus-mtp-drafting", "longdec32k", "57.4"), ("plus-mtp-drafting", "longdec64k", "75.8"),
                    ("plus-dual-learn", "longdec32k", "58.3"), ("plus-dual-learn", "longdec64k", "81.2")):
        val("m974", a, c, v, T)
    pc("m974", "plus-mtp-drafting", "edit", "-13", T, ref=("base",), k=1, verdict=False, claim="MTP warm edit %")
    pc("m974", "plus-mtp-drafting", "longdec32k", "-2.5", T, ref=("base",), verdict=False)
    pc("m974", "plus-mtp-drafting", "longdec64k", "-5", T, ref=("base",), verdict=False)
    pc("m974", "plus-dual-learn", "longdec64k", "+1.6", T, ref=("base",), verdict=False)
    ms = stage("m974")["starts"]
    bl = [s for s in ms if s.arm == "base-late"]
    chk(L + "T-1961", "base-late short cold 96.1", "96.1", [("raw", bl[0].cases["short"][0])])
    chk(L + "T-1961", "base-late short warm 100.4", "100.4", [("raw", bl[0].cases["short"][1])])
    chk(L + "T-1961", "base-late edit cold 73.5", "73.5", [("raw", bl[0].cases["edit"][0])])
    chk(L + "T-1961", "base-late edit warm 124.6", "124.6", [("raw", bl[0].cases["edit"][1])])
    chk(L + "T-1961", "base-late longdec32k low 57.9", "57.9", [("raw", min(s.cases["longdec32k"][0] for s in bl))])
    chk(L + "T-1961", "base-late longdec32k high 59.4", "59.4", [("raw", max(s.cases["longdec32k"][0] for s in bl))])
    chk(L + "T-1961", "base-late longdec64k low 77.3", "77.3", [("raw", min(s.cases["longdec64k"][0] for s in bl))])
    chk(L + "T-1961", "base-late longdec64k high 81.0", "81.0", [("raw", max(s.cases["longdec64k"][0] for s in bl))])
    dual = [s for s in ms if s.arm == "plus-dual"]
    chk(L + "T-1961", "dual slow starts prefill low 1530", "1530", [("raw prefill", min(s.prefill["longdec32k"] for s in dual))])
    chk(L + "T-1961", "dual slow starts prefill high 1599", "1599", [("raw prefill", max(s.prefill["longdec32k"] for s in dual))])
    chk(L + "T-1961", "MTP start prefill 2024", "2024", [("raw prefill", pf("m974", "plus-mtp-drafting", "longdec32k"))])
    chk(L + "T-1961", "dual-learn start prefill 1996", "1996", [("raw prefill", pf("m974", "plus-dual-learn", "longdec32k"))])
    # ---- tune1d
    T = [L + "T-1962", M + "results-table(tune1d)"]
    for a, c, k, v in (("base", "short", 0, "103.3"), ("base", "short", 1, "90.4"), ("base", "edit", 0, "73.7"), ("base", "edit", 1, "119.9"),
                       ("plus-ecap", "edit", 0, "143.1"), ("plus-ecap", "edit", 1, "168.5"), ("plus-adapt-1-32", "edit", 0, "84.3"),
                       ("plus-adapt-1-32", "edit", 1, "131.3"), ("plus-exact-stack", "edit", 0, "103.5"), ("plus-exact-stack", "edit", 1, "124.4"),
                       ("plus-all", "edit", 0, "147.6"), ("plus-all", "edit", 1, "157.8")):
        val("tune1d", a, c, v, T, k, f"{a} {c} {'cold' if k == 0 else 'warm'}")
    chk(T, "base long3k decode 97.3", "97.3", [("raw first number of the long3k case (decode)", fv("tune1d", "base", "long3k", 0))],
        note="the long3k figures of the row are the DECODE tok/s during the 3K request; the harness metric for long3k is prompt tok/s (+1.2/-0.7/+1.8%)")
    for a, c, v in (("base", "longdec32k", "55.4"), ("plus-ecap", "longdec32k", "66.0"), ("plus-exact-stack", "longdec32k", "64.3"), ("plus-all", "longdec32k", "67.8")):
        val("tune1d", a, c, v, T)
    for a, e0, e1, lg, s0, s1, l3 in (("plus-ecap", "+94", "+41", "+19", "+2", "+17", "+2"), ("plus-adapt-1-32", "+14", "+9.5", "+4", "-12", "+8", None),
                                      ("plus-exact-stack", "+40", "+4", "+16", "-4", "+14", "-3"), ("plus-all", "+100", "+32", "+22", "0", "+19", "+1.7")):
        pc("tune1d", a, "edit", e0, T, ref=("base",), k=0, verdict=False, claim=f"{a} edit cold %")
        pc("tune1d", a, "edit", e1, T, ref=("base",), k=1, verdict=False, claim=f"{a} edit warm %")
        pc("tune1d", a, "longdec32k", lg, T, ref=("base",), verdict=False, claim=f"{a} longdec32k %")
        pc("tune1d", a, "short", s0, T, ref=("base",), k=0, verdict=False, claim=f"{a} short cold %")
        pc("tune1d", a, "short", s1, T, ref=("base",), k=1, verdict=False, claim=f"{a} short warm %")
        if l3:
            pc("tune1d", a, "long3k", l3, T, ref=("base",), k=0, verdict=False, claim=f"{a} long3k decode %")
    chk(L + "T-1962", "plus-all vs plus-ecap edit cold +3%", "+3", [("fast", bn.pct(fv("tune1d", "plus-all", "edit", 0), fv("tune1d", "plus-ecap", "edit", 0)))])
    chk(L + "T-1962", "plus-all vs plus-ecap edit warm -6%", "-6", [("fast", bn.pct(fv("tune1d", "plus-all", "edit", 1), fv("tune1d", "plus-ecap", "edit", 1)))])
    chk(L + "T-1962", "plus-all vs plus-ecap longdec32k +2.7%", "+2.7", [("fast", bn.pct(fv("tune1d", "plus-all", "longdec32k"), fv("tune1d", "plus-ecap", "longdec32k")))])
    for a, v in (("base", "2076"), ("plus-ecap", "2088"), ("plus-adapt-1-32", "2108"), ("plus-exact-stack", "2066"), ("plus-all", "2022")):
        chk(L + "T-1962", f"{a} prefill {v}", v, [("raw prefill", pf("tune1d", a, "longdec32k"))])
    lo, hi = fcr("tune1d")
    chk([L + "T-1962", L + "T-1967"], "foreign CPU 11-16% on every start (min)", "11", [("raw foreign CPU, all tune1d starts", lo)], note="doc says 11-16% on every start")
    chk([L + "T-1962", L + "T-1967"], "foreign CPU 11-16% on every start (max)", "16", [("raw foreign CPU, all tune1d starts", hi)])
    slow_late = [s.prefill["longdec32k"] for s in stage("tune1d")["starts"] if s.arm in ("base-late", "plus-all-late")]
    chk(L + "T-1962", "late arms slow prefill low 1395", "1395", [("raw prefill", min(slow_late))])
    chk(L + "T-1962", "late arms slow prefill high 1740", "1740", [("raw prefill", max(slow_late))], note="doc: 1395-1740; plus-all-late max is 1709, base-late max 1740")
    # ---- tune2
    T = [L + "T-1963", M + "results-table(tune2)"]
    st2 = stage("tune2")["starts"]

    def two(arm, case, k=None, late=None):
        """Mean over the fast starts of an arm and its late repeat."""
        arms = [arm] + ([late] if late else [])
        v = []
        for a in arms:
            s = stage("tune2")["fast"][a]
            v.append(s.decode(case) if k is None else s.cases[case][k])
        return sum(v) / len(v)
    base = {("short", 0): "95.5", ("short", 1): "99.1", ("edit", 0): "70.9", ("edit", 1): "125.1", ("longdec32k", None): "58.7", ("longdec64k", None): "83.1"}
    for (c, k), v in base.items():
        chk(T, f"base {c} {'cold' if k == 0 else 'warm' if k == 1 else ''}", v, [("raw fast", two("base", c, k))])
    groups = (("DFlash2 stack (plus-all + late)", "plus-all", "plus-all-late", ("107.7", "108.9", "154.0", "166.7", "69.2", "75.9")),
              ("dual learn (plus-all-dual + late)", "plus-all-dual", "plus-all-dual-late", ("99.2", "105.9", "150.8", "172.2", "70.4", "78.3")),
              ("dual size prior (plus-all-dual-route)", "plus-all-dual-route", None, ("103.6", "107.5", "148.3", "155.6", "72.3", "63.2")),
              ("MTP + lookup-12", "plus-all-mtp-lookup12", None, ("102.7", "107.2", "143.7", "149.0", "73.5", "85.6")),
              ("dual + lookup-12", "plus-all-dual-lookup12", None, ("102.4", "105.9", "149.3", "157.7", "69.5", "77.6")))
    keys = (("short", 0), ("short", 1), ("edit", 0), ("edit", 1), ("longdec32k", None), ("longdec64k", None))
    mean = {}
    for name, arm, late, vals in groups:
        for (c, k), v in zip(keys, vals):
            raw_v = two(arm, c, k, late)
            mean[(arm, c, k)] = raw_v
            chk(T, f"{name} {c} {'cold' if k == 0 else 'warm' if k == 1 else ''}", v, [("raw fast mean", raw_v)])
    b = {(c, k): two("base", c, k) for c, k in keys}

    def vsb(arm, c, k):
        return bn.pct(mean[(arm, c, k)], b[(c, k)])
    for arm, claims_ in (("plus-all", (("short", 0, "+13"), ("short", 1, "+10"), ("edit", 0, "+117"), ("edit", 1, "+33"), ("longdec32k", None, "+18"), ("longdec64k", None, "-9"))),
                         ("plus-all-dual", (("short", 0, "+4"), ("short", 1, "+7"), ("edit", 0, "+113"), ("edit", 1, "+38"), ("longdec32k", None, "+20"), ("longdec64k", None, "-6"))),
                         ("plus-all-dual-route", (("longdec64k", None, "-24"),)),
                         ("plus-all-mtp-lookup12", (("longdec32k", None, "+25"), ("longdec64k", None, "+3")))):
        for c, k, v in claims_:
            chk(T, f"{arm} {c} {'cold' if k == 0 else 'warm' if k == 1 else ''} % against base", v, [("raw fast mean / base fast", vsb(arm, c, k))])
    chk(T, "MTP + lookup-12 longdec64k +13% above the DFlash2 stack", "+13", [("raw", bn.pct(mean[("plus-all-mtp-lookup12", "longdec64k", None)], mean[("plus-all", "longdec64k", None)]))])
    chk(T, "MTP + lookup-12 edit cold about 7% below the DFlash2 stack", "-7", [("raw", bn.pct(mean[("plus-all-mtp-lookup12", "edit", 0)], mean[("plus-all", "edit", 0)]))])
    chk(T, "MTP + lookup-12 edit warm about 10% below the DFlash2 stack", "-10", [("raw", bn.pct(mean[("plus-all-mtp-lookup12", "edit", 1)], mean[("plus-all", "edit", 1)]))])
    chk(T, "late runs foreign CPU 3-6% (min of plus-all-late, dual-late (fast and slow), base-late)",
        "3", [("raw", min(s.foreign for s in st2 if s.arm.endswith("late")))])
    chk(T, "late runs foreign CPU 3-6% (max)", "6", [("raw", max(s.foreign for s in st2 if s.arm.endswith("late")))])
    chk(L + "T-1967", "late tune2 runs 3-6% foreign CPU (max)", "6", [("raw", max(s.foreign for s in st2 if s.arm.endswith("late")))])
    chk(L + "T-1967", "tune2 early starts foreign CPU (doc: 11-16% with tune1d): min", "11", [("raw tune2 early starts", min(s.foreign for s in st2 if not s.arm.endswith("late")))],
        note="tune2 starts before the kill ran at 10-13%; 11-16% holds for tune1d + tune2 together only if 10 is read as 11")
    chk(T, "base-late repeat has NO fast start ('slow regime, unusable, rerun in progress'): fast base-late starts in the final log", "0",
        [("raw", float(sum(1 for x in st2 if x.arm == "base-late" and not x.slow)))], strict=True,
        note="the rerun finished: base-late fast row short 94.6 / 98.6, edit 73.6 / 126.1, longdec32k 47.6 (odd), longdec64k 76.0")
    # ---- ctests and builds
    ct = {}
    for s in ("devctest", "mrgtests", "mrgtests2", "pos2tests", "pos4tests", "postests"):
        t = (BOX / s / "ctest-dev.log").read_text(encoding="utf-8", errors="replace")
        m = re.search(r"(\d+)% tests passed, (\d+) tests failed out of (\d+)", t)
        ct[s] = (int(m.group(3)) - int(m.group(2)), int(m.group(3)), int(m.group(2)))
    chk([L + "T-1926", M + "results-table(devctest)"], "devctest pass count 414", "414", [("raw ctest-dev.log", ct["devctest"][0])])
    chk([L + "T-1926", M + "results-table(devctest)"], "devctest total 420", "420", [("raw ctest-dev.log", ct["devctest"][1])])
    chk(L + "T-1926", "devctest failure causes: 6 named tests", "6", [("raw failing.txt", ct["devctest"][2])])
    chk(L + "T-1958", "mrgtests total 513", "513", [("raw", ct["mrgtests"][1])])
    chk([L + "T-1958", M + "results-table(mrgtests)"], "mrgtests failed 11", "11", [("raw", ct["mrgtests"][2])])
    chk(L + "T-1960", "mrgtests2 8 of 8 pass", "8", [("raw", ct["mrgtests2"][0])])
    chk([L + "T-1945", M + "results-table(postests)"], "postests pass count 399", "399", [("raw", ct["postests"][0])])
    chk([L + "T-1945", M + "results-table(postests)"], "postests total 403", "403", [("raw", ct["postests"][1])])
    chk(L + "T-1945", "postests 4 failures", "4", [("raw", ct["postests"][2])])
    chk(L + "T-1969(new)", "pos2tests pass 402 of 404", "402", [("raw", ct["pos2tests"][0])])
    chk(L + "T-1973(new)", "pos4tests pass 402 of 404", "402", [("raw", ct["pos4tests"][0])])
    for s, names in (("devctest", {"ple_parity", "pool_tasks_test", "conversation_snapshot_test_ckpt_async", "native_grouped_parity", "conversation_copy_streams_test", "hip_prefill_fused_iq_q6k"}),
                     ("postests", {"native_grouped_parity", "ple_parity", "conversation_copy_streams_test", "hip_prefill_fused_iq_q6k"}),
                     ("mrgtests", {"native_grouped_parity", "ple_parity", "pool_tasks_test", "expert_cache_segmented_vmmrange_test", "conversation_snapshot_test",
                                   "conversation_snapshot_test_ckpt_async", "conversation_snapshot_test_ckpt_vram_slots", "conversation_snapshot_test_park_nofill",
                                   "conversation_snapshot_test_park_bounce", "qsa_merge_daily_parity_default", "qsa_merge_daily_parity_daily"})):
        got = set(re.findall(r"^(\S+) \.+", (BOX / s / "failing.txt").read_text(), re.M))
        chk(L + {"devctest": "T-1926", "postests": "T-1945", "mrgtests": "T-1958"}[s], f"{s} failing test names equal the ledger list ({len(names)})", str(len(names)),
            [("raw failing.txt", len(got & names) if got == names else -1)], note="" if got == names else f"raw has {sorted(got ^ names)} extra/missing")
    for s, rid, docs in (("posmake", "T-1944", [L + "T-1944"]), ("mrgmake", "T-1957", [L + "T-1957"]), ("mrgmake2", "T-1960", [L + "T-1960"])):
        t = (BOX / s / f"{s}.stdout").read_text(errors="replace")
        chk(docs, f"{s} rc=0", "0", [("raw BUILD_RC", int(re.search(r"BUILD_RC=(\d+)", t).group(1)))])
        chk(docs, f"{s} failed targets 0", "0", [("raw", int(re.search(r"failed targets: (\d+)", t).group(1)))])
    t = (BOX / "posmake/posmake.stdout").read_text(errors="replace")
    chk([L + "T-1944", M + "results-table(posmake)"], "posmake duration 169 s", "169", [("raw", int(re.search(r"duration (\d+) s", t).group(1)))])
    t = (BOX / "mrgmake/mrgmake.stdout").read_text(errors="replace")
    chk(L + "T-1957", "build-mrg/strata 47.4 MB, 4 s", "4", [("raw", int(re.search(r"duration (\d+) s", t).group(1)))])
    chk(L + "T-1957", "build-mrg/strata 47.4 MB", "47.4", [("raw bytes/1e6", int(re.search(r"dan dan (\d+)", t).group(1)) / 1e6)])
    # ---- x22, x16, s500proof
    chk(L + "T-1955", "x22 refused (stdout has the REFUSED line)", "1", [("raw", float("REFUSED" in (BOX / "x22/x22.stdout").read_text()))],
        note="the raw file shows ONE refusal; the other two are not in the pulled file")
    chk(L + "T-1956", "x16test RC=0", "0", [("raw", int(re.search(r"RC=(\d+)", (BOX / "x16test/x16-fixed-test.txt").read_text()).group(1)))])
    pr = (BOX / "s500proof/s500-proof.txt").read_text()
    chk(L + "T-1953", "X23 switch acted (doc: MUDDY, 'proof stage only, no stdout'): proof lines with a count above 0", "1",
        [("raw s500-proof.txt: 0 of 2 proof lines (INERT)", float(len(re.findall(r"^\s+[1-9]\d* line", pr, re.M))))], strict=True,
        note="MATERIAL: s500-proof.txt prints 0 lines for STRATA_Q36_REQUANT_DOWN=1 and for the route census = INERT; the s500 numbers measure noise")


def git(*a):
    import subprocess
    r = subprocess.run(["git", *a], cwd=BOX.parents[2], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def chkeq(docs, claim, claimed, actual, ref="git", note=""):
    if isinstance(docs, str):
        docs = [docs]
    ok = "yes" if str(claimed) == str(actual) else "no"
    for doc in docs:
        dname, _, rid = doc.partition(" ")
        ROWS.append((dname, rid, claim, str(claimed), str(actual), ref, ok, note))


def git_claims():
    anc = lambda c: "1" if git("rev-parse", "--verify", "-q", c + "^{commit}") and __import__("subprocess").run(
        ["git", "merge-base", "--is-ancestor", c, "origin/dev"], cwd=BOX.parents[2]).returncode == 0 else "0"
    tree = lambda c: git("rev-parse", c + "^{tree}")[:9]
    short = lambda r: git("rev-parse", "--short=9", r)
    chkeq(L + "T-1946", "main merge commit 8f56d6496 tree == positives tree 30d3de431", tree("30d3de431"), tree("8f56d6496"))
    chkeq(L + "T-1946", "8f56d6496 parents = cb1f6b72b + 30d3de431", "cb1f6b72b 30d3de431", " ".join(x[:9] for x in git("log", "-1", "--format=%P", "8f56d6496").split()))
    tag = git("ls-remote", "origin", "refs/tags/archive/main-backup-2026-12-02^{}").split()
    chkeq(L + "T-1946", "tag archive/main-backup-2026-12-02 -> cb1f6b72b", "cb1f6b72b", tag[0][:9] if tag else "")
    heads = {l.split()[1]: l.split()[0][:9] for l in git("ls-remote", "--heads", "origin").splitlines()}
    chkeq([M + "top-block (WHERE IS WHAT main row)", M + "owner-decision 1", L + "T-1946"], "origin/main head is 8f56d6496 (as the docs say today)", "8f56d6496", heads.get("refs/heads/main", ""),
          note="STALE: main was pushed again (2485f6ad2, k-miss + ctest fixes); 8f56d6496 is the first push, backed up by tag archive/main-backup-2026-12-02b")
    chkeq([M + "top-block (WHERE IS WHAT positives row)"], "origin/positives head is 30d3de431 (as the docs say today)", "30d3de431", heads.get("refs/heads/positives", ""),
          note="STALE: positives advanced to b22caf3a4 (k-miss, ctest fixes)")
    tag2 = git("ls-remote", "origin", "refs/tags/archive/main-backup-2026-12-02b^{}").split()
    chkeq(L + "T-1974(new)", "tag archive/main-backup-2026-12-02b -> 8f56d6496", "8f56d6496", tag2[0][:9] if tag2 else "")
    chkeq(L + "T-1974(new)", "main 2485f6ad2 first parent is 8f56d6496, second b22caf3a4", "8f56d6496 b22caf3a4", " ".join(x[:9] for x in git("log", "-1", "--format=%P", "origin/main").split()))
    chkeq(L + "T-1974(new)", "tree(main) == tree(positives)", tree("origin/positives"), tree("origin/main"))
    for row, c in (("T-1959", "847ff9efb"), ("T-1965", "100966a39"), ("T-1965", "eddedbe6d"), ("T-1942", "b0c8dc731"), ("T-1958", "d5d28469e"), ("T-1926", "635613163"), ("T-1925", "c82218c9d")):
        chkeq(L + row, f"commit {c} is in origin/dev", "1", anc(c))
    chkeq(L + "T-1925", "box-side commit 92a238419 is not in the PC repository", "0", "1" if git("cat-file", "-t", "92a238419") else "0")
    n = len([l for l in git("ls-remote", "--tags", "origin").splitlines() if "refs/tags/archive/" in l and not l.endswith("^{}")])
    chkeq(M + "top-block (deleted from origin row)", "157 archive/* tags on origin", "157", str(n), note="STALE count: 121 unique archive tags on origin now")


def _replay(st, arm, ref="base"):
    t = stage(st)["text"]
    m = re.search(r"^  " + re.escape(arm) + r"\s+[+-][\d.]+ s \(\s*([+-][\d.]+)%\) prompt time", t, re.M)
    return float(m.group(1)) if m else None


LEADS_MAP = {"T-1927": [2510], "T-1932": [19, 2513], "T-1935": [20], "T-1936": [20, 2513], "T-1937": [20, 2513], "T-1938": [21, 2513], "T-1933": [23, 2514],
             "T-1934": [23, 2514], "T-1939": [24, 2515], "T-1940": [2515], "T-1961": [2475], "T-1963": [2476], "T-1950": [2479], "T-1951": [2479], "T-1928": [2512],
             "T-1931": [2512]}


def leads_rows():
    leads = Path(__file__).resolve().parents[2] / "LEADS.md"
    if not leads.exists():
        return []
    lines = leads.read_text(encoding="utf-8").splitlines()
    out = []
    for r in list(ROWS):
        if r[0] == "ledger" and r[1] in LEADS_MAP:
            tok = r[3].lstrip("+")
            for n in LEADS_MAP[r[1]]:
                txt = lines[n - 1] if n <= len(lines) else ""
                if re.search(r"(?<![\d.])" + re.escape(tok) + r"(?![\d])", txt):
                    out.append(("LEADS", f"line {n} (via {r[1]})") + r[2:])
    return out


def main() -> int:
    claims()
    git_claims()
    ROWS.extend(leads_rows())
    out = BOX / "verification.tsv"
    lines = ["doc\trow\tclaim\tclaimed\traw\tref\tmatch\tnote"] + ["\t".join(r) for r in ROWS]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    from collections import Counter
    c = Counter(r[6] for r in ROWS)
    print(f"{len(ROWS)} claims: yes {c['yes']} approx {c['approx']} no {c['no']} -> {out}")
    for r in ROWS:
        if r[6] != "yes":
            print("\t".join(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
