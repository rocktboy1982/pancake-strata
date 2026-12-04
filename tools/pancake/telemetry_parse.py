#!/usr/bin/env python3
"""telemetry_parse.py - the ONE regex set for the engine's per-request telemetry (MOD_PLAN B4, STRATA_TELEMETRY=1).

The engine prints at the end of every request (engine/include/strata/core/telemetry.hpp, generate.cpp):

    strata telemetry: req=3 tokens=212 windows=70 hit=91.0% pcie=8.3% cpu=3.1% skip=0.0% entries[vram/pcie/peer/cpu/skip]=a/b/c/d/e
        union[M=1..12]=u1/u2/.../u12 rows[M=1..12+]=n1/.../n12 union_mean=8.40 cpu_critical_windows=12.0% cpu_exposed=11.5%
        wait_ms=15.30 pool_ms=2.75 bytes_mb[vram/pcie/peer/cpu/skip]=a/b/c/d/e ecap=0 tail=0 wskip=0

(one line; wrapped here).  `na` = no data, `-` in a list = no window of that row count.  Fields that are absent (cpu_critical_windows ... when
the request had no timed window, bytes_mb when the slot size is not uniform, windows_all when it equals windows) are absent from the result.

    parse_line(text)            -> dict | None
    parse_lines(lines)          -> [dict, ...] in order
    parse_hit_line(text)        -> {"hit_pct", "hits", "lookups", "offload", "pcie_pct", "routed"} | None  (the existing "decode expert cache hit rate" line)
    crosscheck(tel, hit, timing) -> list of findings (the acceptance checks: hit / pcie within rounding of the existing line; the union histogram
                                    sums to the window count; cpu_exposed within 3 points of STRATA_DECODE_TIMING's per-layer host / ms-per-window)
    attach(rows, lines)         -> rows with a "telemetry" key set (abtest: one engine start's rows, in request order)

    python tools/pancake/telemetry_parse.py ENGINE_LOG [...]      one JSON object per request
Tests: python -m pytest -q tools/pancake/test_telemetry_parse.py
"""
from __future__ import annotations

import json
import re
import sys

TELEMETRY_RE = re.compile(r"strata telemetry: (?P<body>req=.*)$")
KV_RE = re.compile(r"(?P<key>\w+(?:\[[^\]\s]*\])?)=(?P<val>\S+)")
HIT_RE = re.compile(
    r"strata serve: decode expert cache hit rate: (?P<hit>[\d.]+)% \((?P<hits>\d+) hits / (?P<lookups>\d+) lookups\)"
    r"(?:; (?P<off>\d+) more read by the GPU over PCIe or from another GPU \((?P<pc>[\d.]+)% of all (?P<routed>\d+) routed\))?")
TIMING_RE = re.compile(
    r"strata decode timing: (?P<windows>\d+) windows, avg T [\d.]+, [\d.]+ tokens/window, (?P<period>[\d.]+) ms/window = .*?"
    r"per-layer host (?P<pool>[\d.]+) \[")
TIERS = ("vram", "pcie", "peer", "cpu", "skip")
LIST_KEYS = {"union": "union_by_m", "rows": "rows_by_m"}
TIER_KEYS = {"entries": "entries", "bytes_mb": "bytes_mb"}


def _num(tok: str):
    if tok in ("na", "-"):
        return None
    if tok.endswith("%"):
        tok = tok[:-1]
    try:
        return float(tok) if ("." in tok) else int(tok)
    except ValueError:
        return None


def _base(key: str) -> str:
    return key.split("[", 1)[0]


def parse_line(text: str):
    """One `strata telemetry:` line -> a dict (numbers; percents as numbers named *_pct), or None when the text has no such line."""
    m = TELEMETRY_RE.search(text)
    if not m:
        return None
    out: dict = {}
    for kv in KV_RE.finditer(m["body"]):
        key, val = kv["key"], kv["val"]
        base = _base(key)
        if base in LIST_KEYS:
            out[LIST_KEYS[base]] = [_num(x) for x in val.split("/")]
        elif base in TIER_KEYS:
            out[TIER_KEYS[base]] = {t: _num(x) for t, x in zip(TIERS, val.split("/"))}
        elif base in ("hit", "pcie", "cpu", "skip", "cpu_critical_windows", "cpu_exposed"):
            out[base + "_pct"] = _num(val)
        else:
            out[base] = _num(val)
    return out


def parse_lines(lines) -> list:
    got = []
    for ln in lines:
        r = parse_line(ln)
        if r is not None:
            got.append(r)
    return got


def parse_hit_line(text: str):
    m = HIT_RE.search(text)
    if not m:
        return None
    off = int(m["off"]) if m["off"] else 0
    return {"hit_pct": float(m["hit"]), "hits": int(m["hits"]), "lookups": int(m["lookups"]), "offload": off,
            "pcie_pct": float(m["pc"]) if m["pc"] else 0.0, "routed": int(m["routed"]) if m["routed"] else int(m["lookups"])}


def parse_timing_line(text: str):
    m = TIMING_RE.search(text)
    if not m:
        return None
    return {"windows": int(m["windows"]), "period_ms": float(m["period"]), "pool_ms": float(m["pool"])}


def crosscheck(tel: dict, hit: dict | None = None, timing: dict | None = None, exposed_points: float = 3.0, rounding: float = 0.06) -> list:
    """Findings (strings) where the telemetry line disagrees with the engine's other lines; [] = every check passed or had no counterpart.
    `hit`: parse_hit_line of the same request; `timing`: parse_timing_line of the same request's DECODE_TIMING line."""
    bad = []
    rows = tel.get("rows_by_m")
    if rows is not None and tel.get("windows") is not None and sum(x or 0 for x in rows) != tel["windows"]:
        bad.append(f"rows histogram sums to {sum(x or 0 for x in rows)} but windows={tel['windows']} (rows[M=..] holds the last bin 12+)")
    if hit is not None:
        if tel.get("hit_pct") is not None and abs(tel["hit_pct"] - hit["hit_pct"]) > rounding:
            bad.append(f"hit {tel['hit_pct']}% vs the hit-rate line {hit['hit_pct']}%")
        if tel.get("pcie_pct") is not None and abs(tel["pcie_pct"] - hit["pcie_pct"]) > rounding:
            bad.append(f"pcie {tel['pcie_pct']}% vs the hit-rate line {hit['pcie_pct']}%")
    if timing is not None and tel.get("cpu_exposed_pct") is not None and timing["period_ms"] > 0:
        want = 100.0 * timing["pool_ms"] / timing["period_ms"]
        if abs(tel["cpu_exposed_pct"] - want) > exposed_points:
            bad.append(f"cpu_exposed {tel['cpu_exposed_pct']}% vs DECODE_TIMING per-layer host / ms-per-window {want:.1f}%")
    return bad


def attach(rows: list, lines) -> list:
    """Sets rows[i]["telemetry"] for each request row, in order.  `lines` are the engine log lines of the same engine start: a telemetry line
    belongs to the request whose `strata serve: prompt ...` line (or q36's `session ...: prompt ...`) came before it.  A request without a
    telemetry line gets no key (the switch was off, or the path records none).  Returns the rows."""
    cur = -1
    for ln in lines:
        if "strata serve: prompt" in ln or "strata serve: session" in ln:
            cur += 1
            continue
        t = parse_line(ln)
        if t is not None and 0 <= cur < len(rows):
            rows[cur]["telemetry"] = t
    return rows


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__.strip().split("\n")[0] + "\nusage: telemetry_parse.py ENGINE_LOG [...]", file=sys.stderr)
        return 2
    for path in argv:
        with open(path, errors="replace") as fh:
            for r in parse_lines(fh):
                print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
