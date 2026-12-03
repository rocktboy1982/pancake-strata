"""Tests for the B4 telemetry readers on synthetic engine logs and a synthetic window trace (no engine, no GPU): the line parser (the fixture is the
line engine/src/core/telemetry_test.cpp prints with TELEMETRY_TEST_PRINT=1), the cross-checks against the existing lines, abtest's per-row
attachment and jsonl schema, switch_report's arm summary, wtrace.py's --union-hist / --cpu-critical on a trace with and without timing records,
and that an old trace file (window flags 0) still reads.

    python -m pytest -q tools/pancake/test_telemetry_parse.py
"""
import json
import struct
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "trace"))
import numpy as np  # noqa: E402
import switch_report  # noqa: E402
import telemetry_parse as tp  # noqa: E402
import wtrace  # noqa: E402

# printed by telemetry_test.cpp (RequestTelemetry::format_line), verbatim
LINE = ("strata telemetry: req=1 tokens=42 windows=1 hit=91.0% pcie=8.3% cpu=25.0% skip=0.0% entries[vram/pcie/peer/cpu/skip]=2/1/0/1/0 "
        "union[M=1..12]=-/3.00/-/-/-/-/-/-/-/-/-/- rows[M=1..12+]=0/1/0/0/0/0/0/0/0/0/0/0 union_mean=3.00 cpu_critical_windows=0.0% "
        "cpu_exposed=4.0% wait_ms=10.00 pool_ms=2.00 bytes_mb[vram/pcie/peer/cpu/skip]=2/1/0/0/0 ecap=0 tail=0 wskip=0")
HIT = ("strata serve: decode expert cache hit rate: 91.0% (91 hits / 100 lookups); 9 more read by the GPU over PCIe or from another GPU "
       "(8.3% of all 109 routed)")
TIMING = ("strata decode timing: 1 windows, avg T 2.00, 1.00 tokens/window, 50.00 ms/window = adapt wait 0.00 + verify 14.00 (GPU-reach wait 10.00 + "
          "per-layer host 2.00 [plan 0.20 actq 0.10 jobs 0.20 CPU 1.50] + stage 0.50) + commit/emit 0.40 + draft 2.20 + adapt join 0.10 + other 0.10; "
          "per layer-window: CPU experts 1.00 (2.00 entries), VRAM hits 3.00, PCIe 0.00; 4.0 swaps/window")
PROMPT = ("strata serve: prompt 120 tokens = 0 reused + 120 read in 90 ms (1333.3 tok/s), 42 generated in 400 ms (105.0 tok/s), "
          "drafts accepted 20 of 40, 3 checkpoints")


def test_parse_line_fields():
    t = tp.parse_line("2026-12-04 " + LINE)
    assert t["req"] == 1 and t["tokens"] == 42 and t["windows"] == 1
    assert t["hit_pct"] == 91.0 and t["pcie_pct"] == 8.3 and t["cpu_pct"] == 25.0 and t["skip_pct"] == 0.0
    assert t["entries"] == {"vram": 2, "pcie": 1, "peer": 0, "cpu": 1, "skip": 0}
    assert t["union_by_m"][:3] == [None, 3.0, None] and len(t["union_by_m"]) == 12
    assert t["rows_by_m"] == [0, 1] + [0] * 10
    assert t["union_mean"] == 3.0 and t["cpu_critical_windows_pct"] == 0.0 and t["cpu_exposed_pct"] == 4.0
    assert t["wait_ms"] == 10.0 and t["pool_ms"] == 2.0
    assert t["bytes_mb"]["vram"] == 2 and t["bytes_mb"]["pcie"] == 1
    assert (t["ecap"], t["tail"], t["wskip"]) == (0, 0, 0)


def test_na_and_missing_fields():
    t = tp.parse_line("strata telemetry: req=2 tokens=0 windows=0 hit=na pcie=na cpu=na skip=na entries[vram/pcie/peer/cpu/skip]=0/0/0/0/0 "
                      "union[M=1..12]=-/-/-/-/-/-/-/-/-/-/-/- rows[M=1..12+]=0/0/0/0/0/0/0/0/0/0/0/0 ecap=3 tail=0 wskip=0")
    assert t["hit_pct"] is None and t["cpu_pct"] is None
    assert "union_mean" not in t and "cpu_critical_windows_pct" not in t and "bytes_mb" not in t
    assert t["ecap"] == 3
    t2 = tp.parse_line("strata telemetry: req=3 tokens=9 windows=4 windows_all=5 hit=50.0% pcie=0.0% cpu=0.0% skip=0.0% ecap=0 tail=0 wskip=0")
    assert t2["windows_all"] == 5
    assert tp.parse_line("strata serve: something else") is None
    assert tp.parse_line("strata telemetry: no verify-window routing was recorded for this request (pipelined rounds are not counted)") is None


def test_crosschecks():
    t = tp.parse_line(LINE)
    hit = tp.parse_hit_line(HIT)
    assert hit == {"hit_pct": 91.0, "hits": 91, "lookups": 100, "offload": 9, "pcie_pct": 8.3, "routed": 109}
    assert tp.parse_hit_line("strata serve: decode expert cache hit rate: 50.0% (5 hits / 10 lookups)")["pcie_pct"] == 0.0
    timing = tp.parse_timing_line(TIMING)
    assert timing == {"windows": 1, "period_ms": 50.0, "pool_ms": 2.0}
    assert tp.crosscheck(t, hit, timing) == []                      # hit / pcie within rounding, histogram sums, cpu_exposed 4.0 vs 2/50 = 4.0
    bad = dict(t, hit_pct=80.0, rows_by_m=[1, 1] + [0] * 10, cpu_exposed_pct=20.0)
    msgs = tp.crosscheck(bad, hit, timing)
    assert len(msgs) == 3 and any("hit" in m for m in msgs) and any("rows histogram" in m for m in msgs) and any("cpu_exposed" in m for m in msgs)
    # within 3 points passes, beyond fails
    assert tp.crosscheck(dict(t, cpu_exposed_pct=6.9), hit, timing) == []
    assert tp.crosscheck(dict(t, cpu_exposed_pct=7.1), hit, timing) != []


def test_attach_to_rows_in_request_order():
    import re
    rows = [{"prompt": 120}, {"prompt": 130}, {"prompt": 140}]
    lines = [PROMPT, HIT, LINE,                                       # request 0 has a telemetry line
             PROMPT, "strata serve: decode expert cache hit rate: 90.0% (9 hits / 10 lookups)",   # request 1: none (a path that records none)
             PROMPT, LINE.replace("req=1", "req=3")]
    tp.attach(rows, lines)
    assert rows[0]["telemetry"]["req"] == 1 and "telemetry" not in rows[1] and rows[2]["telemetry"]["req"] == 3
    assert json.loads(json.dumps(rows))[0]["telemetry"]["entries"]["vram"] == 2      # the jsonl schema round-trips
    assert re.search(r"strata serve: prompt", PROMPT)
    # a q36 line and a telemetry line before any request line are ignored
    rows2 = [{"prompt": 1}]
    tp.attach(rows2, [LINE, "strata serve: session 2: prompt 5 tokens = 0 reused", LINE])
    assert rows2[0]["telemetry"]["req"] == 1


def test_abtest_line_regex_still_matches_the_row_line():
    import abtest
    m = abtest.LINE.search(PROMPT)
    assert m and int(m[1]) == 120 and abtest.telemetry_parse is tp


def test_switch_report_arm_summary():
    logs = [PROMPT + "\n" + LINE, None, PROMPT + "\n" + LINE.replace("hit=91.0%", "hit=89.0%").replace("union_mean=3.00", "union_mean=5.00")]
    t = switch_report.arm_telemetry(logs)
    assert t["requests"] == 2 and t["windows"] == 2 and t["hit_pct"] == 90.0 and t["union_mean"] == 4.0
    assert "hit % 90.0" in switch_report.telemetry_text(t)
    assert switch_report.arm_telemetry([PROMPT, None]) is None


def write_trace(path, with_timing, n_layers=2, k=2):
    """Two decode windows (rows 2 and 3) of two layers, one merged prompt window; timing records only when asked."""
    with open(path, "wb") as f:
        f.write(b"STWT" + struct.pack("<4I", 1, n_layers, 512, k))

        def window(rows, acc, flags, tm):
            f.write(struct.pack("<BBBBqf", 2, rows, acc, flags, 5, 21.0))
            if flags & 1:
                f.write(struct.pack("<3f", *tm))

        def layer(l, ids, kinds, nt):
            f.write(struct.pack("<BBBB", 1, l, nt, 0))
            for i, kd in zip(ids, kinds):
                f.write(struct.pack("<hb", i, kd))
        fl = 1 if with_timing else 0
        window(2, 1, fl, (4.0, 6.0, 12.0))       # pool >= wait: critical
        layer(0, [1, 2, 2, 3], [0, 0, -1, 0], 2)       # union 3
        layer(1, [5, 5, 6, 6], [0, 0, 0, 0], 2)        # union 2
        window(3, 0, fl, (9.0, 1.0, 12.0))       # not critical
        layer(0, [1, 2, 3, 4, 5, 6], [0] * 6, 3)       # union 6
        layer(1, [7, 7, 7, 7, 7, 7], [0] * 6, 3)       # union 1
        window(1, 255, fl, (1.0, 1.0, 1.0))      # merged prompt window: left out of both reports
        layer(0, [9, 9], [-1, -1], 1)
        layer(1, [9, 9], [-1, -1], 1)


def test_wtrace_union_hist_and_cpu_critical_with_timing():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.stwt"
        write_trace(p, True)
        tr = wtrace.read(str(p))
    assert [w.rows for w in tr.windows] == [2, 3, 1]
    assert tr.windows[0].wait_ms == 4.0 and tr.windows[0].pool_ms == 6.0 and tr.windows[0].run_ms == 12.0
    uh = wtrace.union_hist(tr)
    assert uh["windows"] == 2 and uh["layer_windows"] == 4
    assert uh["by_rows"][2] == {"windows": 1, "mean_per_layer": 2.5, "mean_per_window": 5.0}
    assert uh["by_rows"][3]["mean_per_layer"] == 3.5
    assert abs(uh["mean_per_layer"] - 3.0) < 1e-9 and sum(uh["hist"].values()) == 4
    cc = wtrace.cpu_critical(tr)
    assert cc["basis"] == "timing" and cc["windows"] == 2 and cc["critical"] == 1 and cc["critical_pct"] == 50.0
    assert cc["by_rows"][2]["critical_pct"] == 100.0 and cc["by_rows"][3]["critical_pct"] == 0.0
    assert abs(cc["pool_share_pct"] - 100.0 * 7.0 / 42.0) < 1e-6          # pool 6 + 1 over the two windows' wall ms (21 + 21)


def test_old_trace_without_timing_still_reads_and_falls_back_to_the_proxy():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "old.stwt"
        write_trace(p, False)
        tr = wtrace.read(str(p))
    assert len(tr.windows) == 3 and tr.windows[0].wait_ms is None and tr.windows[0].layers[0].ids.shape == (2, 2)
    cc = wtrace.cpu_critical(tr)
    assert cc["basis"] == "cpu-placement proxy" and cc["windows"] == 2 and cc["critical"] == 1      # window 1 has a CPU-placed entry
    assert cc["pool_share_pct"] is None
    assert wtrace.union_hist(tr)["windows"] == 2


def test_wtrace_cli_reports(capsys):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.stwt"
        write_trace(p, True)
        argv = sys.argv
        try:
            sys.argv = ["wtrace.py", str(p), "--union-hist", "--cpu-critical"]
            exec(compile(open(HERE / "trace" / "wtrace.py").read().replace('if __name__ == "__main__":', "if True:"), "wtrace_main", "exec"),
                 {"__name__": "__main__", "__file__": str(HERE / "trace" / "wtrace.py")})
        finally:
            sys.argv = argv
    out = capsys.readouterr().out
    assert "2 decode windows, 4 layer-windows" in out and "[timing] 1 of 2 windows CPU-critical = 50.0%" in out and "M= 2:" in out


def test_wtrace_selftest():
    wtrace._selftest()
