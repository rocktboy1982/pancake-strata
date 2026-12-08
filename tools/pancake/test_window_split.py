"""Tests for window_split.py on a synthetic engine log (the line formats are the engine's: window_split.hpp and generate.cpp's decode timing line)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import window_split as ws  # noqa: E402


def split_line(i, T, tok, pw, head, presync, adapt, pre, wait, pool, stage, rest, plan, actq, jobs, cpu, commit, draft, join, tail):
    run = wait + pool + stage + rest
    period = head + presync + adapt + pre + run + commit + draft + join + tail
    return ("strata window split: w=%d T=%d tok=%d pw=%d period=%.3f head=%.3f presync=%.3f adapt=%.3f pre=%.3f run=%.3f wait=%.3f pool=%.3f "
            "stage=%.3f rest=%.3f plan=%.3f actq=%.3f jobs=%.3f cpu=%.3f commit=%.3f draft=%.3f join=%.3f tail=%.3f"
            % (i, T, tok, pw, period, head, presync, adapt, pre, run, wait, pool, stage, rest, plan, actq, jobs, cpu, commit, draft, join, tail))


def synthetic():
    lines = ["strata serve: something else", "strata window split: 6 windows kept (0 dropped past the cap of 8192)"]
    # a prompt window (pw=1) that must be left out, then five decode rounds with known parts
    lines.append(split_line(0, 9, 1, 1, 0.5, 0.2, 0.1, 0.1, 40.0, 20.0, 1.0, 5.0, 0.1, 0.1, 0.1, 19.7, 0.5, 2.0, 0.0, 0.1))
    for i, (wait, cpu, draft) in enumerate([(10, 6, 2.0), (11, 7, 2.1), (12, 8, 2.2), (13, 9, 2.3), (30, 10, 2.4)], start=1):
        lines.append(split_line(i, 5, 3, 0, 0.05, 0.10, 0.20, 0.05, wait, cpu + 0.5, 0.5, 1.0, 0.2, 0.1, 0.2, cpu, 0.4, draft, 0.1, 0.05))
    lines.append("strata decode timing: 5 windows, avg T 5.00, 3.00 tokens/window, 30.00 ms/window = adapt wait 0.20 + verify 20.00 "
                 "(GPU-reach wait 12.00 + per-layer host 7.00 [plan 0.20 actq 0.10 jobs 0.20 CPU 6.50] + stage 0.50) + commit/emit 0.40 + "
                 "draft 2.20 + adapt join 0.10 + other 0.10; per layer-window: CPU experts 1.00 (2.00 entries), VRAM hits 3.00, PCIe 0.00; 4.0 swaps/window")
    return lines


def test_parse_split_and_summary():
    rounds = ws.parse_split(synthetic())
    assert len(rounds) == 6
    res = ws.summarize(rounds)
    assert res["rounds"] == 5                       # the pw=1 window is dropped
    assert abs(res["wait"]["median"] - 12.0) < 1e-9
    assert abs(res["wait"]["mean"] - 15.2) < 1e-9
    assert abs(res["wait"]["p90"] - 23.2) < 1e-9    # linear interpolation between 13 and 30 at rank 3.6
    assert abs(res["cpu"]["median"] - 8.0) < 1e-9
    assert res["sum_check_max_abs_ms"] < 0.01       # the parts add up to the period
    run_med = res["run"]["median"]
    assert abs(res["between"]["median"] - (res["period"]["median"] - run_med)) < 0.2
    assert abs(res["rest"]["median"] - 1.0) < 1e-9
    assert abs(ws.summarize(rounds, include_prompt=True)["rounds"] - 6) == 0
    assert ws.summarize(rounds, min_t=6) is None


def test_percentile():
    assert ws.percentile([1.0], 90) == 1.0
    assert abs(ws.percentile([1, 2, 3, 4, 5], 50) - 3.0) < 1e-12
    assert abs(ws.percentile([0, 10], 90) - 9.0) < 1e-12


def test_timing_fallback_and_render(tmp_path, capsys):
    t = ws.parse_timing(synthetic())
    assert len(t) == 1 and abs(t[0]["wait"] - 12.0) < 1e-9 and abs(t[0]["rest"] - 0.5) < 1e-9
    log = tmp_path / "engine.log"
    log.write_text("\n".join(l for l in synthetic() if "window split" not in l) + "\n")
    assert ws.main([str(log)]) == 0
    assert "AVERAGES per request" in capsys.readouterr().out
    log.write_text("\n".join(synthetic()) + "\n")
    assert ws.main([str(log)]) == 0
    out = capsys.readouterr().out
    assert "5 decode rounds" in out and "between(=period-run)" in out and "wait" in out
    log.write_text("nothing here\n")
    assert ws.main([str(log)]) == 2


def test_by_request(tmp_path, capsys):
    lines = synthetic()
    # a second request: header + two rounds, one with a long idle between windows
    lines.append("strata window split: 2 windows kept (0 dropped past the cap of 8192)")
    lines.append(split_line(0, 4, 2, 0, 1.0, 0.1, 0.2, 0.05, 8, 4, 0.5, 1.0, 0.2, 0.1, 0.2, 3.5, 0.4, 2.0, 0.1, 0.05))
    lines.append(split_line(1, 4, 2, 0, 3.0, 0.1, 0.2, 0.05, 8, 4, 0.5, 1.0, 0.2, 0.1, 0.2, 3.5, 0.4, 2.0, 0.1, 0.05))
    reqs = ws.parse_split_requests(lines)
    assert [len(r) for r in reqs] == [6, 2]
    table = ws.by_request_table(reqs)
    assert len(table.splitlines()) == 3
    log = tmp_path / "e.log"
    log.write_text(chr(10).join(lines) + chr(10))
    assert ws.main([str(log), "--by-request"]) == 0
    assert "between%" in capsys.readouterr().out
