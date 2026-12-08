"""Tests of tools/pancake/verify_run.py (B7).  Every guard has a fixture of REAL log text, copied from the committed box results (the sources are named in the
test); where no recorded log with the line exists the fixture is built from the engine's format string and the test says so (SYNTHETIC).  The verdict logic runs on
the recorded jsonl of real screens (tools/pancake/verify_fixtures/runs): s525, s525c, s537c, iq2flags, iq3flags, q20flags and, from the stage stdout, iq3async2.
Run: python -m pytest tools/pancake/test_verify_run.py"""
import json
import os
import re
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import abtest  # noqa: E402,F401  (conftest.py gives os.sysconf on Windows)
import spec_lint  # noqa: E402,F401
import switch_report  # noqa: E402
import verify_run as v  # noqa: E402

FX = HERE / "verify_fixtures"
LOGS, RUNS, STAGE, GATES = FX / "logs", FX / "runs", FX / "stage", FX / "gates"


def text(p):
    return Path(p).read_text(encoding="utf-8")


def recs(name):
    return v.load_jsonl(RUNS / f"{name}.jsonl")


def codes(findings):
    return {f["code"] for f in findings}


# ------------------------------------------------------------------------------------------------ constants stay equal to abtest.py
def test_constants_equal_abtest():
    assert (v.WARM_ARM, v.DRIFT_ARM, v.DRIFT_WARN) == (abtest.WARM_ARM, abtest.DRIFT_ARM, abtest.DRIFT_WARN)
    assert v.LONG_DEC == abtest.LONG_DEC
    assert v.BUSY == abtest.BUSY and v.SERVER == abtest.SERVER
    for c in ("short", "edit", "long64k", "longdec32k", "long100k", "longdec64k"):
        assert v.metric(c) == abtest.metric(c) and v.is_long(c) == abtest.is_long(c)


def test_tier_of_log_agrees_with_abtest():
    for name in ("mmap-resident-lines.log", "arena-lines.log", "s524b-base-late-a1.slow-start.out"):
        t = text(LOGS / name)
        want = abtest.tier_of(t)[0]
        got = v.tier_of_log(t)
        if want in ("mmap", "arena"):
            assert got == want, name
    assert v.tier_of_log("strata generate: resident RAM mode: 12.00 GiB of experts in RAM (locked), 100 in the GPU cache") == "resident"


# ------------------------------------------------------------------------------------------------ guard: version mismatch (void)
def test_guard_version_mismatch_hlreport_10_2_arm_on_10_0_libs():
    """hlreport (bench/results/2026-12-03-hipblaslt/stdout/hlreport.txt): the a102-* arms of hlscreen ran on the 10.0 libraries."""
    f = v.guard_version_mismatch(text(LOGS / "hlreport-void-lines.txt"))
    assert codes(f) == {"version_mismatch"} and f[0]["state"] == v.VOID
    assert "file=100500" in f[0]["detail"] and "100401" in f[0]["detail"] and f[0]["count"] >= 1


def test_guard_version_mismatch_hlhealth3_reverse_direction():
    """hlhealth3 (health/hlhealth.txt): a 100401 table on a 100500 runtime."""
    f = v.guard_version_mismatch(text(LOGS / "hlhealth3-wrongver.txt"))
    assert f and f[0]["state"] == v.VOID and "file=100401" in f[0]["detail"]


def test_guard_version_mismatch_clean_log_is_silent():
    assert v.guard_version_mismatch(text(LOGS / "s524b-base-late-a1.slow-start.out")) == []
    assert v.guard_version_mismatch("prefill gemm: hipBLASLt tuning enabled (73 rows, gfx1100, version 100500)") == []


# ------------------------------------------------------------------------------------------------ guard: no tuning table / cannot open tuning file
def test_guard_no_tuning_table_real_lines_void():
    f = v.guard_no_tuning_table(text(LOGS / "hlreport-void-lines.txt"), {"env": {}})
    assert codes(f) == {"no_tuning_table"} and f[0]["state"] == v.VOID
    assert "no hipBLASLt tuning table for key" in f[0]["line"] or "no tuning table" in f[0]["line"]


def test_guard_no_tuning_table_heuristic_arm_is_a_note():
    t = "prefill gemm: STRATA_HIPBLASLT_HEURISTIC: no tuning table (cannot open tuning file): every prompt GEMM asks the hipBLASLt heuristic"
    f = v.guard_no_tuning_table(t, {"env": {"STRATA_HIPBLASLT_HEURISTIC": "1"}})
    assert f and f[0]["state"] == "NOTE"
    assert v.guard_no_tuning_table(t, {"env": {}})[0]["state"] == v.VOID


def test_guard_cannot_open_tuning_file_real_line():
    f = v.guard_cannot_open_tuning(text(LOGS / "hlreport-void-lines.txt"), {"env": {}})
    assert codes(f) == {"cannot_open_tuning"} and f[0]["state"] == v.VOID
    assert "cannot open tuning file; using hipBLASEx" in text(LOGS / "hlreport-void-lines.txt")


def test_run_guards_allow_list_removes_a_code():
    t = text(LOGS / "hlreport-void-lines.txt")
    assert "version_mismatch" in codes(v.run_guards(t, {"env": {}}))
    assert "version_mismatch" not in codes(v.run_guards(t, {"env": {}, "allow": ["version_mismatch"]}))


# ------------------------------------------------------------------------------------------------ guard: memory tier (arena / mmap / resident RAM mode)
def test_guard_tier_expected_arena_got_mmap():
    """docs/bench-results/2026-10-09-community-gfx1151-ud-iq4xs-0.1.41/raw/default-long-engine.log lines 16 and 42 (mmap + resident RAM mode)."""
    t = text(LOGS / "mmap-resident-lines.log")
    f = v.guard_tier(t, {"tier": "arena"})
    assert codes(f) == {"tier_mismatch"} and f[0]["state"] == v.MUDDY and "shows mmap" in f[0]["detail"]
    assert v.guard_tier(t, {"tier": "mmap"}) == []
    assert codes(v.guard_tier(t, {"tier": "!mmap"})) == {"tier_mismatch"}     # the inverse form (a stop rule: anything but mmap)


def test_guard_tier_arena_real_slow_start_narration():
    """bench/results/2026-12-02-box/s524b/base-late-r0-a1.out: 'experts loaded: 33.02 GiB at 0.43 GiB/s' = an arena start (and a slow pack read)."""
    t = text(LOGS / "s524b-base-late-a1.slow-start.out")
    assert v.guard_tier(t, {"tier": "arena"}) == []
    assert codes(v.guard_tier(t, {"tier": "resident"})) == {"tier_mismatch"}
    t2 = text(LOGS / "arena-lines.log")                                       # docs/bench-results/2026-10-05-community-gfx1151/engine-A.log lines 15-16
    assert v.guard_tier(t2, {"tier": "arena"}) == []


def test_guard_tier_unknown_is_a_note_not_a_state():
    f = v.guard_tier("nothing about experts here", {"tier": "arena"})
    assert f and f[0]["state"] == "NOTE"
    assert v.guard_tier("whatever", {}) == []


# ------------------------------------------------------------------------------------------------ guard: proof count 0 = INERT
def test_guard_proof_zero_is_inert_and_present_is_not():
    t = text(LOGS / "hlreport-void-lines.txt")
    ok = v.guard_proof(t, {"proof": [r"hipBLASLt tuning enabled \(\d+ rows"]})
    assert ok == []
    bad = v.guard_proof(text(LOGS / "s524b-base-late-a1.slow-start.out"), {"proof": ["strata dflash2: STRATA_DF2_RING_F16=1"]})   # spec 525's proof regex
    assert codes(bad) == {"proof_zero"} and bad[0]["state"] == v.INERT


# ------------------------------------------------------------------------------------------------ guard: switch will not act
def test_guard_switch_will_not_act():
    """The line is the engine's format (include/strata/core/switch_report.hpp) with the reason of the repo's own test test_switch_report.py (STRATA_BFLA_DENSE);
    no recorded box log contains a 'will not act' line (SYNTHETIC from the format string)."""
    t = "strata switch: STRATA_BFLA_DENSE will not act: needs head dim 256, 4 / 8 / 16 query heads a KV head and a gfx11 GPU\n"
    f = v.guard_switch_will_not_act(t, {"env": {"STRATA_BFLA_DENSE": "1"}})
    assert codes(f) == {"switch_will_not_act"} and f[0]["state"] == v.INERT and "needs head dim 256" in f[0]["line"]
    assert v.guard_switch_will_not_act(t, {"env": {"STRATA_BFLA_DENSE": "0"}}) == []          # the switch was not set
    assert v.guard_switch_will_not_act("strata switch: BFLA_DENSE acted: x\n", {"env": {"STRATA_BFLA_DENSE": "1"}}) == []


# ------------------------------------------------------------------------------------------------ guard: q36 line / expected build line
def test_guard_no_q36_line():
    """SYNTHETIC: engine/src/qwen35/q36_engine.cu prints 'strata-q36: %s: %zu tensors (layout checked), %.2f GiB on the GPU in %.1f s ...' on a q36 start (values here are invented);
    a log of the wrong engine path has no such line."""
    ok = "strata-q36: model.gguf: 733 tensors (layout checked), 20.31 GiB on the GPU in 12.0 s (the routed experts stay on the host)\n"
    assert v.guard_expect_lines(ok, {"expect_log": [v.Q36_RX]}) == []
    bad = v.guard_expect_lines(text(LOGS / "s524b-base-late-a1.slow-start.out"), {"expect_log": [v.Q36_RX]})
    assert codes(bad) == {"no_q36_line"} and bad[0]["state"] == v.VOID


def test_guard_expected_build_line_missing():
    f = v.guard_expect_lines("engine started\n", {"expect_log": [r"build-p24"]})
    assert codes(f) == {"expected_line_missing"} and f[0]["state"] == v.VOID
    assert v.guard_expect_lines("exe /x/build-p24/strata\n", {"expect_log": [r"build-p24"]}) == []


def test_arm_ctx_adds_the_q36_line_only_when_the_spec_says_so():
    spec = {"arms": {"a": {"env": {"STRATA_X": "1"}}}, "verify": {"q36": True}}
    assert v.Q36_RX in v.arm_ctx(spec, "a")["expect_log"]
    assert v.Q36_RX not in v.arm_ctx({"arms": {"a": {}}}, "a")["expect_log"]


def test_build_problems_sha1_and_build_json(tmp_path):
    exe = tmp_path / "strata"
    exe.write_bytes(b"binary")
    import hashlib
    sha = hashlib.sha1(b"binary").hexdigest()
    assert v.build_problems(str(exe), {"sha1": sha[:12]}) == []
    assert "differs" in v.build_problems(str(exe), {"sha1": "deadbeefdead"})[0]
    assert "no BUILD.json" in v.build_problems(str(exe), {"build_json": {"version": "0.2.24"}})[0]
    (tmp_path / "BUILD.json").write_text(json.dumps({"version": "0.2.23"}))
    assert "expected '0.2.24'" in v.build_problems(str(exe), {"build_json": {"version": "0.2.24"}})[0]


# ------------------------------------------------------------------------------------------------ guard: model files on the HDD
def test_hdd_models_state_log_path():
    """The path is the one of the Q2_0 shard after the HDD move (state log 2026-12-03 13:20: replaced by a symlink to /mnt/hdd1/archive-pancake/models/Q2_0/...); the resolver is injected."""
    link = {"/home/dan/clone-of-d/models/Q2_0/shard-1.gguf": "/mnt/hdd1/archive-pancake/models/Q2_0/shard-1.gguf", "/home/dan/clone-of-d/models/x.gguf": "/home/dan/clone-of-d/models/x.gguf"}
    hit = v.hdd_models(list(link), resolver=lambda p: link[p])
    assert hit == [("/home/dan/clone-of-d/models/Q2_0/shard-1.gguf", "/mnt/hdd1/archive-pancake/models/Q2_0/shard-1.gguf")]


def test_hdd_models_real_symlink(tmp_path):
    real = tmp_path / "hdd" / "m.gguf"
    real.parent.mkdir()
    real.write_bytes(b"x")
    link = tmp_path / "m.gguf"
    try:
        link.symlink_to(real)
    except (OSError, NotImplementedError):
        pytest.skip("no symlink right on this machine")
    assert v.hdd_models([str(link)], hdd_roots=(str(real.parent).replace("\\", "/"),))[0][0] == str(link)


# ------------------------------------------------------------------------------------------------ guard: hardcoded library path (acceptance 2)
ARMS_102 = {"base": {}, "a102-table": {"STRATA_ROCM_ROOT": "/opt/rocm/core-10.2", "ROCM_PATH": "/opt/rocm/core-10.2"}}


def test_harness_libpath_env_p24_is_flagged_for_a_10_2_arm():
    """stage/env-p24.sh = the real box file the p24wt stages source: it exports LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib (the harness of hlscreen / hlnk-run2)."""
    probs = v.harness_libpath_problems({"env-p24.sh": text(STAGE / "env-p24.sh")}, ARMS_102)
    assert len(probs) == 1 and "core-10.0" in probs[0] and "a102-table" in probs[0] and "core-10.2" in probs[0]


def test_harness_libpath_env_for_10_2_whole_is_fine_and_unset_arms_are_fine():
    assert v.harness_libpath_problems({"env-hl102d.sh": text(STAGE / "env-hl102d.sh")}, ARMS_102) == []
    assert v.harness_libpath_problems({"env-p24.sh": text(STAGE / "env-p24.sh")}, {"base": {}}) == []


def test_harness_that_rederives_the_root_is_fine():
    """tools/pancake/abtest.py has rocm_root_for_config (STRATA_ROCM_ROOT of the arm env): not flagged even next to an env file that assigns 10.0."""
    ab = text(HERE / "abtest.py")
    assert "def rocm_root_for_config" in ab
    assert v.harness_libpath_problems({"abtest.py": ab}, ARMS_102) == []


def test_quality_gate_in_this_repo_hardcodes_no_rocm_root():
    """quality_gate.score() / fill() take LD_LIBRARY_PATH from rocm_root.resolve_checked() (STRATA_ROCM_ROOT, else the highest core-X.Y): no fixed root, so a 10.2 arm is not void (it was, with the old hard-coded core-10.0)."""
    qg = text(HERE / "quality_gate.py")
    assert "core-10.0" not in qg and "rocm_root.resolve_checked()" in qg
    assert v.harness_libpath_problems({"quality_gate.py": qg}, ARMS_102) == []


def test_environ_problems_proc_environ_of_the_engine():
    """SYNTHETIC /proc/<pid>/environ built around the real value of env-p24.sh (LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib)."""
    env = b"PATH=/usr/bin\0LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib\0HIP_VISIBLE_DEVICES=0\0"
    assert "core-10.2/lib" in v.environ_problems(env, "/opt/rocm/core-10.2")[0]
    assert v.environ_problems(env, "/opt/rocm/core-10.0") == []
    assert v.environ_problems(b"PATH=/usr/bin\0", "/opt/rocm/core-10.2")


def test_stage_log_unavailable_tests_with_rc_zero():
    """State log (q20r2make): 'all four host tests ... reported UNAVAILABLE/SKIPPED (targets not configured in this build: tests_pass=[] tests_fail=[])' with rc 0."""
    line = "CAVEAT: all four host tests (verify_ecap_test, q2_fast_parity_test) reported UNAVAILABLE/SKIPPED (targets not configured in this build: tests_pass=[] tests_fail=[])"
    assert v.stage_log_problems("DONE rc=0\n" + line + "\n") and not v.stage_log_problems("DONE rc=0\nall tests passed\n")


# ------------------------------------------------------------------------------------------------ regime / records
def test_table_floor_is_the_box_screen_rule():
    assert v.table_floor(["short", "edit", "longdec32k", "long64k"]) == 1900     # first long case decides (env-p24.sh screen())
    assert v.table_floor(["edit", "long64k"]) == 2000 and v.table_floor(["long10k"]) == 1500 and v.table_floor(["short"]) == 0


def test_records_from_stdout_iq3async2():
    rs = v.records_from_stdout(text(LOGS / "iq3async2-rep-lines.stdout"))
    assert [r["arm"] for r in rs].count("arena-ecap") == 3 and len(rs) == 10
    ecap = [r for r in rs if r["arm"] == "arena-ecap"]
    assert [bool(r.get("regime")) for r in ecap] == [True, True, False]           # the REGIME-PAUSE lines mark the starts before them as slow
    row = next(x for x in ecap[2]["rows"] if x["case"] == "longdec32k")
    assert row["decode_tps"] == 79.1 and row["prompt_tps"] == 1939.0


def test_start_state_modes():
    fast = {"rows": [{"case": "longdec32k", "decode_tps": 70, "prompt_tps": 1500.0}], "regime": {"slow": False, "prefill": 1500}}
    assert v.start_state(fast, "recorded", ["longdec32k"])[0] is True            # a recorded regime is authoritative in 'recorded' mode
    assert v.start_state(fast, "table", ["longdec32k"])[0] is False              # the table floor 1900 says slow
    assert v.start_state(fast, "none", ["longdec32k"])[0] is True
    assert v.start_state(fast, "1400", ["longdec32k"])[0] is True
    slow = {**fast, "regime": {"slow": True, "prefill": 1540, "load": 0.5}}
    assert v.start_state(slow, "none", [])[0] is False


# ------------------------------------------------------------------------------------------------ verdicts on recorded runs (acceptance 1)
def arm(vd, a):
    return vd["arms"][a]


def test_golden_s525c_fast_rows_only_matches_t1936_and_is_order_effect():
    """s525c (T-1936: edit -1.6%, short +0.3%, longdec32k -6.2% against the base; against base-late +7%).  By hand from the jsonl: base fast start = attempt 1
    (the first, slow one is discarded): edit (75+125)/2 = 100.2? see the asserts: values come from the raw rows; the late base is 12% below the early one on
    longdec32k (65.5 / 74.7) -> ORDER-EFFECT: the arm is judged against both bases and no claim stands."""
    vd = v.judge(recs("s525c"))
    base, plus = arm(vd, "base"), arm(vd, "plus-df2-ring-f16")
    assert base["starts"] == {"total": 2, "fast": 1, "slow_discarded": 1}
    d = {c: (plus["cases"][c]["value"] / base["cases"][c]["value"] - 1) * 100 for c in ("edit", "short", "longdec32k")}
    assert d["edit"] == pytest.approx(-1.6, abs=0.06) and d["short"] == pytest.approx(0.3, abs=0.06) and d["longdec32k"] == pytest.approx(-6.2, abs=0.06)
    assert vd["drift"]["longdec32k"] == pytest.approx(-12.3, abs=0.1)
    assert plus["state"] == v.ORDER and plus["cases"]["longdec32k"]["state"] == v.ORDER
    assert all(c["claim"] == "none" for c in plus["cases"].values())
    assert plus["cases"]["longdec32k"]["delta_pct"] == pytest.approx(0.0, abs=0.1)      # against the mean of both bases: no gain, no loss


def test_golden_s525_harness_promote_is_not_trusted():
    """s525: the harness printed 'PROMOTE to confirm' (+12.4 / +17.9 / +22.6) from slow base starts (attempts 0 and 1 of the base were slow: prefill 1540 and 1744, the
    stage .stdout says REGIME-RECOVERED).  On the fast starts only the arm shows no claim (the rows differ by less than their own spread)."""
    ds = RUNS / "s525.jsonl"
    assert "PROMOTE to confirm" in text(RUNS / "s525.stdout") and v.harness_promotes(ds) == {"plus-df2-ring-f16"}
    vd = v.judge(recs("s525"), harness_promote=v.harness_promotes(ds))
    base, plus = arm(vd, "base"), arm(vd, "plus-df2-ring-f16")
    assert base["starts"] == {"total": 3, "fast": 1, "slow_discarded": 2}
    assert max(abs(x) for x in vd["drift"].values()) < v.DRIFT_WARN       # the +29% 'ORDER EFFECT' of the harness came from the slow base rows
    assert plus["harness_promote"] and all(c["claim"] == "none" for c in plus["cases"].values())
    assert any("harness line not trusted" in r for r in plus["reasons"])


def test_golden_s537c_small_gain_on_edit_drift_just_over_the_limit_on_longdec():
    """s537c (T-1951: all rows fast; edit +4.1%; the harness printed ORDER EFFECT because longdec32k drifted -5.2%, edit +0.7%).  edit stays VALID (delta +4.1% inside a wide
    interval: no claim), longdec32k is ORDER-EFFECT (drift -5.2% > 5%), so the arm is ORDER-EFFECT: the tool agrees with the harness on the drift flag."""
    vd = v.judge(recs("s537c"))
    plus = arm(vd, "plus-kmiss-2-4")
    assert vd["drift"]["edit"] == pytest.approx(0.7, abs=0.06) and vd["drift"]["longdec32k"] == pytest.approx(-5.2, abs=0.06)
    assert plus["cases"]["edit"]["state"] == v.VALID and plus["cases"]["edit"]["delta_pct"] == pytest.approx(4.1, abs=0.06)
    assert plus["cases"]["longdec32k"]["state"] == v.ORDER and plus["state"] == v.ORDER
    assert arm(vd, "base")["starts"]["fast"] == 1 and arm(vd, "base")["state"] == v.VALID


def test_golden_iq3async2_from_the_stage_stdout():
    """iq3async2 (T-2089): drift short +9.2, edit -4.5, longdec32k -4.2, long64k +11.4, long100k +40.4 (all in the ledger); arena-async-exact: 'its only 32K start was slow,
    prefill 1153: MUDDY, no fast row'; arena-async-ecap (32K prefill 1720 = slow row only): MUDDY; arena-ecap's fast row: short 86 / 69, edit 184 / 182, 32K 79.1."""
    vd = v.judge(v.records_from_stdout(text(LOGS / "iq3async2-rep-lines.stdout")))
    assert vd["reference"] == "arena-exact"
    exp = {"short": 9.2, "edit": -4.5, "longdec32k": -4.2, "long64k": 11.4, "long100k": 40.4}
    for c, x in exp.items():
        assert vd["drift"][c] == pytest.approx(x, abs=0.06), c
    assert arm(vd, "arena-async-exact")["state"] == v.MUDDY and arm(vd, "arena-async-exact")["starts"]["fast"] == 0
    assert arm(vd, "arena-async-ecap")["state"] == v.MUDDY
    ecap = arm(vd, "arena-ecap")
    assert ecap["starts"] == {"total": 3, "fast": 1, "slow_discarded": 2}
    assert ecap["cases"]["short"]["value"] == pytest.approx((86.4 + 68.6) / 2, abs=0.01) and ecap["cases"]["edit"]["value"] == pytest.approx((183.5 + 181.9) / 2, abs=0.01)
    assert ecap["cases"]["longdec32k"]["value"] == 79.1
    assert ecap["state"] == v.ORDER and not any(c["claim"] == "gain" for c in ecap["cases"].values())      # the edit gain is labelled unconfirmed (drift)
    assert ecap["cases"]["edit"]["claim"] == "unconfirmed-gain"
    assert arm(vd, "arena-noov-exact")["state"] == v.ORDER


def test_golden_iq2flags_slow_arms_are_muddy_not_averaged():
    """iq2flags (T-2086): iq2-custom had three slow starts (prefill 1471 / 1464 / 1609, load 0.43-0.61 GiB/s): no fast row at all -> MUDDY; iq2-async's clean second start is the
    one that counts.  On the fast starts the base drift is ~0 (the harness's -8% came from its slow base-late attempts)."""
    vd = v.judge(recs("iq2flags"))
    assert arm(vd, "iq2-custom")["state"] == v.MUDDY and arm(vd, "iq2-custom")["starts"] == {"total": 3, "fast": 0, "slow_discarded": 3}
    assert arm(vd, "iq2-async")["starts"] == {"total": 2, "fast": 1, "slow_discarded": 1}
    assert arm(vd, "iq2-async")["cases"]["edit"]["value"] == pytest.approx((164.0 + 199.0) / 2, abs=1.0)
    assert arm(vd, "base-late")["starts"] == {"total": 3, "fast": 1, "slow_discarded": 2}
    assert max(abs(x) for x in vd["drift"].values()) < 1.0
    assert arm(vd, "iq2-gdnchunk")["state"] == v.VALID and arm(vd, "iq2-gdnchunk")["cases"]["edit"]["claim"] == "none"


def test_iq3flags_tier_change_and_slow_arms():
    """iq3flags: arena arms against an mmap 'stack' base: 'compare same-tier runs only' (the harness warned); arena-custom had no fast start."""
    vd = v.judge(recs("iq3flags"))
    for a in ("arena", "arena-async", "arena-gdnchunk"):
        assert arm(vd, a)["state"] == v.MUDDY and any("memory tier arena differs" in r for r in arm(vd, a)["reasons"])
        assert all(c["claim"] == "none" for c in arm(vd, a)["cases"].values())
    assert arm(vd, "arena-custom")["starts"]["fast"] == 0 and arm(vd, "arena-custom")["state"] == v.MUDDY
    assert vd["drift"]["long100k"] == pytest.approx(44.4, abs=0.06)
    assert arm(vd, "stack-notsum")["state"] == v.ORDER


def test_q20flags_recorded_regime_wins_over_the_table_floor_and_no_late_base_is_said():
    vd = v.judge(recs("q20flags"))
    assert arm(vd, "q20-custom")["starts"] == {"total": 2, "fast": 1, "slow_discarded": 1}
    assert arm(vd, "q20-gdnchunk")["starts"]["fast"] == 1               # prefill 1298 on a fast recorded start is not re-judged by the 1900 table
    assert any("no late base arm" in r for r in arm(vd, "q20-async")["reasons"])
    assert v.judge(recs("q20flags"), floor="table")["arms"]["q20-async"]["state"] == v.MUDDY      # with the table floor Q2_0's 1687 would be 'slow': the knob matters


def test_a_claim_needs_an_interval_that_excludes_zero():
    rows = lambda vals, case="edit": [{"case": case, "decode_tps": x, "prompt_tps": None} for x in vals]
    def rec(arm_, vals, rep=0, reg=None):
        return {"arm": arm_, "rep": rep, "attempt": 0, "rows": rows(vals), "regime": reg or {"slow": False}}
    base, late, up, noisy = rec("base", [100.0, 100.2]), rec("base-late", [100.1, 100.0]), rec("up", [120.0, 120.4]), rec("noisy", [90.0, 140.0])
    vd = v.judge([base, up, noisy, late])
    assert vd["arms"]["up"]["cases"]["edit"]["claim"] == "gain" and vd["arms"]["up"]["state"] == v.VALID
    assert vd["arms"]["noisy"]["cases"]["edit"]["claim"] == "none"
    assert vd["arms"]["up"]["cases"]["edit"]["interval_pct"][0] > 0


def test_fewer_than_two_fast_rows_on_an_edit_case_is_muddy():
    r = lambda arm_, n: {"arm": arm_, "rep": 0, "attempt": 0, "regime": {"slow": False}, "rows": [{"case": "edit", "decode_tps": 100.0, "prompt_tps": None}] * n}
    vd = v.judge([r("base", 2), r("x", 1), r("base-late", 2)])
    assert vd["arms"]["x"]["state"] == v.MUDDY and "1 fast row(s) on edit (need 2)" in vd["arms"]["x"]["reasons"][0]


def test_base_without_fast_rows_makes_every_arm_muddy():
    slow = {"slow": True, "prefill": 1000}
    r = lambda arm_, reg: {"arm": arm_, "rep": 0, "attempt": 0, "regime": reg, "rows": [{"case": "edit", "decode_tps": 100.0, "prompt_tps": None}] * 2}
    vd = v.judge([r("base", slow), r("x", {"slow": False}), r("base-late", {"slow": False})])
    assert vd["arms"]["base"]["state"] == v.MUDDY and vd["arms"]["x"]["state"] == v.MUDDY and "the base has no fast row" in " ".join(vd["arms"]["x"]["reasons"])


# ------------------------------------------------------------------------------------------------ logs in the results folder: guards drive the state
def make_run(tmp_path, name, logs):
    d = tmp_path / "res"
    (d / name).mkdir(parents=True)
    shutil.copy(RUNS / f"{name}.jsonl", d / f"{name}.jsonl")
    for fn, body in logs.items():
        (d / name / fn).write_text(body)
    return d


def test_void_log_makes_the_arm_void_in_the_verdict(tmp_path):
    """Acceptance 2: a 10.2 arm whose engine log says 'file=100500 runtime=100401' is VOID, whatever its numbers say."""
    d = make_run(tmp_path, "s525c", {"plus-df2-ring-f16-r0-a0.engine.log": text(LOGS / "hlreport-void-lines.txt"), "base-r0-a1.engine.log": "ok\n"})
    spec = {"arms": {"base": {}, "plus-df2-ring-f16": {"env": {"STRATA_DF2_RING_F16": "1"}}, "base-late": {}}, "cases": ["edit", "short", "longdec32k"]}
    vd = v.judge(v.load_jsonl(d / "s525c.jsonl"), spec, d / "s525c")
    a = vd["arms"]["plus-df2-ring-f16"]
    assert a["state"] == v.VOID and a["guards_run"] and "version_mismatch" in {g["code"] for g in a["guards"]}
    assert vd["arms"]["base"]["state"] in (v.VALID, v.ORDER)


def test_inert_arm_by_proof_count_zero(tmp_path):
    d = make_run(tmp_path, "s525c", {"plus-df2-ring-f16-r0-a0.engine.log": text(LOGS / "s524b-base-late-a1.slow-start.out")})
    spec = {"arms": {"base": {}, "plus-df2-ring-f16": {"env": {"STRATA_DF2_RING_F16": "1"}}, "base-late": {}},
            "proof": {"plus-df2-ring-f16": ["strata dflash2: STRATA_DF2_RING_F16=1"]}}
    vd = v.judge(v.load_jsonl(d / "s525c.jsonl"), spec, d / "s525c")
    assert vd["arms"]["plus-df2-ring-f16"]["state"] == v.INERT


def test_no_engine_logs_says_unverified(tmp_path):
    vd = v.judge(recs("s525c"), {"arms": {"base": {}, "plus-df2-ring-f16": {"env": {"STRATA_DF2_RING_F16": "1"}}, "base-late": {}}}, None)
    a = vd["arms"]["plus-df2-ring-f16"]
    assert not a["guards_run"] and any("guards NOT run" in r for r in a["reasons"])


def test_judge_cli_reproduces_the_verdict_from_the_result_dir(tmp_path, capsys):
    """Acceptance 3: one command, from the folder of a finished run."""
    d = make_run(tmp_path, "s525c", {})
    assert v.main(["judge", str(d)]) == 0
    out = json.loads((d / "s525c.verdict.json").read_text())
    assert out == json.loads(json.dumps(v.judge(v.load_jsonl(d / "s525c.jsonl"), None, d / "s525c", name="s525c")))
    assert (d / "s525c.verdict.txt").read_text().startswith("verdict s525c:")
    assert v.main(["judge", str(d), "--strict"]) == 0            # nothing VOID / INERT / MUDDY here: only the arm's ORDER-EFFECT label
    md = v.report_md(out)
    assert "| plus-df2-ring-f16 | longdec32k | ORDER-EFFECT |" in md


def test_judge_cli_strict_exit_code_on_a_muddy_arm(tmp_path):
    d = make_run(tmp_path, "iq2flags", {})
    assert v.main(["judge", str(d)]) == 0                         # the stage rc / exit is not the verdict
    assert v.main(["judge", str(d), "--strict"]) == 1             # iq2-custom is MUDDY


def test_judge_falls_back_to_the_stdout(tmp_path):
    d = tmp_path / "o"
    d.mkdir()
    shutil.copy(LOGS / "iq3async2-rep-lines.stdout", d / "iq3async2.stdout")
    assert v.main(["judge", str(d)]) == 0
    assert json.loads((d / "iq3async2.verdict.json").read_text())["arms"]["arena-async-exact"]["state"] == v.MUDDY


# ------------------------------------------------------------------------------------------------ preflight
def test_preflight_guards_with_injected_environment(tmp_path):
    exe = tmp_path / "strata"
    exe.write_text("x")
    spec = {"exe": str(exe), "arms": {"base": {}, "a102": {"env": {"STRATA_ROCM_ROOT": "/opt/rocm/core-10.2"}}}}
    base = {"log": str(tmp_path / "engine.log"), "args": ["--model", "/m/x.gguf"]}
    res = v.preflight(spec, root=tmp_path, harness_texts={"env-p24.sh": text(STAGE / "env-p24.sh")}, kinds=("run",), base_cfg=base, free_gib=100.0,
                      cmdlines={1: "bash", 2: "/usr/bin/python3 tools/pancake/abtest.py x.json --out y"}, resolver=lambda p: "/mnt/hdd1/m/x.gguf")
    bad = {r["check"] for r in res if not r["ok"]}
    assert bad == {"library_path", "box_idle", "model_on_hdd"}
    ok = v.preflight(spec, root=tmp_path, harness_texts={}, kinds=("run",), base_cfg=base, free_gib=100.0, cmdlines={1: "bash"}, resolver=lambda p: p)
    assert v.preflight_ok(ok), ok


def test_preflight_disk_floor_and_missing_exe(tmp_path):
    spec = {"exe": str(tmp_path / "nope"), "arms": {"base": {}}}
    res = v.preflight(spec, root=tmp_path, base_cfg={"args": []}, free_gib=3.0, kinds=())
    assert {r["check"] for r in res if not r["ok"]} == {"exe:base", "disk_floor"}


def test_preflight_quality_gate_kind_accepts_a_10_2_arm_in_this_repo(tmp_path):   # quality_gate.py now takes the root from rocm_root.py
    exe = tmp_path / "strata"
    exe.write_text("x")
    spec = {"exe": str(exe), "arms": {"ref": {}, "c": {"env": {"ROCM_PATH": "/opt/rocm/core-10.2"}}}}
    res = v.preflight(spec, root=tmp_path, base_cfg={"args": []}, free_gib=99, kinds=("qg",))
    assert all(r["ok"] for r in res if r["check"] == "library_path")      # no fixed LD_LIBRARY_PATH left in quality_gate.py (it was core-10.0)
    res = v.preflight(spec, root=tmp_path, base_cfg={"args": []}, free_gib=99, kinds=("run",))
    assert all(r["ok"] for r in res if r["check"] == "library_path")      # abtest.py honours STRATA_ROCM_ROOT / ROCM_PATH


def test_foreign_engines_use_abtests_busy_rule():
    lines = {1: "/usr/bin/python3 tools/pancake/abtest.py a.json", 2: "/home/dan/build-hip/strata --serve", 3: "vim notes.txt"}
    assert set(v.foreign_engines(lines)) == {1, 2}


def test_abtest_command_uses_the_spec_long_case_floor():
    spec = {"cases": ["short", "edit", "longdec32k"]}
    cmd = v.abtest_command("spec.json", "out.jsonl", spec=spec, python="python3")
    assert cmd[cmd.index("--regime-prefill-min") + 1] == "1900" and "--regime-all" in cmd and cmd[cmd.index("--regime-retries") + 1] == "2"
    assert cmd[cmd.index("--tier") + 1] == "screen"


def test_run_without_go_starts_nothing(tmp_path, capsys):
    sp = tmp_path / "s.json"
    sp.write_text(json.dumps({"base": "x.json", "cases": ["edit"], "arms": {"base": {}}}))
    assert v.main(["run", str(sp), "--out", str(tmp_path / "o.jsonl")]) == 0
    assert "plan only" in capsys.readouterr().out and not (tmp_path / "o.jsonl").exists()


# ------------------------------------------------------------------------------------------------ gates
SPEC = {"base": "b.json", "cases": ["edit"], "proof": {"x": ["p"]}, "arms": {"warmup": {}, "ref": {"env": {}}, "ecap": {"env": {"STRATA_VERIFY_ECAP": "1"}}, "wb": {"env": {"A": "1"}}, "base-late": {}}}


def test_trim_spec_one_arm_set_reference_first():
    t = v.trim_spec(SPEC, ["ref", "ecap", "wb"])
    assert list(t["arms"]) == ["ref", "ecap", "wb"] and "proof" not in t and t["base"] == "b.json"
    with pytest.raises(SystemExit):
        v.trim_spec(SPEC, ["ref", "nope"])
    with pytest.raises(SystemExit):
        v.trim_spec(SPEC, ["ref"])


def test_gate_commands_and_the_history_set_requirement(tmp_path):
    c = v.gate_commands("g.json", tmp_path, ["qg", "tg", "ppl", "wkl"], python="py", ppl_args=["--set", "s.json"])
    assert c["qg"][1].endswith("quality_gate.py") and c["tg"][1].endswith("task_gate.py") and c["wkl"] is None and c["ppl"][1].endswith("ppl_gate.py")
    with pytest.raises(SystemExit):
        v.gate_commands("g.json", tmp_path, ["tgh"])
    h = v.gate_commands("g.json", tmp_path, ["tgh"], python="py", history_set="h.json")["tgh"]
    assert h[h.index("--limit") + 1] == "100" and h[h.index("--reps") + 1] == "3" and "--tasks-only" in h
    with pytest.raises(SystemExit):
        v.gate_commands("g.json", tmp_path, ["zz"])


def test_gates_without_go_prints_the_plan_and_starts_nothing(tmp_path, capsys):
    sp = tmp_path / "s.json"
    sp.write_text(json.dumps(SPEC))
    out = tmp_path / "g"
    assert v.main(["gates", str(sp), "--arms", "ref,ecap", "--kinds", "qg,tg,wkl", "--out", str(out)]) == 0
    t = capsys.readouterr().out
    assert "plan only (no --go flag)" in t and "NOT IMPLEMENTED" in t and "reference scored twice" in t and not out.exists()


def test_window_kl_spec_is_a_spec_only_stub():
    s = v.window_kl_spec()
    assert s["status"] == "NOT IMPLEMENTED" and len(s["needs"]) == 3


def test_gate_class_from_the_real_iq3_s_gate_outputs():
    """Real outputs of qgiq3s / tgiq3s / tgiq3sh (bench/results/2026-12-03-gates-flags): arena-ecap token forcing PASS, task gate INCONCLUSIVE -2.2 pts, history gate -3.3 pts
    INCONCLUSIVE (state log T-2070 / T-2071 / T-2072); arena-exact all PASS.  The A/B/C/D mapping is PROVISIONAL (see gate_class)."""
    qg = v.parse_qg_verdict(text(GATES / "qgiq3s-arena-ecap.verdict.json"))
    assert qg["verdict"] == "PASS" and qg["diff"] == -0.027 and qg["margin"] == v.QG_MARGIN_PT
    tg = v.parse_tg_summary(text(GATES / "tgiq3s-summary.txt"))
    assert set(tg) == {"ecap-res", "arena-exact", "arena-ecap"} and tg["arena-ecap"]["verdict"] == "INCONCLUSIVE" and tg["arena-ecap"]["diff"] == -2.2
    assert tg["arena-ecap"]["ci"] == [-8.9, 0.0] and tg["arena-ecap"]["margin"] == v.TG_MARGIN_PT
    tgh = v.parse_tg_summary(text(GATES / "tgiq3sh-summary.txt"))
    assert v.gate_class([qg, tg["arena-ecap"], tgh["arena-ecap"]]) == "B"
    assert v.gate_class([qg, tg["arena-exact"]]) == "A"
    assert v.gate_class([qg, {"kind": "tg", "verdict": "REJECT", "diff": -9.0, "margin": 5.0, "loss": 9.0}]) == "D"
    assert v.gate_class([{"kind": "tg", "verdict": "INCONCLUSIVE", "diff": -7.0, "margin": 5.0, "loss": 7.0}]) == "C"
    assert v.gate_class([]) == "none"


# ------------------------------------------------------------------------------------------------ lint-stage
def lint(name):
    return v.lint_stage_text(text(STAGE / name), name)


def test_lint_stage_passes_the_tfa_scripts_and_the_box_env_files():
    for n in ("tfa_common.sh", "tfa_gate.sh", "tfa_dl_wait.sh", "env-p24.sh", "env-hl102d.sh"):
        assert [f for f in lint(n) if f["severity"] == "ERROR"] == [], n
        ok, err = v.sh_syntax(STAGE / n)
        assert ok in (True, None), (n, err)


def test_lint_stage_fails_a_deliberately_bad_script():
    f = lint("bad_stage.sh")
    c = {x["code"] for x in f if x["severity"] == "ERROR"}
    assert {"unguarded_rm", "gate_word_in_ssh_line", "pkill_f", "unset_variable"} <= c


def test_lint_stage_syntax_error_and_stage_lines():
    ok, err = v.sh_syntax(STAGE / "bad_stage_syntax.sh")
    assert ok in (False, None)
    f = lint("stages_bad.txt")
    assert [x["line"] for x in f if x["code"] == "gate_word_in_stage_line"] == [3]


def test_lint_stage_missing_rc_write_is_a_warning():
    f = v.lint_stage_text("X=1\necho $X\nexit 2\n")
    assert [x["code"] for x in f] == ["missing_rc_write"] and f[0]["severity"] == "WARN"
    assert v.lint_stage_text('X=1\necho $X\necho 2 > "$X.rc"\nexit 2\n') == []


def test_lint_stage_guarded_rm_is_fine():
    assert not [x for x in v.lint_stage_text('D=/x\necho $D\nrm -rf "${D:?}/old"\necho 0 > a.rc\n') if x["code"] == "unguarded_rm"]


@pytest.mark.skipif(shutil.which("sh") is None, reason="no sh")
def test_stub_run_catches_an_unbound_variable_and_a_wait_loop():
    rc, err = v.stub_run(STAGE / "bad_stage.sh")
    assert rc == 1 and "unbound variable" in err
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        good = Path(d) / "good.sh"
        good.write_text("X=1\necho $X\nssh box true\n")
        assert v.stub_run(good)[0] == 0
        loop = Path(d) / "loop.sh"
        loop.write_text("while [ ! -f /nonexistent/never ]; do :; done\n")
        assert v.stub_run(loop, timeout=2)[0] == 124


def test_lint_stage_cli_exit_codes(tmp_path):
    assert v.main(["lint-stage", str(STAGE / "tfa_common.sh")]) == 0
    assert v.main(["lint-stage", str(STAGE / "bad_stage.sh")]) == 1


# ------------------------------------------------------------------------------------------------ spec_lint integration
def test_spec_lint_accepts_the_verify_key(tmp_path):
    """abtest.py and spec_lint ignore unknown top-level keys: a spec with a verify block still lints exactly like it did."""
    import subprocess
    src = ROOT_SPEC = HERE.parents[1] / "bench" / "specs"
    specs = sorted(src.glob("525-*.json"))
    if not specs:
        pytest.skip("bench/specs not in this checkout")
    d = tmp_path / "specs"
    d.mkdir()
    s = json.loads(specs[0].read_text(encoding="utf-8"))
    base = subprocess.run([sys.executable, str(HERE / "spec_lint.py"), "--dir", str(d)], capture_output=True, text=True).returncode
    (d / specs[0].name).write_text(json.dumps(s))
    plain = subprocess.run([sys.executable, str(HERE / "spec_lint.py"), "--dir", str(d)], capture_output=True, text=True)
    s["verify"] = {"tier": "arena", "allow": {"base": ["no_tuning_table"]}, "q36": False, "regime_prefill_min": 1900}
    (d / specs[0].name).write_text(json.dumps(s))
    withv = subprocess.run([sys.executable, str(HERE / "spec_lint.py"), "--dir", str(d)], capture_output=True, text=True)
    assert (withv.returncode, withv.stdout) == (plain.returncode, plain.stdout) and base in (0, 2)


def test_render_text_is_abtests_placeholder_rule():
    """The non-path placeholders equal abtest.render_preset's; <REPO> is written with forward slashes (abtest's os.path form is invalid JSON on Windows)."""
    txt = '{"exe": "<REPO>/build-hip/strata", "a": "<STRATA_DATA>/x", "b": "<MODELS>/m"}'
    got = json.loads(v.render_text(txt, HERE.parents[1]))
    want = abtest.render_preset(txt.replace("<REPO>/build-hip/strata", "E"), "R")
    assert json.loads(want)["a"] == got["a"] and json.loads(want)["b"] == got["b"] and got["exe"].endswith("/build-hip/strata") and "\\" not in got["exe"]
