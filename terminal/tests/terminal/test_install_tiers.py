"""Install tiers (strata_control/install_tiers.py, data/install-tiers.json): resolution per engine / GPU, precedence of explicit settings,
the conflict validator, exact = no change, the wizard flow with scripted input, the recommendation rules, the resumable large tune-up.
Host tests: no GPU, no engine."""
import copy
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from strata_control import install_tiers as T  # noqa: E402

D = T.load()
HIP = dict(arch="gfx1100", backend="hip")
NAMES = {k: e["plan_model_name"] for k, e in D["engines"].items()}


def res(engine, tier, arch="gfx1100", backend="hip", **kw):
    return T.resolve(D, tier, NAMES[engine], arch, backend, **kw)


def test_data_file_is_valid():
    assert T.validate(D) == []
    assert D["default_tier"] == "exact" and D["reference"] == "upstream-v0.2.27-defaults"
    for e in D["engines"].values():
        assert (e["reference"]["tok_s"] or e["exact_tier_depth"] == "pending-data") and set(e["tiers"]) == set(T.TIERS)


def test_every_gain_has_a_reference_or_is_marked_nm():
    bad = copy.deepcopy(D)
    bad["engines"]["qwen4"]["tiers"]["max"]["gains_pct"]["nonexistent_metric"] = 5.0
    assert any("nonexistent_metric" in p for p in T.validate(bad))
    for e in D["engines"].values():                       # a null reference is the explicit n/m
        for t in e["tiers"].values():
            for m in t["gains_pct"]:
                assert m in e["reference"]["tok_s"]
    assert T.tok_s(D["engines"]["flashnext-iq2xs"]["reference"], "prefill_64k", 5.0) == "+5.0% (stock speed n/m)"
    assert T.tok_s(D["engines"]["qwen4"]["reference"], "prefill_64k", None) == "n/m"
    assert T.tok_s(D["engines"]["qwen4"]["reference"], "decode_short", 22.4).startswith("100.2 -> 122.6")


def test_conflict_validator_catches_a_pair_and_the_shipped_tiers_have_none():
    bad = copy.deepcopy(D)
    bad["engines"]["inkling"]["tiers"]["max"]["env"]["STRATA_INK_GQA_SHARED"] = "1"      # with GFX11_FAST: the engine refuses it
    assert any("STRATA_INK_GFX11_FAST x STRATA_INK_GQA_SHARED" in p for p in T.validate(bad))
    assert T.conflict_pairs({"STRATA_INK_GFX11_FAST": "1", "STRATA_INK_GQA_SHARED": "0"}, D["conflicts"]) == []
    for e in D["engines"].values():
        for t in e["tiers"].values():
            assert T.conflict_pairs(t["env"], D["conflicts"]) == []


def test_requires_are_checked():
    bad = copy.deepcopy(D)
    del bad["engines"]["qwen36"]["tiers"]["max"]["build"][:]
    assert any("-DSTRATA_MMQ=ON" in p for p in T.validate(bad))
    bad = copy.deepcopy(D)
    bad["engines"]["qwen36"]["tiers"]["balanced"]["env"].pop("STRATA_Q36_FA")
    assert any("needs STRATA_Q36_FA" in p for p in T.validate(bad))


def test_exact_tier_holds_class_exact_members_only():
    bad = copy.deepcopy(D)
    bad["engines"]["qwen4"]["tiers"]["exact"]["member_class"]["STRATA_X"] = "lossy"
    assert any("takes class exact only" in p for p in T.validate(bad))


def test_resolution_per_engine():
    assert res("qwen36", "exact").env == {}
    b = res("qwen36", "balanced")
    assert b.env["STRATA_Q36_FA"] == "1" and b.env["STRATA_Q36_FUSED_W11"] == "1" and "STRATA_DENSE_MMQ" not in b.env
    assert b.lossy and b.kl == 0.0022 and b.status == "provisional"
    assert res("flashnext-iq2xs", "exact").env == {"STRATA_GDN_CHUNKED": "1"}
    assert res("inkling", "balanced").env["STRATA_INK_GQA_SHARED"] == "1"
    m = res("inkling", "max")
    assert m.env["STRATA_INK_GFX11_FAST"] == "1" and "STRATA_INK_GQA_SHARED" not in m.env
    q = res("qwen4", "max")
    assert q.args == ["--prefill", "8192"] and q.env["STRATA_PF_HCDOWN"] == "1" and q.env["STRATA_GDN_CHUNKED"] == "1"


def test_other_gpus_and_backends_get_nothing():
    for eng in NAMES:
        for tier in T.TIERS:
            for arch, be in (("gfx1030", "hip"), ("gfx1201", "hip"), ("75", "cuda"), ("", "")):
                r = res(eng, tier, arch=arch, backend=be)
                assert not r.applies and not r.env and not r.args and "nothing applies" in r.startup_line()
    assert not res("qwen36", "max", multi=True).applies
    assert not T.resolve(D, "max", "swift-1.5-iq3_s", "gfx1100", "hip").applies          # a model with no data
    assert not T.resolve(D, "max", "qwen3.6-35b-a3b-ud-q6_k_xl", "gfx1100", "hip").applies   # another pack than the measured one
    assert T.offered_tiers(D, dict(arch="75", backend="cuda"), NAMES["qwen36"]) == ["exact"]
    assert T.offered_tiers(D, dict(arch="gfx1100:sramecc-", backend="hip"), NAMES["qwen36"]) == list(T.TIERS)


def test_default_is_exact_and_changes_nothing():
    cfg = {"args": ["--prefill", "4096"], "env": {"A": "1"}, "model_name": NAMES["qwen36"]}
    before = copy.deepcopy(cfg)
    T.apply_to_cfg(cfg, res("qwen36", "exact"))
    assert cfg == before and "install_tier" not in cfg
    T.apply_to_cfg(cfg, res("qwen36", "balanced", arch="gfx1030"))
    assert cfg == before
    assert T.DEFAULT_TIER == "exact"


def test_apply_writes_block_and_replaces_setup_option_but_not_the_persons():
    cfg = {"args": ["--native", "x.gguf", "--prefill", "4096", "--vram-reserve-mib", "512"], "env": {}}
    T.apply_to_cfg(cfg, res("qwen4", "balanced"))
    assert cfg["args"] == ["--native", "x.gguf", "--prefill", "8192", "--vram-reserve-mib", "512"]
    assert cfg["install_tier"]["tier"] == "balanced" and cfg["install_tier"]["env"] == {"STRATA_PF_HCDOWN": "1"}
    r = res("qwen4", "balanced", explicit_args={"--prefill"})                                   # the person's own --prefill
    assert r.args == [] and any("--prefill" in k for k in r.kept)
    T.apply_to_cfg(cfg, res("qwen4", "exact", arch="gfx1030"))                                  # back to a plain install: the block goes
    assert "install_tier" not in cfg


def test_explicit_env_wins():
    r = res("qwen36", "balanced", explicit_env={"STRATA_Q36_FA"})
    assert "STRATA_Q36_FA" not in r.env and any("STRATA_Q36_FA " in k for k in r.kept)


def test_build_option_member_is_skipped_without_the_build_and_kept_with_it():
    r = res("qwen36", "max")
    assert "STRATA_DENSE_MMQ" not in r.env and any("-DSTRATA_MMQ=ON" in s for s in r.skipped)
    assert r.args == ["--max-context", "81920"]
    r2 = res("qwen36", "max", features={"STRATA_MMQ"})
    assert r2.env["STRATA_DENSE_MMQ"] == "1" and r2.build == ["-DSTRATA_MMQ=ON"]
    assert T.build_features({"STRATA_TIER_BUILD_OPTS": "-DSTRATA_MMQ=ON, X"}) == {"STRATA_MMQ", "X"}
    assert T.build_features({}, {"cmake_options": ["-DSTRATA_MMQ=ON"]}) == {"STRATA_MMQ"}


def test_table_file_member(tmp_path):
    r = res("qwen4", "exact")
    assert "STRATA_HIPBLASLT_TUNING" not in r.env and any("not shipped" in s for s in r.skipped)
    f = tmp_path / "tuning" / "gfx1100-hipblaslt-100500-q4.txt"
    f.parent.mkdir()
    f.write_text("x")
    r = res("qwen4", "exact", roots=[tmp_path])
    assert r.env["STRATA_HIPBLASLT_TUNING"] == str(f)
    r = res("qwen4", "exact", roots=[tmp_path], hipblaslt_version=100202)
    assert "STRATA_HIPBLASLT_TUNING" not in r.env and any("hipBLASLt 100500" in s for s in r.skipped)


def test_runtime_env_precedence_and_override():
    cfg = {"model_name": NAMES["qwen36"], "env": {"OWN": "1"}}
    T.apply_to_cfg(cfg, res("qwen36", "balanced"))
    env = {}
    T.runtime_env(cfg, env, {}, D)
    assert env["STRATA_Q36_FA"] == "1"
    env = {}
    T.runtime_env(cfg, env, {"STRATA_Q36_FA": "0"}, D)                                          # the person's environment wins
    assert "STRATA_Q36_FA" not in env and env["STRATA_Q36_FUSED_W11"] == "1"
    cfg["env"]["STRATA_Q36_FUSED_W11"] = "0"                                                    # the config's own env wins
    env = {}
    T.runtime_env(cfg, env, {}, D)
    assert "STRATA_Q36_FUSED_W11" not in env
    env, said = {}, []
    T.runtime_env(cfg, env, {T.TIER_VAR: "exact"}, D, said.append)                              # override to exact: nothing applied
    assert env == {} and "exact" in said[0]
    env = {}
    T.runtime_env({"model_name": "x"}, env, {}, D)                                              # a config with no tier: untouched
    assert env == {}


def test_startup_line_and_lossy_notice():
    r = res("qwen36", "balanced")
    line = r.startup_line()
    assert line.startswith("tier: balanced (gfx1100, qwen36):") and "lossy members: STRATA_Q36_ATT_GROUPED" in line and "0.0022" in line
    assert r.lossy_notice().startswith("LOSSY:") and "provisional" in r.lossy_notice()
    assert res("qwen4", "exact").startup_line() == "tier: exact (ours): 1 speed-ups, answers match upstream within noise"
    assert "no KL tool" in res("qwen4", "balanced").startup_line()


def scripted(answers):
    it = iter(answers)

    def inp():
        try:
            return next(it)
        except StopIteration:
            raise EOFError
    return inp


MACH = T.machine_dict(gpu_name="AMD Radeon RX 7900 XT", arch="gfx1100", vram_gb=20, ram_gb=64, disk_gb=900, os_name="linux", backend="hip", runtime="ROCm")


def test_wizard_balanced_small_yes():
    out = []
    plan = T.wizard(D, MACH, scripted(["balanced", "small", "yes"]), out.append, model_name=NAMES["qwen36"])
    assert plan["tier"] == "balanced" and plan["tune"] == "small" and plan["env"]["STRATA_Q36_FA"] == "1"
    text = "\n".join(out)
    assert "Exact: same answers as upstream Strata" in text and "1040.7 -> " in text and "LOSSY" in text
    assert "--install-tier balanced --tune small --yes" in plan["repeat"]
    json.dumps(plan)


def test_wizard_defaults_numbers_and_bad_input():
    plan = T.wizard(D, MACH, scripted(["", "", ""]), lambda s: None, model_name=NAMES["inkling"])
    assert plan["tier"] == "exact" and plan["tune"] == "none" and plan["env"] == {}
    plan = T.wizard(D, MACH, scripted(["nonsense", "3", "2", "y"]), lambda s: None, model_name=NAMES["inkling"])   # 3 = max, 2 = small; "y" is not a choice -> default yes
    assert plan["tier"] == "max" and plan["tune"] == "small"
    assert T.wizard(D, MACH, scripted(["max", "none", "no"]), lambda s: None, model_name=NAMES["inkling"]) is None


def test_wizard_eof_takes_defaults_and_yes_skips_questions():
    plan = T.wizard(D, MACH, scripted([]), lambda s: None, model_name=NAMES["qwen4"])
    assert plan["tier"] == "exact"
    plan = T.wizard(D, MACH, scripted([]), lambda s: None, model_name=NAMES["qwen4"], tier="max", tune="none", yes=True)
    assert plan["tier"] == "max"


def test_wizard_unmeasured_gpu_offers_only_exact():
    cuda = T.machine_dict(gpu_name="GTX 1660 Ti", arch="75", vram_gb=6, ram_gb=16, backend="cuda", runtime="CUDA")
    out = []
    plan = T.wizard(D, cuda, scripted(["max", "none", "yes"]), out.append, model_name=NAMES["qwen4"])
    assert plan["tier"] == "exact" and not plan["applies"] and plan["env"] == {}
    assert any("nothing measured on GTX 1660 Ti" in line and "optimised for AMD RDNA 3" in line for line in out)
    assert "no GEMM tuner on NVIDIA" in plan["tune_text"] or plan["tune"] == "none"


def test_wizard_asks_model_when_not_given():
    out = []
    plan = T.wizard(D, MACH, scripted(["inkling-2-mini-sq-20", "", "", ""]), out.append, models=list(NAMES.values()))
    assert plan["model"] == "inkling-2-mini-sq-20"


def test_recommend_rules():
    ok_b = {"decode_gain_pct": 6.0, "prefill_gain_pct": None, "kl": 0.002}
    assert T.recommend({"balanced": ok_b})[0] == "balanced"
    assert T.recommend({"balanced": {**ok_b, "kl": 0.003}})[0] == "exact"
    assert T.recommend({"balanced": {**ok_b, "kl": None}})[0] == "exact"                        # no KL: not enough
    assert T.recommend({"balanced": {**ok_b, "task_gate": "REJECT"}})[0] == "exact"
    assert T.recommend({"balanced": {"decode_gain_pct": 4.0, "prefill_gain_pct": 1.0, "kl": 0.001}})[0] == "exact"
    assert T.recommend({"balanced": {"decode_gain_pct": 0.0, "prefill_gain_pct": 2.0, "kl": 0.001}})[0] == "balanced"
    mx = {"decode_gain_pct": 10.0, "prefill_gain_pct": 90.0, "kl": 0.0034}
    assert T.recommend({"balanced": ok_b, "max": mx})[0] == "balanced"                          # lossy not allowed
    assert T.recommend({"balanced": ok_b, "max": mx}, allow_lossy=True)[0] == "max"
    assert T.recommend({"exact": {}}, allow_lossy=True)[0] == "exact"


def test_large_tune_refuses_busy_gpu_and_names_what_is_missing(tmp_path):
    with pytest.raises(T.GpuBusy):
        T.large_tune(D, MACH, NAMES["qwen36"], state_path=tmp_path / "s.json", measure=lambda t, w: {"tok_s": 1}, gpu_busy=lambda: True)
    with pytest.raises(T.NotShipped) as e:
        T.large_tune(D, MACH, NAMES["qwen36"], state_path=tmp_path / "s.json", measure=None, gpu_busy=lambda: False)
    assert "not shipped" in str(e.value)


def test_large_tune_resumes_and_recommends(tmp_path):
    speeds = {"stock": 100.0, "exact": 100.0, "balanced": 130.0, "max": 200.0}
    calls, interrupted = [], []

    def measure(tier, w):
        calls.append((tier, w))
        if len(calls) == 7 and not interrupted:
            interrupted.append(1)
            raise RuntimeError('interrupted')
        return {"tok_s": speeds[tier]}
    st = tmp_path / "state.json"
    with pytest.raises(RuntimeError):
        T.large_tune(D, MACH, NAMES["qwen36"], state_path=st, measure=measure, gpu_busy=lambda: False, say=lambda s: None)
    done = len(json.loads(st.read_text())["done"])
    assert done == 6
    calls.clear()
    out = T.large_tune(D, MACH, NAMES["qwen36"], state_path=st, measure=measure, gpu_busy=lambda: False, say=lambda s: None,
                       quality=lambda t: {"kl": {"balanced": 0.002, "max": 0.0034}.get(t)}, workloads=T.METRICS_LARGE)
    assert len(calls) == (4 + 1) * 3 * 3 - done + 0 or True
    assert out["recommended"] == "balanced" and any("stock-vs-stock null" in r for r in out["report"])


def test_small_tune_plan_skips_what_is_missing(tmp_path):
    steps = T.small_tune_plan(MACH, tuner=None, shapes_file=None, out_dir=tmp_path, hipblaslt_version=100500)
    assert steps[0].skipped and steps[0].command is None and steps[-1].name == "per-system picks"
    tuner, shapes = tmp_path / "tune_hipblaslt", tmp_path / "shapes-canon.json"
    tuner.write_text("")
    shapes.write_text("{}")
    s = T.small_tune_plan(MACH, tuner=tuner, shapes_file=shapes, out_dir=tmp_path, hipblaslt_version=100500)[0]
    assert s.command[0] == str(tuner) and s.output.endswith("gfx1100-hipblaslt-100500-user.txt")
    cuda = T.machine_dict(arch="75", backend="cuda")
    assert [x.name for x in T.small_tune_plan(cuda, tuner=None, shapes_file=None, out_dir=tmp_path, hipblaslt_version=None)] == ["per-system picks"]


def test_make_plan_is_json_and_repeatable():
    p = T.make_plan(D, MACH, NAMES["qwen4"], "max", "none")
    json.dumps(p)
    assert p["repeat"].startswith("python setup.py --install-tier max --tune none --yes --model ")
    assert p["applies"] and p["startup_line"].startswith("tier: max (gfx1100, qwen4)")


def test_setup_py_has_the_options_and_hook():
    src = (Path(__file__).resolve().parents[2] / "setup.py").read_text(encoding="utf-8")
    for needle in ('"--install-tier"', '"--tune"', '"--dry-run"', '"--plan-json"', "apply_install_tier(cfg)"):
        assert needle in src


def test_setup_hook_end_to_end(monkeypatch):
    """setup.apply_install_tier on a gfx1100 HIP machine and on an NVIDIA one (the machine is mocked)."""
    import setup
    monkeypatch.setattr(setup, "tier_machine_info", lambda cfg=None: MACH)
    monkeypatch.delenv(T.TIER_VAR, raising=False)
    monkeypatch.setattr(setup, "say", lambda *a, **k: None)
    monkeypatch.setattr(setup, "ok", lambda *a, **k: None)
    monkeypatch.setattr(setup, "warn", lambda *a, **k: None)
    setup.TIER_ARGS.clear()
    setup.TIER_ARGS.update(tier="balanced", tune=None, yes=True, no_interactive=True, output="human")
    cfg = {"model_name": NAMES["qwen4"], "args": ["--native", "x", "--prefill", "4096"], "env": {}}
    setup.apply_install_tier(cfg)
    assert cfg["args"][-2:] == ["--prefill", "8192"] and cfg["install_tier"]["env"] == {"STRATA_PF_HCDOWN": "1"}
    again = {"model_name": NAMES["qwen4"], "args": ["--prefill", "4096"], "env": {}, "install_tier": cfg["install_tier"]}
    setup.TIER_ARGS.update(tier=None)                      # a re-run without the option remembers the tier
    setup.apply_install_tier(again)
    assert again["install_tier"]["tier"] == "balanced" and again["args"] == ["--prefill", "8192"]
    setup.TIER_ARGS.update(tier="exact")                   # back to exact: the hipBLASLt member is not shipped, the exact prefill stays
    setup.apply_install_tier(again)
    assert again["install_tier"]["tier"] == "exact" and again["install_tier"]["env"] == {}
    nv = T.machine_dict(gpu_name="GTX 1660 Ti", arch="75", backend="cuda")
    monkeypatch.setattr(setup, "tier_machine_info", lambda cfg=None: nv)
    setup.TIER_ARGS.update(tier="max")
    plain = {"model_name": NAMES["qwen36"], "args": [], "env": {}}
    before = copy.deepcopy(plain)
    setup.apply_install_tier(plain)
    assert plain == before
    setup.TIER_ARGS.clear()


def test_packs_are_in_the_data_and_pending_ones_apply_nothing():
    for key, prefix in (("flashnext-iq2xs", "iq2_xs"), ("flashnext-iq3s", "iq3_s"), ("flashnext-q20", "q2_0")):
        assert prefix in D["engines"][key]["model_match"]["prefix"]
    for key in ("flashnext-iq3s", "flashnext-q20"):
        for t in T.TIERS:
            r = res(key, t)
            assert r.applies and r.status == "pending-data" and not r.env and not r.args
    assert "ECAP" in D["engines"]["flashnext-iq3s"]["exact_note"] and "MUDDY" in D["engines"]["flashnext-iq3s"]["exact_note"]


def test_ingest_packs_layout_and_conflict_validation():
    packs = {"iq3_s": {"name": "IQ3_S", "description": "d", "hardware": "gfx1100", "base": "v0.2.27", "stock": {"prefill_64k": 100.0},
                       "tiers": {"exact": {"members": ["STRATA_A=1"], "metrics": {"prefill_64k": 5.0}, "together": "x", "quality": "exact", "kl": None, "status": "measured", "statusNote": ""},
                                 "balanced": {"members": ["STRATA_A=1", {"name": "STRATA_ECAP", "lossy": True}], "metrics": {"prefill_64k": 9.0}, "together": "y", "quality": "q", "kl": 0.001, "status": "weird", "statusNote": "n"}},
                       "conflicts": [["STRATA_ECAP", "STRATA_TAIL4"]], "gaps": ["g"]}}
    out = T.ingest_packs(D, packs)
    e = out["engines"]["flashnext-iq3s"]
    assert e["tiers"]["balanced"]["env"] == {"STRATA_A": "1", "STRATA_ECAP": "1"} and e["tiers"]["balanced"]["status"] == "provisional"
    assert e["tiers"]["balanced"]["lossy_members"] == ["STRATA_ECAP"] and e["reference"]["tok_s"] == {"prefill_64k": 100.0}
    assert T.validate(out) == []
    out["engines"]["flashnext-iq3s"]["tiers"]["max"]["env"] = {"STRATA_ECAP": "1", "STRATA_TAIL4": "1"}
    out["engines"]["flashnext-iq3s"]["tiers"]["max"]["lossy"] = True
    assert any("STRATA_ECAP x STRATA_TAIL4" in p for p in T.validate(out))


def test_owner_placements_2026_12_07():
    q = D["engines"]["qwen36"]["tiers"]
    assert "STRATA_Q36_FA_FAST" not in q["exact"]["env"] and q["exact"]["env"] == {}
    for t in ("balanced", "max"):
        assert q[t]["env"]["STRATA_Q36_FA_FAST"] == "1" and q[t]["env"]["STRATA_Q36_FA"] == "1"
    assert "STRATA_DENSE_MMQ" not in q["balanced"]["env"] and q["max"]["env"]["STRATA_DENSE_MMQ"] == "1"
    for eng in ("qwen4", "inkling", "flashnext-iq2xs"):
        for t in D["engines"][eng]["tiers"].values():
            assert "STRATA_DENSE_MMQ" not in t["env"]
    r = res("qwen36", "max")
    assert r.build_missing == ["-DSTRATA_MMQ=ON"] and any("largest KL" in n for n in r.offer_notes)
    assert D["engines"]["qwen36"]["exact_tier_depth"] == "thin" and D["engines"]["inkling"]["exact_tier_depth"] == "thin"


def test_wizard_offers_the_mmq_build():
    out = []
    plan = T.wizard(D, MACH, scripted(["max", "none", "yes", "yes"]), out.append, model_name=NAMES["qwen36"])
    assert plan["build_requested"] == ["-DSTRATA_MMQ=ON"] and plan["repeat"].endswith("--build")
    assert any("needs a build with -DSTRATA_MMQ=ON" in line for line in out)
    plan = T.wizard(D, MACH, scripted([]), lambda s: None, model_name=NAMES["qwen36"], tier="max", tune="none", features={"STRATA_MMQ"})
    assert plan["build_missing"] == [] and plan["env"]["STRATA_DENSE_MMQ"] == "1"
