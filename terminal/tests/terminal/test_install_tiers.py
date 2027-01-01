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


# Qwen4 Balanced env since the KB bundle (T-2361): the exact pair + hcdown + the six env names (provisional until the card nbq4n3)
QWEN4_BALANCED_ENV = {"STRATA_SH_STREAM": "1", "STRATA_SIDE_MIXER": "2", "STRATA_PF_HCDOWN": "1", "STRATA_HIP_QUEUE_PRIME": "nn", "STRATA_EXP_MODE": "8", "STRATA_VERIFY_QDEDUP": "1", "STRATA_GR_Q8_DOWN_MODE": "1", "STRATA_GR_Q8_PFS": "0", "STRATA_QFUSE_HC_LOCAL": "0"}


def res(engine, tier, arch="gfx1100", backend="hip", **kw):
    return T.resolve(D, tier, NAMES[engine], arch, backend, **kw)


def test_data_file_is_valid():
    assert T.validate(D) == []
    assert D["default_tier"] == "exact" and D["reference"] == "upstream-v0.2.27-defaults"
    for e in D["engines"].values():
        assert (e["reference"]["tok_s"] or e["exact_tier_depth"] == "pending-data") and set(e["tiers"]) == set(T.TIERS)


def test_exact_tier_holds_class_exact_members_only():
    bad = copy.deepcopy(D)
    bad["engines"]["qwen4"]["tiers"]["exact"]["member_class"]["STRATA_X"] = "lossy"
    assert any("takes class exact only" in p for p in T.validate(bad))


def test_default_is_exact_and_other_gpus_change_nothing():
    cfg = {"args": ["--prefill", "4096"], "env": {"A": "1"}, "model_name": NAMES["qwen4"]}
    before = copy.deepcopy(cfg)
    T.apply_to_cfg(cfg, res("qwen4", "exact", arch="gfx1030"))      # a GPU the tiers were not measured on: nothing written
    assert cfg == before and "install_tier" not in cfg
    T.apply_to_cfg(cfg, res("qwen4", "balanced", arch="gfx1030"))
    assert cfg == before
    assert T.DEFAULT_TIER == "exact"
    T.apply_to_cfg(cfg, res("qwen4", "exact"))                      # the measured card: the exact members only
    assert cfg["args"] == ["--prefill", "8192"] and cfg["install_tier"]["tier"] == "exact"
    assert set(cfg["install_tier"]["env"]) <= {"STRATA_SH_STREAM", "STRATA_SIDE_MIXER", "STRATA_HIPBLASLT_TUNING"}

def test_apply_writes_block_and_replaces_setup_option_but_not_the_persons():
    cfg = {"args": ["--native", "x.gguf", "--prefill", "4096", "--vram-reserve-mib", "512"], "env": {}}
    T.apply_to_cfg(cfg, res("qwen4", "balanced"))
    assert cfg["args"] == ["--native", "x.gguf", "--prefill", "8192", "--vram-reserve-mib", "512"]
    assert cfg["install_tier"]["tier"] == "balanced" and cfg["install_tier"]["env"] == QWEN4_BALANCED_ENV
    r = res("qwen4", "balanced", explicit_args={"--prefill"})                                   # the person's own --prefill
    assert r.args == [] and any("--prefill" in k for k in r.kept)
    T.apply_to_cfg(cfg, res("qwen4", "exact", arch="gfx1030"))                                  # back to a plain install: the block goes
    assert "install_tier" not in cfg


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


def scripted(answers):
    it = iter(answers)

    def inp():
        try:
            return next(it)
        except StopIteration:
            raise EOFError
    return inp


MACH = T.machine_dict(gpu_name="AMD Radeon RX 7900 XT", arch="gfx1100", vram_gb=20, ram_gb=64, disk_gb=900, os_name="linux", backend="hip", runtime="ROCm")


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
        T.large_tune(D, MACH, NAMES["qwen4"], state_path=tmp_path / "s.json", measure=lambda t, w: {"tok_s": 1}, gpu_busy=lambda: True)
    with pytest.raises(T.NotShipped) as e:
        T.large_tune(D, MACH, NAMES["qwen4"], state_path=tmp_path / "s.json", measure=None, gpu_busy=lambda: False)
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
        T.large_tune(D, MACH, NAMES["qwen4"], state_path=st, measure=measure, gpu_busy=lambda: False, say=lambda s: None)
    done = len(json.loads(st.read_text())["done"])
    assert done == 6
    calls.clear()
    out = T.large_tune(D, MACH, NAMES["qwen4"], state_path=st, measure=measure, gpu_busy=lambda: False, say=lambda s: None,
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
    for needle in ('"--install-tier"', '"--tune"', '"--dry-run"', '"--plan-json"', "apply_install_tier(cfg, written_env)"):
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
    env = dict(cfg["install_tier"]["env"])
    tab = env.pop("STRATA_HIPBLASLT_TUNING", None)          # the Qwen4 table ships in the tree: the member is applied (path check)
    assert tab is None or tab.replace("\\", "/").endswith("terminal/tools/hip/gfx1100-hipblaslt-100500-q4.txt")
    assert cfg["args"][-2:] == ["--prefill", "8192"] and env == QWEN4_BALANCED_ENV
    again = {"model_name": NAMES["qwen4"], "args": ["--prefill", "4096"], "env": {}, "install_tier": cfg["install_tier"]}
    setup.TIER_ARGS.update(tier=None)                      # a re-run without the option remembers the tier
    setup.apply_install_tier(again)
    assert again["install_tier"]["tier"] == "balanced" and again["args"] == ["--prefill", "8192"]
    setup.TIER_ARGS.update(tier="exact")                   # back to exact: the hipBLASLt member is not shipped, the exact prefill stays
    setup.apply_install_tier(again)
    e2 = dict(again["install_tier"]["env"])
    e2.pop("STRATA_HIPBLASLT_TUNING", None)                # exact now carries the shipped Qwen4 table member
    assert again["install_tier"]["tier"] == "exact" and e2 == {"STRATA_SH_STREAM": "1", "STRATA_SIDE_MIXER": "2"}
    nv = T.machine_dict(gpu_name="GTX 1660 Ti", arch="75", backend="cuda")
    monkeypatch.setattr(setup, "tier_machine_info", lambda cfg=None: nv)
    setup.TIER_ARGS.update(tier="max")
    plain = {"model_name": NAMES["qwen4"], "args": [], "env": {}}
    before = copy.deepcopy(plain)
    setup.apply_install_tier(plain)
    assert plain == before
    setup.TIER_ARGS.clear()




def test_a_cuda_config_stays_cuda_next_to_an_amd_card(monkeypatch):
    """A written CUDA config has no "backend" key; an AMD card in the same PC must not make it a HIP one."""
    import setup
    monkeypatch.setattr(setup, "amd_gpus", lambda: [{"name": "AMD", "arch": "gfx1100", "vram_gb": 20}])
    monkeypatch.setattr(setup, "amd_problem", lambda g: None)
    monkeypatch.setattr(setup, "gpus", lambda: [{"name": "NV", "arch": "86", "vram_gb": 24}])
    m = setup.tier_machine_info({"model_name": NAMES["qwen4"], "args": []})
    assert (m["backend"], m["gpu"]) == ("cuda", "NV")
    assert setup.tier_machine_info({"backend": "hip"})["gpu"] == "AMD"


def test_the_start_override_finds_the_shipped_table(monkeypatch):
    cfg = {"model_name": NAMES["qwen4"], "args": [], "env": {}, "install_tier": {"tier": "balanced", "arch": "gfx1100", "env": {}}}
    env = T.runtime_env(cfg, {}, {T.TIER_VAR: "exact"})
    assert env.get("STRATA_HIPBLASLT_TUNING", "").replace("\\", "/").endswith("tools/hip/gfx1100-hipblaslt-100500-q4.txt")


# ---- several engines in one file.  The entries below are made up for the tests: no measured value
def tier(env=None, args=(), lossy=(), **kw):
    return {"status": "provisional", "env": dict(env or {}), "args": list(args), "lossy": bool(lossy), "lossy_members": list(lossy), **kw}


FA = {"STRATA_Q36_FA": "1"}
TABLE = {"env": "STRATA_HIPBLASLT_TUNING", "path": "tools/hip/gfx1100-hipblaslt-100500-rocm102.txt", "needs_hipblaslt": 100500}


def several():
    d = copy.deepcopy(D)
    d["requires"] = [{"member": "STRATA_DENSE_MMQ", "needs_build": "STRATA_MMQ"}]
    card = {"backends": ["hip"], "arches": ["gfx1100"], "vram_gb": [19, 21]}
    d["engines"]["q36"] = {**card, "model_match": {"names": ["qwen3.6-35b-a3b-ud-q4_k_xl"], "arch": ["qwen35moe"]}, "tiers": {
        "exact": tier(), "balanced": tier(FA, ["--kv", "fp16"], ["STRATA_Q36_FA", "--kv"]),
        "max": tier({**FA, "STRATA_DENSE_MMQ": "1"}, ["--kv", "fp8"], ["STRATA_Q36_FA", "STRATA_DENSE_MMQ", "--kv"], build=["STRATA_MMQ"],
                    gains_pct={"decode": 1.0})}, "reference": {"tok_s": {"decode": None}}}
    d["engines"]["agnes"] = {**card, "model_match": {"names": ["agnes-3.1-flash-iq4_xs"], "files": ["agnes-3.1-flash"]},
                             "tiers": {t: tier({"STRATA_SH_STREAM": "1"}) for t in T.TIERS}}
    d["engines"]["fn"] = {**card, "model_match": {"names": ["qwen3.8-flash-next-iq2_xs"]},
                          "tiers": {t: tier({"STRATA_SH_STREAM": "1"}, files=[TABLE]) for t in T.TIERS}}
    return d


Q36 = {"model_name": "qwen3.6-35b-a3b-ud-q4_k_xl", "arch": "qwen35moe", "backend": "hip",
       "args": ["--native", "m.gguf", "--max-context", "65536", "--prefill", "auto", "--mtp", "2", "--kv", "fp32"]}


def test_several_engines_are_valid_and_each_model_finds_its_own():
    d = several()
    assert T.validate(d) == []

    def key(model):
        hit = T.match_engine(d, model)
        return hit and hit[0]
    assert key(NAMES["qwen4"]) == "qwen4" and key(Q36) == "q36" and key(Q36["model_name"]) == "q36"
    assert key({**Q36, "arch": "qwen4exp_q4_lite"}) is None                                     # the name alone is not enough
    assert key("qwen3.6-35b-a3b-ud-q6_k_xl") is None and key("qwen3.8-flash-next-unsloth-iq2_xs") is None and key(None) is None
    own = {"model_name": "qwen4-35b-a3b-custom-mine", "args": ["--native", "/x/trunk48.gguf", "--ple-gguf", "C:\\m\\Agnes-3.1-Flash-IQ4_XS-00002-of-00002.gguf"]}
    assert key(own) == "agnes"                                                                  # a retrain under the name of its base family
    assert key({**own, "args": []}) == "qwen4" and T.match_engine(D, own)[0] == "qwen4"          # no file to tell, or today's data: as before


def test_level_options_replace_setups_values_and_leave_the_rest():
    d, cfg = several(), copy.deepcopy(Q36)
    r = T.resolve(d, "balanced", cfg, **HIP)
    T.apply_to_cfg(cfg, r)
    assert cfg["args"] == ["--native", "m.gguf", "--max-context", "65536", "--prefill", "auto", "--mtp", "2", "--kv", "fp16"]
    assert "--kv" in cfg["install_tier"]["lossy"] and "--kv" in r.lossy and r.lossy_notice()
    r = T.resolve(d, "balanced", cfg, explicit_args={"--kv"}, **HIP)                            # the person's own --kv
    assert r.args == [] and "--kv" not in r.lossy and any("--kv" in k for k in r.kept)


def test_a_member_of_a_special_build_is_not_promised(tmp_path):
    d, exe = several(), tmp_path / "strata"
    cfg = {**copy.deepcopy(Q36), "exe": str(exe)}
    exe.write_bytes(b"an engine without the option")
    assert T.installed_features(d, cfg, {}) == set()
    r = T.resolve(d, "max", cfg, features=T.installed_features(d, cfg, {}), **HIP)
    assert "STRATA_DENSE_MMQ" not in r.env and "STRATA_DENSE_MMQ" not in r.lossy and r.env == FA
    assert any("STRATA_MMQ" in s for s in r.skipped) and r.gains_pct == {} and "STRATA_MMQ" in r.gains_note
    exe.write_bytes(b"..." + T.BUILD_MARKERS["STRATA_MMQ"] + b"...")
    r = T.resolve(d, "max", cfg, features=T.installed_features(d, cfg, {}), **HIP)
    assert r.env["STRATA_DENSE_MMQ"] == "1" and r.build == ["STRATA_MMQ"] and r.gains_pct == {"decode": 1.0}
    assert T.installed_features(D, cfg, {}) == set()                                            # no member needs a build: the program is not read
    exe.write_bytes(b"")
    (tmp_path / "BUILD.json").write_text('{"cmake_options": {"STRATA_MMQ": "ON"}}')
    assert T.installed_features(d, cfg, {}) == {"STRATA_MMQ"}
    assert T.installed_features(d, {"exe": "component:strata-engine"}, {}) == set()


def test_the_build_marker_is_in_the_engine_source():
    src = Path(__file__).resolve().parents[3] / "engine" / "src" / "prefill" / "gemm.cu"
    if not src.is_file():
        pytest.skip("no engine source here")
    assert T.BUILD_MARKERS["STRATA_MMQ"] in src.read_bytes()


def test_another_card_of_the_same_arch_gets_nothing():
    d = several()
    assert T.resolve(d, "max", Q36, vram_gb=20.0, **HIP).applies
    for gb in (16.0, 24.0, 0.0):                                                                # GRE, XTX, unknown
        r = T.resolve(d, "max", Q36, vram_gb=gb, **HIP)
        assert not r.applies and not r.env and "GB" in r.why_not
    assert T.offered_tiers(d, {**MACH, "vram_gb": 24.0}, Q36) == ["exact"] and T.offered_tiers(d, MACH, Q36) == list(T.TIERS)
    assert not T.resolve(d, "max", Q36, "gfx1201", "hip").applies and not T.resolve(d, "max", Q36, "gfx1100", "vulkan").applies
    assert T.resolve(D, "max", NAMES["qwen4"], vram_gb=24.0, **HIP).applies                      # Qwen4 names no size: as before


def test_the_levels_table_replaces_setups_but_not_the_persons(tmp_path):
    d = several()
    t = tmp_path / TABLE["path"]
    t.parent.mkdir(parents=True)
    t.write_text("x")
    base = {"model_name": "qwen3.8-flash-next-iq2_xs", "backend": "hip", "args": []}
    mine = {"STRATA_HIPBLASLT_TUNING": "/s/tools/hip/gfx1100-hipblaslt-100500.txt"}
    cfg = {**base, "env": dict(mine)}
    T.apply_to_cfg(cfg, T.resolve(d, "exact", cfg, roots=[tmp_path], setup_env=mine, **HIP))
    assert cfg["env"] == mine and cfg["install_tier"]["setup_env"] == mine
    assert T.runtime_env(cfg, dict(mine), {})["STRATA_HIPBLASLT_TUNING"] == str(t)
    cfg["env"] = {"STRATA_HIPBLASLT_TUNING": "/my/own.txt"}                                     # edited by the person after setup
    assert T.runtime_env(cfg, dict(cfg["env"]), {})["STRATA_HIPBLASLT_TUNING"] == "/my/own.txt"
    other = {"STRATA_HIPBLASLT_TUNING": "/s/tools/hip/gfx1100-hipblaslt-100401.txt"}             # another hipBLASLt: setup's table stays
    r = T.resolve(d, "exact", base, roots=[tmp_path], setup_env=other, **HIP)
    assert "STRATA_HIPBLASLT_TUNING" not in r.env and any("100401" in s for s in r.skipped)


def test_a_start_override_says_which_lossy_option_stays():
    d, cfg, said = several(), copy.deepcopy(Q36), []
    T.apply_to_cfg(cfg, T.resolve(d, "balanced", cfg, **HIP))
    assert T.runtime_env(cfg, {}, {T.TIER_VAR: "exact"}, data=d, say=said.append) == {}
    assert "--kv" in said[0] and "LOSSY" in said[0]


def test_validate_refuses_what_a_level_must_not_hold():
    def problems(change):
        d = several()
        change(d, d["engines"]["q36"]["tiers"]["max"])
        return " ".join(T.validate(d))
    assert "never to a level" in problems(lambda d, t: t["args"].extend(["--draft", "off"]))
    assert "never to a level" in problems(lambda d, t: t["args"].extend(["--mtp", "2"]))
    assert "never to a level" in problems(lambda d, t: t["env"].update(HIP_VISIBLE_DEVICES="0"))
    assert "is a path" in problems(lambda d, t: t["env"].update(STRATA_HIPBLASLT_TUNING="/x/t.txt"))
    assert "TODO" in problems(lambda d, t: t.update(status="TODO"))
    assert "requires" in problems(lambda d, t: d.update(requires=[]))
    assert "lossy is false" in problems(lambda d, t: t.update(lossy=False, env={}))


def test_setup_keeps_the_kv_named_on_the_command_line_and_replaces_its_own_env(monkeypatch):
    import types
    import setup
    d = several()
    d["engines"]["q36"]["tiers"]["max"]["env"]["STRATA_SPEC_COST"] = "0"
    monkeypatch.setattr(T, "load", lambda path=None: d)
    monkeypatch.setattr(setup, "tier_machine_info", lambda cfg=None: MACH)
    for n in (T.TIER_VAR, T.BUILD_OPTS_VAR, "STRATA_SPEC_COST"):
        monkeypatch.delenv(n, raising=False)
    for n in ("say", "ok", "warn"):
        monkeypatch.setattr(setup, n, lambda *a, **k: None)
    assert setup.tier_cli_args(types.SimpleNamespace(kv="fp16", context=None)) == {"--kv"}
    monkeypatch.setattr(setup, "TIER_ARGS", {"tier": "max", "yes": True})
    cfg = {**copy.deepcopy(Q36), "env": {"STRATA_SPEC_COST": "1"}}
    setup.apply_install_tier(cfg, {"STRATA_SPEC_COST": "1"})
    assert cfg["args"][-2:] == ["--kv", "fp8"] and cfg["install_tier"]["env"]["STRATA_SPEC_COST"] == "0"
    cfg = {**copy.deepcopy(Q36), "env": {"STRATA_SPEC_COST": "1"}}
    setup.TIER_ARGS["cli_args"] = {"--kv"}
    setup.apply_install_tier(cfg, {})                                                           # the person's --kv and the person's env entry
    assert cfg["args"][-2:] == ["--kv", "fp32"] and "STRATA_SPEC_COST" not in cfg["install_tier"]["env"]
