"""The Q2_0 profiles `pancake-q20` (STRATA_VERIFY_ECAP=1, tier balanced) and `pancake-q20-max` (STRATA_VERIFY_ECAP=0 + MIN_ROWS 5, tier max):
strata_control/pancake_profile.py, configs/pancake/flashnext-q2_0-v0227-pancake-q20*-hip.json, terminal/data/install-tiers.json (engine
flashnext-q20).  Host tests: no GPU, no engine, nothing written outside memory."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from strata_control import install_tiers as T  # noqa: E402
from strata_control import pancake_profile as PP  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]            # the terminal folder (setup.py's ROOT)
D = T.load()
Q20 = D["engines"]["flashnext-q20"]
HERE = dict(hip=True, arch="gfx1100", family="qwen", model="Q2_0", multi=False)
BAL = {"STRATA_VERIFY_ECAP": "1"}
MAX = {"STRATA_VERIFY_ECAP": "0", "STRATA_VERIFY_ECAP_MIN_ROWS": "5"}


def run(profile, cfg=None, **kw):
    said, warned = [], []
    c = cfg if cfg is not None else {"args": ["--spec", "4"], "env": {"STRATA_HIPBLASLT_TUNING": "t"}}
    ctx = {**HERE, **kw}
    PP.apply(c, profile, ROOT, say=said.append, warn=warned.append, **ctx)
    return c, said, warned


def test_profiles_are_registered_and_never_the_default():
    assert PP.Q20 in PP.PROFILES and PP.Q20_MAX in PP.PROFILES and PP.DEFAULT == "pancake-exact"
    assert PP.Q20_PROFILES == ("pancake-q20", "pancake-q20-max")
    c, said, warned = run(None)                         # no profile on the Q2_0 pack: silent and unchanged
    assert c == {"args": ["--spec", "4"], "env": {"STRATA_HIPBLASLT_TUNING": "t"}} and said == [] and warned == []


def test_delta_is_the_members_only():
    assert PP.delta("pancake-q20", ROOT) == (BAL, [])
    assert PP.delta("pancake-q20-max", ROOT) == (MAX, [])
    assert set(BAL) | set(MAX) <= PP.ENV_NAMES            # setup-owned: a re-run without the profile takes them out
    reg = {s["name"] for s in json.loads((ROOT / "data" / "settings-register.json").read_text(encoding="utf-8"))["settings"]}
    assert set(MAX) <= reg


def test_applies_on_q2_0_gfx1100_hip():
    for prof, env in (("pancake-q20", BAL), ("pancake-q20-max", MAX)):
        c, said, warned = run(prof)
        assert c["env"] == {"STRATA_HIPBLASLT_TUNING": "t", **env} and c["args"] == ["--spec", "4"]
        assert len(said) == 1 and said[0].startswith(f"profile {prof} (opt-in, LOSSY)")
        assert len(warned) == 1 and warned[0].startswith("lossy:") and "T-2171" in warned[0]
        assert PP.applies_q20(**HERE)


def test_inert_everywhere_else():
    for kw in (dict(model="IQ2_XS"), dict(model="IQ3_S"), dict(model="IQ3_XXS"), dict(model=None), dict(family="swift"), dict(family="unsloth"),
               dict(family="qwen4"), dict(arch="gfx1101"), dict(arch="gfx1030"), dict(arch="120"), dict(arch=None), dict(multi=[0, 1])):
        for prof in PP.Q20_PROFILES:
            c, said, warned = run(prof, **kw)
            assert c == {"args": ["--spec", "4"], "env": {"STRATA_HIPBLASLT_TUNING": "t"}}, (prof, kw)
            assert said == [] and len(warned) == 1, (prof, kw)
        assert not PP.applies_q20(**{**HERE, **kw})
    for prof in PP.Q20_PROFILES:                                  # not HIP: one warning, stock config
        c, said, warned = run(prof, hip=False)
        assert c["env"] == {"STRATA_HIPBLASLT_TUNING": "t"} and said == [] and len(warned) == 1
    for prof in ("pancake-exact", "pancake"):                     # the other profiles never touch a Q2_0 install by default
        c, _, _ = run(None, model="Q2_0")
        assert "STRATA_VERIFY_ECAP" not in c["env"]


def test_the_two_caps_are_exclusive():
    c, _, _ = run("pancake-q20-max")
    c, _, _ = run("pancake-q20", cfg=c)                           # the other cap's entries (at its own values) go out
    assert c["env"] == {"STRATA_HIPBLASLT_TUNING": "t", **BAL}
    c, _, _ = run("pancake-q20-max", cfg=c)
    assert c["env"] == {"STRATA_HIPBLASLT_TUNING": "t", **MAX}
    c, _, _ = run("pancake-q20", cfg={"env": {**MAX, "STRATA_VERIFY_ECAP_MIN_ROWS": "9"}, "args": []})   # a MIN_ROWS the person set by hand stays
    assert c["env"] == {"STRATA_VERIFY_ECAP": "1", "STRATA_VERIFY_ECAP_MIN_ROWS": "9"}
    assert set(BAL) & set(MAX) == {"STRATA_VERIFY_ECAP"}          # one switch, two values


def test_an_explicit_ecap_wins():
    for prof in PP.Q20_PROFILES:
        cfg = {"args": [], "env": {"STRATA_VERIFY_ECAP": "3"}}
        said, warned = [], []
        PP.apply(cfg, prof, ROOT, say=said.append, warn=warned.append, explicit_env={"STRATA_VERIFY_ECAP"}, **HERE)
        assert cfg["env"] == {"STRATA_VERIFY_ECAP": "3"} and said == [] and "set explicitly" in warned[0]


def test_tier_data_and_profile_table_agree():
    for tier, prof in (("balanced", "pancake-q20"), ("max", "pancake-q20-max")):
        t = Q20["tiers"][tier]
        assert t["profile"] == prof and t["lossy"] is True and t["lossy_members"] == ["STRATA_VERIFY_ECAP"]
        assert t["env"] == {} and t["profile_members"] == PP.delta(prof, ROOT)[0]        # the tier names exactly what the profile writes
        assert prof in PP.PROFILES and "profile_pending_note" not in t and "pending_members" not in t
        assert t["status"] in D["status_words"] and t["evidence"] and all(e["ledger"] for e in t["evidence"])
        assert t["gains_pct"].keys() == {"edit"}                                           # edit-style prompts only
    assert "profile" not in Q20["tiers"]["exact"] and Q20["tiers"]["exact"]["lossy_members"] == []
    assert Q20["model_match"]["prefix"] == "qwen3.8-flash-next-q2_0" and Q20["arches"] == ["gfx1100"] and Q20["backends"] == ["hip"]
    assert T.validate(D) == []
    for prof in PP.Q20_PROFILES:                                  # the preset says what it is
        note = json.loads((ROOT.parent / "configs" / "pancake" / PP.PRESETS[prof]).read_text(encoding="utf-8"))["note"]
        assert "LOSSY" in note and "Q2_0" in note and "not re-run" in note


def test_tier_to_profile_wiring_end_to_end():
    for tier, env in (("balanced", BAL), ("max", MAX)):
        r = T.resolve(D, tier, Q20["plan_model_name"], "gfx1100", "hip")
        cfg = {"args": [], "env": {}}
        T.apply_to_cfg(cfg, r)
        PP.apply(cfg, r.profile, ROOT, **HERE)
        assert cfg["env"] == env and cfg["install_tier"]["profile"] == r.profile and cfg["install_tier"]["lossy"] == ["STRATA_VERIFY_ECAP"]
    r = T.resolve(D, "exact", Q20["plan_model_name"], "gfx1100", "hip")
    cfg = {"args": [], "env": {}}
    T.apply_to_cfg(cfg, r)
    assert cfg["env"] == {} and "profile" in cfg["install_tier"] and cfg["install_tier"]["profile"] is None
