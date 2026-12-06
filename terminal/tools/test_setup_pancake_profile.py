"""`setup --profile stock|pancake-exact|pancake` (strata_control/pancake_profile.py): the tuned pancake settings.

* the default is `pancake-exact`, but only on the measured setup (HIP, one gfx1100 card, Flash-Next IQ2_XS); on every other setup
  the default is silent and the run config is the stock one, byte for byte; `--profile stock` is the stock config everywhere;
* `pancake-exact` / `pancake` add what configs/pancake/flashnext-iq2_xs-v0224-pancake[-exact]-hip.json has beyond the stock preset
  (the presets are the single source, so the setup result is compared with them);
* the presets are valid JSON, derive from the stock preset, and every STRATA_ name and engine option they use is known
  (settings register, engine argument parser).  Every outside effect is mocked: no GPU, nothing written outside a temp folder.

    python -m unittest tools.test_setup_pancake_profile
"""
from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402
from strata_control import pancake_profile as PP  # noqa: E402
from test_setup_unsloth import Base  # noqa: E402

PRESETS = REPO / "configs" / "pancake"
STOCK = json.loads((PRESETS / PP.STOCK_PRESET).read_text(encoding="utf-8"))
EXACT_ENV = {"STRATA_ADAPT_SWAPS_AUTO": "1", "STRATA_PROMPT_TAIL": "1", "STRATA_PROMPT_TAIL_W": "64", "STRATA_ADAPT_KMISS": "2,4"}
LOSSY_ENV = {"STRATA_VERIFY_ECAP": "0", "STRATA_VERIFY_ECAP_MIN_ROWS": "5"}
ADAPT = ["--adapt-every", "1", "--adapt-swaps", "32"]
CARD = [{"index": 0, "name": "AMD Radeon RX 7900 XT", "vram_gb": 20.0, "arch": "gfx1100", "driver": "amdgpu"}]
OTHER_CARD = [{"index": 0, "name": "AMD Radeon RX 7800 XT", "vram_gb": 16.0, "arch": "gfx1101", "driver": "amdgpu"}]
HERE = dict(arch="gfx1100", family="qwen", model="IQ2_XS")      # the measured setup, as setup_config passes it


def preset(name):
    return json.loads((PRESETS / PP.PRESETS[name]).read_text(encoding="utf-8"))


class Presets(unittest.TestCase):
    def test_exact_preset_is_stock_plus_exact_members(self):
        p = preset("pancake-exact")
        self.assertEqual(p["env"], {**STOCK["env"], **EXACT_ENV})
        self.assertEqual(p["args"], STOCK["args"] + ADAPT)
        self.assertNotIn("STRATA_VERIFY_ECAP", p["env"])
        self.assertNotIn("STRATA_GR_DOWN_PF", p["env"])

    def test_lossy_preset_adds_ecap(self):
        p = preset("pancake")
        self.assertEqual(p["env"], {**STOCK["env"], **LOSSY_ENV, **EXACT_ENV})
        self.assertEqual(p["args"], STOCK["args"] + ADAPT)
        self.assertIn("LOSSY", p["note"])

    def test_everything_else_is_stock(self):
        for name in ("pancake", "pancake-exact"):
            p = preset(name)
            for k in STOCK:
                if k not in ("args", "env"):
                    self.assertEqual(p[k], STOCK[k], (name, k))
            self.assertEqual(set(p) - set(STOCK), {"note"})
            self.assertEqual(p["lib_dirs"], [])        # no hard-coded ROCm root: the runner resolves it (tools/pancake/rocm_root.py), as the stock preset
            for flag, val in (("--spec", "4"), ("--spec-min-p", "0.5"), ("--kv", "int8"), ("--kv-resident", "32768")):
                self.assertEqual(p["args"][p["args"].index(flag) + 1], val)

    def test_env_names_are_registered(self):
        reg = {s["name"] for s in json.loads((ROOT / "data" / "settings-register.json").read_text(encoding="utf-8"))["settings"]}
        for name in PP.PRESETS:
            for k in preset(name)["env"]:
                self.assertIn(k, reg, k)
        self.assertEqual(PP.ENV_NAMES, set(EXACT_ENV) | set(LOSSY_ENV))
        self.assertEqual(PP.IQ3_ENV_NAMES, {"STRATA_RAM_KEEP_GIB", "STRATA_ADAPT_OVERLAP"})

    def test_engine_options_are_parsed_by_the_engine(self):
        src = (REPO / "engine" / "src" / "program" / "generate.cpp")
        if not src.is_file():
            self.skipTest("no engine source in this checkout")
        text = src.read_text(encoding="utf-8", errors="replace")
        for name in PP.PRESETS:
            for a in preset(name)["args"]:
                if a.startswith("--"):
                    self.assertIn(f'"{a}"', text, a)


class Apply(unittest.TestCase):
    def cfg(self):
        return {"exe": "x", "args": ["--spec", "4", "--kv", "int8"], "env": {"STRATA_HIPBLASLT_TUNING": "t"}, "backend": "hip"}

    def run_apply(self, profile, hip=True, cfg=None, **ctx):
        said, warned = [], []
        c = cfg if cfg is not None else self.cfg()
        PP.apply(c, profile, ROOT, hip=hip, say=said.append, warn=warned.append, **ctx)
        return c, said, warned

    def test_stock_changes_nothing(self):
        c, said, warned = self.run_apply("stock")
        self.assertEqual(c, self.cfg())
        self.assertEqual((said, warned), ([], []))
        c, said, warned = self.run_apply("stock", **HERE)           # also on the measured setup
        self.assertEqual(c, self.cfg())
        self.assertEqual((said, warned), ([], []))

    def test_default_is_pancake_exact_on_the_measured_setup(self):
        for profile in (None, ""):
            c, said, warned = self.run_apply(profile, **HERE)
            self.assertEqual(c["env"], {"STRATA_HIPBLASLT_TUNING": "t", **EXACT_ENV})
            self.assertEqual(c["args"], ["--spec", "4", "--kv", "int8", *ADAPT])
            self.assertEqual(warned, [])
            self.assertEqual(len(said), 1)
            self.assertTrue(said[0].startswith("profile pancake-exact (default): "), said[0])
            self.assertIn("--profile stock", said[0])
            self.assertIn("--profile pancake", said[0])
        self.assertNotIn("STRATA_VERIFY_ECAP", c["env"])            # the lossy cap stays opt-in
        explicit, _, _ = self.run_apply("pancake-exact", **HERE)
        self.assertEqual(c, explicit)                               # the default is the same config as the explicit name

    def test_default_is_silent_and_unchanged_elsewhere(self):
        for kw in ({}, dict(HERE, arch="gfx1101"), dict(HERE, arch="120"), dict(HERE, arch=None), dict(HERE, family="swift"),
                   dict(HERE, family="unsloth"), dict(HERE, model="Q2_0"), dict(HERE, model="IQ3_S"), dict(HERE, model=None),
                   dict(HERE, multi=[0, 1])):
            c, said, warned = self.run_apply(None, **kw)
            self.assertEqual(c, self.cfg(), kw)
            self.assertEqual((said, warned), ([], []), kw)
        c, said, warned = self.run_apply(None, hip=False, **HERE)    # not HIP: no warning for a default nobody asked for
        self.assertEqual(c, self.cfg())
        self.assertEqual((said, warned), ([], []))

    def test_exact(self):
        c, said, warned = self.run_apply("pancake-exact")
        self.assertEqual(c["env"], {"STRATA_HIPBLASLT_TUNING": "t", **EXACT_ENV})
        self.assertEqual(c["args"], ["--spec", "4", "--kv", "int8", *ADAPT])
        self.assertEqual(len(said), 1)
        self.assertTrue(said[0].startswith("profile pancake-exact:"))
        self.assertEqual(warned, [])

    def test_lossy_says_so(self):
        c, said, warned = self.run_apply("pancake")
        self.assertEqual(c["env"], {"STRATA_HIPBLASLT_TUNING": "t", **LOSSY_ENV, **EXACT_ENV})
        self.assertTrue(said[0].startswith("profile pancake:"))
        self.assertEqual(len(warned), 1)
        self.assertIn("lossy", warned[0])
        self.assertIn("+92%", warned[0])

    def test_an_existing_option_is_replaced_not_doubled(self):
        c, _, _ = self.run_apply("pancake-exact", cfg={"args": ["--adapt-swaps", "8", "--kv", "int8"], "env": {}})
        self.assertEqual(c["args"].count("--adapt-swaps"), 1)
        self.assertEqual(c["args"][c["args"].index("--adapt-swaps") + 1], "32")
        self.assertEqual(c["args"][c["args"].index("--kv") + 1], "int8")

    def test_not_hip_keeps_stock(self):
        for profile in ("pancake", "pancake-exact"):
            c, said, warned = self.run_apply(profile, hip=False)
            self.assertEqual(c, self.cfg())
            self.assertEqual(said, [])
            self.assertEqual(len(warned), 1)

    def test_missing_preset_keeps_stock(self):
        with mock.patch.object(PP, "preset_dir", lambda root: Path("/nonexistent/presets")):
            c, said, warned = self.run_apply("pancake")
        self.assertEqual(c, self.cfg())
        self.assertEqual(len(warned), 1)

    def test_unknown_name_keeps_stock(self):
        c, _, warned = self.run_apply("turbo")
        self.assertEqual(c, self.cfg())
        self.assertEqual(len(warned), 1)

    def test_the_default_is_pancake_exact_and_the_flag_choices(self):
        self.assertEqual(PP.DEFAULT, "pancake-exact")
        self.assertEqual(PP.STOCK, "stock")
        self.assertEqual(PP.PROFILES, ("stock", "pancake-exact", "pancake", "pancake-iq3", "pancake-iq3-ecap", "pancake-inkling-longctx", "pancake-q36"))   # the iq3 ones and the Inkling profile: explicit opt-in, never the default


class Setup(Base):
    """setup.main() on a gfx1100 card (HIP): the written run config for each profile."""

    def hip_main(self, argv):
        with mock.patch.object(setup, "get_prebuilt_hip", lambda *a, **k: self.t / "engine"), mock.patch.object(setup, "WIN", False), \
                mock.patch.object(setup, "build_engine_hip", lambda *a, **k: self.t / "engine"), \
                mock.patch.object(PP, "preset_dir", lambda root: PRESETS):
            return self.main(["--context", "8192", "--backend", "hip", *argv], amd=CARD, ram=63.7)

    def qwen_main(self, argv, amd=CARD, model="IQ2_XS"):
        """setup.main() for Qwen3.8-Flash-Next (family qwen) at `model`: the setup the presets were measured on (IQ2_XS)."""
        with mock.patch.object(setup, "get_prebuilt_hip", lambda *a, **k: self.t / "engine"), mock.patch.object(setup, "WIN", False),                 mock.patch.object(setup, "build_engine_hip", lambda *a, **k: self.t / "engine"),                 mock.patch.object(PP, "preset_dir", lambda root: PRESETS):
            code, out, _ = self.main(["--context", "8192", "--backend", "hip", *argv], amd=amd, ram=63.7, family=False, m=model)
        p = self.t / f"strata-{model.lower()}.json"
        return code, out, (json.loads(p.read_text()) if p.exists() else None)

    def qfresh(self, argv, **kw):
        self.tearDown(), self.setUp()
        code, out, cfg = self.qwen_main(argv, **kw)
        self.assertEqual(code, 0, out)
        self.assertIsNotNone(cfg, out)
        return out, json.loads(json.dumps(cfg).replace(json.dumps(str(self.t))[1:-1], "<T>"))

    def fresh(self, argv):
        """A run in a new temp folder; the config with the folder's name taken out, so two runs compare."""
        self.tearDown(), self.setUp()
        code, out, cfg = self.hip_main(argv)
        self.assertEqual(code, 0, out)
        return out, json.loads(json.dumps(cfg).replace(json.dumps(str(self.t))[1:-1], "<T>"))

    def test_stock_profile_has_no_pancake_settings(self):
        out, stock = self.qfresh(["--profile", "stock"])
        self.assertEqual(stock["backend"], "hip")
        self.assertFalse(PP.ENV_NAMES & set(stock.get("env") or {}))
        self.assertNotIn("--adapt-every", stock["args"])
        self.assertNotIn("profile ", out)

    def test_default_equals_pancake_exact_on_gfx1100(self):
        out, dflt = self.qfresh([])
        out2, exact = self.qfresh(["--profile", "pancake-exact"])
        _, stock = self.qfresh(["--profile", "stock"])
        self.assertEqual(dflt, exact)
        self.assertIn("profile pancake-exact (default):", out)
        self.assertNotIn("(default)", out2)
        self.assertEqual({k: v for k, v in dflt["env"].items() if k in PP.ENV_NAMES}, EXACT_ENV)
        self.assertNotIn("STRATA_VERIFY_ECAP", dflt["env"])
        self.assertEqual(dflt["args"], stock["args"] + ADAPT)

    def test_default_is_stock_on_another_amd_arch_and_another_model(self):
        _, stock = self.qfresh(["--profile", "stock"])
        out, other = self.qfresh([], amd=OTHER_CARD)             # gfx1101
        self.assertNotIn("profile ", out)
        self.assertFalse(PP.ENV_NAMES & set(other.get("env") or {}))
        self.assertNotIn("--adapt-every", other["args"])
        for model in ("Q2_0", "IQ3_XXS"):                       # another size of the same model
            out, c = self.qfresh([], model=model)
            self.assertNotIn("profile ", out)
            self.assertFalse(PP.ENV_NAMES & set(c.get("env") or {}), model)
            self.assertNotIn("--adapt-every", c["args"], model)
        self.tearDown(), self.setUp()                           # Unsloth's file on the same card (the Base default family)
        code, out, c = self.hip_main([])
        self.assertEqual(code, 0, out)
        self.assertNotIn("profile ", out)
        self.assertFalse(PP.ENV_NAMES & set(c.get("env") or {}))

    def test_exact_profile_in_the_written_config(self):
        _, base = self.fresh(["--profile", "stock"])
        out, cfg = self.fresh(["--profile", "pancake-exact"])
        self.assertIn("profile pancake-exact:", out)
        self.assertEqual({k: v for k, v in cfg["env"].items() if k in PP.ENV_NAMES}, EXACT_ENV)
        self.assertEqual(cfg["args"], base["args"] + ADAPT)
        self.assertEqual({k: v for k, v in cfg.items() if k not in ("env", "args", "args_written")},
                         {k: v for k, v in base.items() if k not in ("env", "args", "args_written")})

    def test_lossy_profile_in_the_written_config(self):
        code, out, cfg = self.hip_main(["--profile", "pancake"])
        self.assertEqual(code, 0, out)
        self.assertIn("profile pancake:", out)
        self.assertIn("lossy", out)
        self.assertEqual({k: v for k, v in cfg["env"].items() if k in PP.ENV_NAMES}, {**LOSSY_ENV, **EXACT_ENV})
        self.assertEqual(cfg["args"][-4:], ADAPT)

    def test_a_rerun_without_the_profile_goes_to_the_default_not_the_lossy_one(self):
        code, out, cfg = self.qwen_main(["--profile", "pancake"])
        self.assertEqual(code, 0, out)
        self.assertIn(("STRATA_VERIFY_ECAP", "0"), cfg["env"].items())
        code, out, cfg2 = self.qwen_main([])         # the same temp folder: the earlier config is there
        self.assertEqual(code, 0, out)
        self.assertEqual({k: v for k, v in cfg2["env"].items() if k in PP.ENV_NAMES}, EXACT_ENV)    # ECAP is gone again
        self.assertEqual(cfg2["args"].count("--adapt-every"), 1)

    def test_a_rerun_with_stock_goes_back_to_stock(self):
        code, out, cfg = self.qwen_main(["--profile", "pancake"])
        self.assertEqual(code, 0, out)
        code, out, cfg2 = self.qwen_main(["--profile", "stock"])
        self.assertEqual(code, 0, out)
        self.assertFalse(PP.ENV_NAMES & set(cfg2.get("env") or {}))
        self.assertNotIn("--adapt-every", cfg2["args"])

    def test_help_text_names_the_lossy_cap(self):
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["setup.py", "--help"]), redirect_stdout(buf), self.assertRaises(SystemExit):
            setup.main()
        text = re.sub(r"\s+", " ", buf.getvalue())
        self.assertIn("--profile {stock,pancake-exact,pancake,pancake-iq3,pancake-iq3-ecap,pancake-inkling-longctx,pancake-q36}", text)
        self.assertIn("pancake-iq3 is EXPERIMENTAL", text)
        self.assertIn("pancake-iq3-ecap", text)
        self.assertIn("pancake-inkling-longctx is opt-in only (never the default)", text)
        self.assertIn("NOT bit-exact", text)
        self.assertIn("pancake-q36 is opt-in only (never the default)", text)
        self.assertIn("long-context quality not yet gated", text)
        self.assertIn("LOSSY", text)
        self.assertIn("pancake-exact (default)", text)
        self.assertIn("stock (plain upstream setup)", text)


# pancake-iq3 = the EXACT arena arm (arena-overlap-exact of bench/specs/1123-v24-iq3s-arena-exact.json), pancake-iq3-ecap = the lossy arena arm
# (arena-keep2-overlap of specs 1121 / 1122): env without STRATA_DECODE_TIMING (the harness's timing diagnostic: not part of the profile),
# args as the spec's "args" object
IQ3_STACK_ENV = {"STRATA_ADAPT_SWAPS_AUTO": "1", "STRATA_PROMPT_TAIL": "1", "STRATA_PROMPT_TAIL_W": "64", "STRATA_ADAPT_KMISS": "2,4"}
IQ3_ARENA_ENV = {**IQ3_STACK_ENV, "STRATA_RAM_KEEP_GIB": "2", "STRATA_ADAPT_OVERLAP": "1"}
IQ3_ECAP_STACK_ENV = {**LOSSY_ENV, **IQ3_STACK_ENV}
IQ3_ECAP_ARENA_ENV = {**LOSSY_ENV, **IQ3_ARENA_ENV}
SPECS = REPO / "bench" / "specs"
IQ3_ARM_ARGS = {"--pack": "<STRATA_DATA>/packs/iq3_s",
                "--native": "<STRATA_DATA>/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
                "--ple-gguf": "<STRATA_DATA>/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf",
                "--adapt-every": "1", "--adapt-swaps": "32"}
IQ3_ARM_CONFIG = {"tokenizer": "<STRATA_DATA>/packs/iq3_s/tokenizer", "model_name": "qwen3.8-flash-next-iq3_s"}
IQ3_HERE = dict(arch="gfx1100", family="qwen", model="IQ3_S", ram=63.7)
IQ3_LINE = ("profile pancake-iq3 (experimental, 58 GB memory cap, needs >= 62 GB RAM; exact: output equals the exact stack, gates: token "
            "forcing class A, history task gate PASS; --profile stock to undo)")
IQ3_ECAP_LINE = "profile pancake-iq3-ecap (experimental, lossy, 58 GB memory cap, needs >= 62 GB RAM; --profile stock to undo)"


def opts(args):
    """{--flag: value} of an argument list (a flag without a value maps to "")."""
    out = {}
    for g in PP.split_args(args):
        out[g[0]] = " ".join(g[1:])
    return out


class Iq3Preset(unittest.TestCase):
    def test_preset_equals_the_harness_arm(self):
        p = preset("pancake-iq3")
        env = {k: v for k, v in p["env"].items() if k != "STRATA_HIPBLASLT_TUNING"}
        self.assertEqual(env, IQ3_ARENA_ENV)
        o = opts(p["args"])
        for k, v in IQ3_ARM_ARGS.items():
            self.assertEqual(o[k], v, k)
        for k, v in IQ3_ARM_CONFIG.items():
            self.assertEqual(p[k], v, k)
        self.assertIn("EXPERIMENTAL", p["note"])
        self.assertIn("58", p["note"])

    def spec_arm(self, spec, arm):
        f = SPECS / spec
        if not f.exists():
            self.skipTest(f"{spec} is not in this checkout")
        return json.loads(f.read_text(encoding="utf-8"))["arms"][arm]

    def test_exact_preset_equals_the_exact_arena_arm_of_specs_1121_1123(self):
        """1123 arena-overlap-exact is the arm that passed the gates; the profile has no lossy switch."""
        arm = self.spec_arm("1123-v24-iq3s-arena-exact.json", "arena-overlap-exact")
        p = preset("pancake-iq3")
        env = {k: v for k, v in p["env"].items() if k != "STRATA_HIPBLASLT_TUNING"}
        self.assertEqual(env, {k: v for k, v in arm["env"].items() if k != "STRATA_DECODE_TIMING"})
        self.assertEqual(opts(p["args"]) | {}, {**opts(p["args"]), **arm["args"]})
        for k, v in arm["config"].items():
            self.assertEqual(p[k], v, k)
        self.assertFalse({"STRATA_VERIFY_ECAP", "STRATA_VERIFY_ECAP_MIN_ROWS"} & set(p["env"]))
        self.assertIn("EXACT", p["note"])

    def test_ecap_preset_equals_the_lossy_arena_arm_of_specs_1121_1122(self):
        p = preset("pancake-iq3-ecap")
        self.assertEqual({k: v for k, v in p["env"].items() if k != "STRATA_HIPBLASLT_TUNING"}, IQ3_ECAP_ARENA_ENV)
        for spec in ("1121-v24-iq3s-arena.json", "1122-v24-iq3s-arena-confirm.json"):
            arm = self.spec_arm(spec, "arena-keep2-overlap")
            self.assertEqual({k: v for k, v in p["env"].items() if k != "STRATA_HIPBLASLT_TUNING"},
                             {k: v for k, v in arm["env"].items() if k != "STRATA_DECODE_TIMING"}, spec)
            for k, v in arm["args"].items():
                self.assertEqual(opts(p["args"])[k], v, (spec, k))
            for k, v in arm["config"].items():
                self.assertEqual(p[k], v, (spec, k))
        self.assertIn("LOSSY", p["note"])

    def test_ecap_preset_is_the_exact_preset_plus_the_lossy_pair(self):
        e, x = preset("pancake-iq3-ecap"), preset("pancake-iq3")
        self.assertEqual(e["env"], {**x["env"], **LOSSY_ENV})
        self.assertEqual({k: v for k, v in e.items() if k not in ("env", "note")}, {k: v for k, v in x.items() if k not in ("env", "note")})
        env, groups = PP.delta("pancake-iq3-ecap", ROOT)
        self.assertEqual(env, IQ3_ECAP_ARENA_ENV)
        self.assertEqual(groups, [["--adapt-every", "1"], ["--adapt-swaps", "32"]])

    def test_preset_is_the_stock_preset_with_the_iq3_pack(self):
        p = preset("pancake-iq3")
        for k in STOCK:
            if k not in ("args", "env", "tokenizer", "model_name", "log"):
                self.assertEqual(p[k], STOCK[k], k)
        so, po = opts(STOCK["args"]), opts(p["args"])
        for k in so:
            if k not in IQ3_ARM_ARGS:
                self.assertEqual(po[k], so[k], k)
        self.assertEqual(set(po) - set(so), {"--adapt-every", "--adapt-swaps"})
        self.assertEqual(p["log"], STOCK["log"].replace("iq2_xs", "iq3_s"))

    def test_delta_is_the_exact_stack_plus_the_arena_members(self):
        env, groups = PP.delta("pancake-iq3", ROOT)
        self.assertEqual(env, IQ3_ARENA_ENV)
        self.assertEqual(groups, [["--adapt-every", "1"], ["--adapt-swaps", "32"]])

    def test_the_default_never_picks_it(self):
        self.assertEqual(PP.DEFAULT, "pancake-exact")
        self.assertFalse(PP.applies(hip=True, multi=None, **{k: IQ3_HERE[k] for k in ("arch", "family", "model")}))   # IQ3_S: the default is silent
        self.assertEqual(PP.scope_cap({}), None)
        self.assertEqual(PP.scope_cap({"env": EXACT_ENV, "model_name": "qwen3.8-flash-next-iq3_s"}), None)
        self.assertEqual(PP.scope_cap({"env": IQ3_ARENA_ENV, "model_name": "qwen3.8-flash-next-iq3_s"}), "58G")
        self.assertEqual(PP.scope_cap({"env": IQ3_ARENA_ENV, "model_name": "qwen3.8-flash-next-iq2_xs"}), None)
        self.assertEqual(PP.scope_cap({"env": IQ3_ECAP_ARENA_ENV, "model_name": "qwen3.8-flash-next-iq3_s"}), "58G")
        self.assertNotIn("pancake-iq3-ecap", (PP.DEFAULT, PP.STOCK))


class Iq3Apply(unittest.TestCase):
    def cfg(self, args=None):
        return {"exe": "x", "args": list(args or ["--spec", "4", "--kv", "int8"]), "env": {"STRATA_HIPBLASLT_TUNING": "t"}, "backend": "hip"}

    def run_apply(self, profile="pancake-iq3", hip=True, cfg=None, **ctx):
        said, warned = [], []
        c = cfg if cfg is not None else self.cfg()
        PP.apply(c, profile, ROOT, hip=hip, say=said.append, warn=warned.append, **ctx)
        return c, said, warned

    def test_applies_on_gfx1100_iq3_s(self):
        with mock.patch.object(PP.shutil, "which", lambda n: "/usr/bin/systemd-run"):
            c, said, warned = self.run_apply(**IQ3_HERE)
        self.assertEqual(c["env"], {"STRATA_HIPBLASLT_TUNING": "t", **IQ3_ARENA_ENV})
        self.assertEqual(c["args"], ["--spec", "4", "--kv", "int8", *ADAPT])
        self.assertEqual(said[0], IQ3_LINE)
        self.assertEqual(len(said), 3, said)            # the one line, the settings, the scope
        self.assertIn("MemoryMax=58G", said[2])
        self.assertIn("MemorySwapMax=0", said[2])
        self.assertEqual(warned, [])                    # exact: no lossy warning
        self.assertFalse({"STRATA_VERIFY_ECAP", "STRATA_VERIFY_ECAP_MIN_ROWS"} & set(c["env"]))
        self.assertEqual(PP.scope_cap({**c, "model_name": "qwen3.8-flash-next-iq3_s"}), "58G")

    def test_ecap_variant_applies_with_the_lossy_pair_and_the_warning(self):
        with mock.patch.object(PP.shutil, "which", lambda n: "/usr/bin/systemd-run"):
            c, said, warned = self.run_apply("pancake-iq3-ecap", **IQ3_HERE)
        self.assertEqual(c["env"], {"STRATA_HIPBLASLT_TUNING": "t", **IQ3_ECAP_ARENA_ENV})
        self.assertEqual(c["args"], ["--spec", "4", "--kv", "int8", *ADAPT])
        self.assertEqual(said[0], IQ3_ECAP_LINE)
        self.assertEqual(len(said), 3, said)
        self.assertIn("MemoryMax=58G", said[2])
        self.assertEqual(len(warned), 1)
        self.assertIn("LOSSY", warned[0])
        self.assertIn("197/300", warned[0])
        self.assertEqual(PP.scope_cap({**c, "model_name": "qwen3.8-flash-next-iq3_s"}), "58G")

    def test_no_systemd_run_prints_the_command_and_warns(self):
        with mock.patch.object(PP.shutil, "which", lambda n: None):
            c, said, warned = self.run_apply(**IQ3_HERE)
        self.assertEqual(len(warned), 1)
        self.assertIn("systemd-run was not found", warned[0])
        self.assertIn("systemd-run --user --scope -q -p MemoryMax=58G -p MemorySwapMax=0 --", warned[0])
        with mock.patch.object(PP.shutil, "which", lambda n: None):
            c, said, warned = self.run_apply("pancake-iq3-ecap", **IQ3_HERE)
        self.assertEqual(len(warned), 2)                # the missing scope and the lossy cap

    def test_inert_elsewhere_keeps_stock(self):
        for profile in ("pancake-iq3", "pancake-iq3-ecap"):
            for kw in (dict(IQ3_HERE, arch="gfx1101"), dict(IQ3_HERE, arch=None), dict(IQ3_HERE, model="IQ2_XS"), dict(IQ3_HERE, model="IQ3_XXS"),
                       dict(IQ3_HERE, family="swift"), dict(IQ3_HERE, multi=[0, 1]), dict(IQ3_HERE, linux=False)):
                c, said, warned = self.run_apply(profile, **kw)
                self.assertEqual(c, self.cfg(), kw)
                self.assertEqual(said, [], kw)
                self.assertEqual(len(warned), 1, kw)         # an explicit request elsewhere is told once, nothing is written
                self.assertIn(f"--profile {profile}:", warned[0])
            c, said, warned = self.run_apply(profile, hip=False, **IQ3_HERE)        # NVIDIA / not HIP
            self.assertEqual((c, said, len(warned)), (self.cfg(), [], 1))

    def test_other_profiles_and_the_default_are_silent_on_iq3_s(self):
        for profile in (None, "", "stock"):
            c, said, warned = self.run_apply(profile, **IQ3_HERE)
            self.assertEqual((c, said, warned), (self.cfg(), [], []), profile)

    def test_low_ram_falls_back_to_the_plain_stack(self):
        for ram in (31.0, 61.9, None, 0):
            c, said, warned = self.run_apply(**dict(IQ3_HERE, ram=ram))
            self.assertEqual(c["env"], {"STRATA_HIPBLASLT_TUNING": "t", **IQ3_STACK_ENV}, ram)
            self.assertNotIn("STRATA_VERIFY_ECAP", c["env"])
            self.assertNotIn("STRATA_RAM_KEEP_GIB", c["env"])
            self.assertNotIn("STRATA_ADAPT_OVERLAP", c["env"])
            self.assertIsNone(PP.scope_cap({**c, "model_name": "qwen3.8-flash-next-iq3_s"}), ram)       # no cap, no scope script
            self.assertNotEqual(said[0], IQ3_LINE)
            self.assertIn("plain stack", said[0])
            self.assertTrue(any("falling back to the plain IQ3_S stack" in w for w in warned), warned)
        c, _, _ = self.run_apply(**dict(IQ3_HERE, ram=62.0))             # the boundary: 62 GB is enough
        self.assertIn("STRATA_RAM_KEEP_GIB", c["env"])

    def test_ecap_low_ram_falls_back_to_the_plain_stack_with_the_lossy_pair(self):
        for ram in (31.0, 61.9, None, 0):
            c, said, warned = self.run_apply("pancake-iq3-ecap", **dict(IQ3_HERE, ram=ram))
            self.assertEqual(c["env"], {"STRATA_HIPBLASLT_TUNING": "t", **IQ3_ECAP_STACK_ENV}, ram)
            self.assertNotIn("STRATA_RAM_KEEP_GIB", c["env"])
            self.assertIsNone(PP.scope_cap({**c, "model_name": "qwen3.8-flash-next-iq3_s"}), ram)
            self.assertIn("plain stack", said[0])
            self.assertTrue(any("falling back to the plain IQ3_S stack" in w for w in warned), warned)
            self.assertTrue(any("LOSSY" in w for w in warned), warned)

    def test_a_low_ram_mode_in_the_config_falls_back(self):
        c, said, warned = self.run_apply(cfg=self.cfg(["--resident-experts"]), **IQ3_HERE)
        self.assertNotIn("STRATA_RAM_KEEP_GIB", c["env"])
        self.assertIn("low-RAM mode", " ".join(warned))


scope_cap = PP.scope_cap        # the real one, before a test spies on it


class Iq3Setup(Setup):
    """setup.main() on the gfx1100 card with the IQ3_S pack."""

    def spy(self, cfg):
        cap = scope_cap(cfg)
        self.caps.append(cap)
        return cap

    def iq3(self, argv, ram=63.7, amd=CARD, model="IQ3_S"):
        self.tearDown(), self.setUp()
        self.caps = []
        with mock.patch.object(setup, "get_prebuilt_hip", lambda *a, **k: self.t / "engine"), mock.patch.object(setup, "WIN", False), \
                mock.patch.object(setup, "build_engine_hip", lambda *a, **k: self.t / "engine"), \
                mock.patch.object(PP, "preset_dir", lambda root: PRESETS), mock.patch.object(PP.shutil, "which", lambda n: "/usr/bin/systemd-run"),                 mock.patch.object(PP, "scope_cap", self.spy):
            code, out, _ = self.main(["--context", "8192", "--backend", "hip", *argv], amd=amd, ram=ram, family=False, m=model)
        p = self.t / f"strata-{model.lower()}.json"
        cfg = json.loads(json.dumps(json.loads(p.read_text())).replace(json.dumps(str(self.t))[1:-1], "<T>")) if p.exists() else None
        return code, out, cfg, self.caps[-1] if self.caps else None

    def test_the_written_config_is_the_harness_arm(self):
        code, out, stock, sh_stock = self.iq3(["--profile", "stock"])
        self.assertEqual(code, 0, out)
        code, out, cfg, sh = self.iq3(["--profile", "pancake-iq3"])
        self.assertEqual(code, 0, out)
        self.assertIn(IQ3_LINE, out)
        self.assertEqual({k: v for k, v in cfg["env"].items() if k in PP.ENV_NAMES | PP.IQ3_ENV_NAMES}, IQ3_ARENA_ENV)
        self.assertEqual(cfg["args"], stock["args"] + ADAPT)
        so, co = opts(stock["args"]), opts(cfg["args"])
        self.assertEqual({k: co[k] for k in ("--adapt-every", "--adapt-swaps")}, {"--adapt-every": "1", "--adapt-swaps": "32"})
        self.assertEqual({k: v for k, v in cfg.items() if k not in ("env", "args", "args_written")},
                         {k: v for k, v in stock.items() if k not in ("env", "args", "args_written")})
        self.assertTrue(cfg["tokenizer"].replace("\\", "/").endswith("/packs/iq3_s/tokenizer"))
        self.assertEqual(cfg["model_name"], IQ3_ARM_CONFIG["model_name"])
        for k in ("--pack", "--native", "--ple-gguf"):                     # the pack the arm names, by suffix (the data dir differs)
            self.assertEqual(co[k], so[k])
            self.assertTrue(co[k].replace("\\", "/").endswith(IQ3_ARM_ARGS[k].split("<STRATA_DATA>")[1].replace("packs/", "packs/")), co[k])
        self.assertIsNone(sh_stock)             # no cap asked of the run script
        self.assertEqual(sh, "58G")             # the capped run script is asked for
        self.assertEqual(self.caps[-1], "58G")
        self.assertFalse({"STRATA_VERIFY_ECAP", "STRATA_VERIFY_ECAP_MIN_ROWS"} & set(cfg["env"]))

    def test_the_ecap_variant_written_config_is_the_exact_one_plus_the_lossy_pair(self):
        code, out, exact, _ = self.iq3(["--profile", "pancake-iq3"])
        self.assertEqual(code, 0, out)
        code, out, cfg, sh = self.iq3(["--profile", "pancake-iq3-ecap"])
        self.assertEqual(code, 0, out)
        self.assertIn(IQ3_ECAP_LINE, out)
        self.assertEqual({k: v for k, v in cfg["env"].items() if k in PP.ENV_NAMES | PP.IQ3_ENV_NAMES}, IQ3_ECAP_ARENA_ENV)
        self.assertEqual({k: v for k, v in cfg.items() if k != "env"}, {k: v for k, v in exact.items() if k != "env"})
        self.assertEqual(sh, "58G")
        code, out, cfg, sh = self.iq3(["--profile", "pancake-iq3-ecap"], ram=48.0)
        self.assertEqual({k: v for k, v in cfg["env"].items() if k in PP.ENV_NAMES | PP.IQ3_ENV_NAMES}, IQ3_ECAP_STACK_ENV)
        self.assertIsNone(sh)

    def test_low_ram_setup_has_no_arena_and_no_cap(self):
        code, out, cfg, sh = self.iq3(["--profile", "pancake-iq3"], ram=48.0)
        self.assertEqual(code, 0, out)
        self.assertNotIn(IQ3_LINE, out)
        self.assertIn("plain IQ3_S stack", out)
        self.assertEqual({k: v for k, v in cfg["env"].items() if k in PP.ENV_NAMES | PP.IQ3_ENV_NAMES}, IQ3_STACK_ENV)
        self.assertIsNone(sh)

    def test_inert_elsewhere_the_config_is_stock(self):
        _, _, stock_xs, sh_xs = self.iq3(["--profile", "stock"], model="IQ2_XS")
        for profile, line in (("pancake-iq3", IQ3_LINE), ("pancake-iq3-ecap", IQ3_ECAP_LINE)):
            for kw in (dict(model="IQ2_XS"), dict(amd=OTHER_CARD), dict(model="IQ3_XXS")):
                code, out, cfg, sh = self.iq3(["--profile", profile], **kw)
                self.assertEqual(code, 0, out)
                self.assertNotIn(line, out)
                self.assertFalse((PP.ENV_NAMES | PP.IQ3_ENV_NAMES) & set(cfg.get("env") or {}), kw)
                self.assertNotIn("--adapt-every", cfg["args"], kw)
                self.assertIsNone(sh, kw)

    def test_no_profile_on_iq3_s_is_the_stock_setup(self):
        _, out, stock, sh_stock = self.iq3(["--profile", "stock"])
        _, out2, dflt, sh2 = self.iq3([])
        self.assertEqual(stock["args"], dflt["args"])
        self.assertEqual(stock.get("env"), dflt.get("env"))
        self.assertEqual((sh_stock, sh2), (None, None))
        self.assertNotIn("profile ", out2)

    def test_a_rerun_without_the_profile_takes_the_arena_entries_out(self):
        for profile in ("pancake-iq3", "pancake-iq3-ecap"):
            self.rerun_with_stock(profile)

    def rerun_with_stock(self, profile):
        code, out, cfg, _ = self.iq3(["--profile", profile])
        self.assertIn("STRATA_RAM_KEEP_GIB", cfg["env"])
        self.assertEqual("STRATA_VERIFY_ECAP" in cfg["env"], profile.endswith("ecap"))
        with mock.patch.object(setup, "get_prebuilt_hip", lambda *a, **k: self.t / "engine"), mock.patch.object(setup, "WIN", False), \
                mock.patch.object(setup, "build_engine_hip", lambda *a, **k: self.t / "engine"), mock.patch.object(PP, "preset_dir", lambda root: PRESETS):
            code, out, _ = self.main(["--context", "8192", "--backend", "hip", "--profile", "stock"], amd=CARD, ram=63.7, family=False, m="IQ3_S")
        self.assertEqual(code, 0, out)
        cfg2 = json.loads((self.t / "strata-iq3_s.json").read_text())
        self.assertFalse((PP.ENV_NAMES | PP.IQ3_ENV_NAMES) & set(cfg2.get("env") or {}))
        self.assertNotIn("--adapt-every", cfg2["args"])

    def test_the_capped_run_script(self):
        """The real write_run_script: a cap makes the scope script, no cap is the script setup always wrote."""
        with mock.patch.object(setup, "home", lambda: self.t), mock.patch.object(setup, "WIN", False), mock.patch.object(setup, "ROOT", self.t):
            plain = setup.write_run_script("IQ3_S", self.t / "strata-iq3_s.json", 8080, True).read_text()
            capped = setup.write_capped_run_script("IQ3_S", self.t / "strata-iq3_s.json", 8080, True, "58G").read_text()
        self.assertNotIn("systemd-run", plain)
        self.assertTrue(plain.startswith("#!/bin/sh\ncd "))
        self.assertTrue(capped.startswith("#!/bin/sh\n# profile pancake-iq3 (experimental)"))
        self.assertIn("exec systemd-run --user --scope -q -p MemoryMax=58G -p MemorySwapMax=0 -- ", capped)
        self.assertIn("command -v systemd-run", capped)
        self.assertIn("PANCAKE_IQ3_NOCAP", capped)
        self.assertEqual(capped.count("server.py"), 2)                      # the scope start and the explicit-override start


class InklingLongctx(unittest.TestCase):
    """--profile pancake-inkling-longctx: exactly three Inkling switches, explicit only, gfx1100..gfx1103 HIP."""

    def run_apply(self, cfg=None, hip=True, arch="gfx1100", multi=False):
        said, warned = [], []
        c = PP.apply_inkling(cfg if cfg is not None else {"args": ["--ctx", "8192"]}, hip=hip, say=said.append, warn=warned.append, arch=arch, multi=multi)
        return c, said, warned

    def test_exactly_the_three_switches(self):
        self.assertEqual(PP.INK_ENV, {"STRATA_INK_GQA_SHARED": "1", "STRATA_INK_DEC_SPLITS": "16", "STRATA_INK_DEC_FUSE": "31"})
        c, said, warned = self.run_apply()
        self.assertEqual(c["env"], PP.INK_ENV)
        self.assertEqual(c["args"], ["--ctx", "8192"])                   # nothing else changes
        self.assertEqual(set(c), {"args", "env"})
        self.assertIn("NOT bit-exact", warned[0])
        self.assertIn("+12.5% at 64K", warned[0])

    def test_keeps_other_env_and_works_on_gfx1101(self):
        c, _, _ = self.run_apply({"env": {"X": "1"}}, arch="gfx1101")
        self.assertEqual(c["env"], {"X": "1", **PP.INK_ENV})

    def test_not_applicable_leaves_config_alone(self):
        for kw in ({"hip": False}, {"arch": "gfx1151"}, {"arch": "gfx1201"}, {"arch": None}, {"multi": True}):
            c, said, warned = self.run_apply({"args": ["a"]}, **kw)
            self.assertEqual(c, {"args": ["a"]}, kw)
            self.assertEqual(len(warned), 1, kw)
            self.assertFalse(said)

    def test_never_the_default_and_ignored_by_the_qwen_path(self):
        for kw in (dict(), HERE):
            c = {"args": ["a"]}
            PP.apply(c, None, ROOT, hip=True, say=lambda m: None, warn=lambda m: None, **kw)
            self.assertNotIn("STRATA_INK_GQA_SHARED", c.get("env") or {})
        warned = []
        c = {"args": ["a"]}
        PP.apply(c, PP.INK, ROOT, hip=True, say=lambda m: None, warn=warned.append, **HERE)
        self.assertEqual(c, {"args": ["a"]})
        self.assertIn("Inkling-2-Mini only", warned[0])

    def test_every_name_is_in_the_settings_register(self):
        reg = json.loads((ROOT / "data" / "settings-register.json").read_text(encoding="utf-8"))
        names = {e["name"] for e in (reg if isinstance(reg, list) else reg.get("settings", reg.get("entries", [])))}
        for k in PP.INK_ENV:
            self.assertIn(k, names)

    def test_rerun_without_the_profile_removes_its_own_values_only(self):
        old = {"env": {**PP.INK_ENV, "STRATA_INK_DEC_SPLITS": "8", "STRATA_INK_DEC_FUSE": "31"}}
        self.assertEqual(PP.drop_inkling_env(old["env"]), {"STRATA_INK_GQA_SHARED", "STRATA_INK_DEC_FUSE"})   # DEC_SPLITS=8 was set by hand
        cfg = {"model_name": "inkling-2-mini-q4", "args": []}
        setup.carry_over(old, cfg)
        self.assertEqual(cfg.get("env"), {"STRATA_INK_DEC_SPLITS": "8"})
        cfg2 = {"model_name": "qwen3.8-flash-next-iq2_xs", "args": []}      # another model: carried over as any hand-set env
        setup.carry_over({"env": dict(PP.INK_ENV)}, cfg2)
        self.assertEqual(cfg2.get("env"), PP.INK_ENV)

    def test_description_is_honest(self):
        for w in ("NOT bit-exact", "+3% at 32K", "+12.5% at 64K", "+14% at 118K", "KL"):
            self.assertIn(w, PP.INK_DESCRIPTION)
class Q36Profile(unittest.TestCase):
    """--profile pancake-q36: exactly `--kv fp16`, explicit only, the q36 engine families on one HIP gfx1100 card."""

    def run_kv(self, kv=None, hip=True, arch="gfx1100", family="qwen36", multi=False):
        said, warned = [], []
        r = PP.apply_q36_kv(kv, hip=hip, say=said.append, warn=warned.append, arch=arch, family=family, multi=multi)
        return r, said, warned

    def test_fp16_and_nothing_else(self):
        self.assertEqual(PP.Q36, "pancake-q36")
        self.assertEqual(PP.Q36_KV, "fp16")
        for fam in ("qwen36", "ornith"):
            r, said, warned = self.run_kv(family=fam)
            self.assertEqual(r, "fp16")
            self.assertIn("--kv fp16", said[0])
            self.assertEqual(len(warned), 1)
            self.assertIn("one repeat", warned[0])
            self.assertIn("long-context quality", warned[0])

    def test_an_explicit_kv_is_never_overridden(self):
        for kv in ("fp32", "fp8", "fp4", "fp16"):
            r, said, warned = self.run_kv(kv)
            self.assertEqual(r, kv)
            self.assertFalse(warned)

    def test_not_applicable_keeps_the_default(self):
        for kw in ({"hip": False}, {"arch": "gfx1101"}, {"arch": "gfx1201"}, {"arch": None}, {"multi": True}, {"family": "qwen"}, {"family": None}):
            r, said, warned = self.run_kv(**kw)
            self.assertIsNone(r, kw)
            self.assertEqual(len(warned), 1, kw)
            self.assertFalse(said)

    def test_never_the_default_and_not_a_flash_next_profile(self):
        for kw in (dict(), HERE):
            c = {"args": ["a"]}
            PP.apply(c, None, ROOT, hip=True, say=lambda m: None, warn=lambda m: None, **kw)
            self.assertNotIn("--kv", c["args"])
        warned = []
        c = {"args": ["a"], "env": {"X": "1"}}
        PP.apply(c, PP.Q36, ROOT, hip=True, say=lambda m: None, warn=warned.append, **HERE)
        self.assertEqual(c, {"args": ["a"], "env": {"X": "1"}})
        self.assertIn("q36 engine path", warned[0])

    def test_no_env_entry_and_no_preset(self):
        self.assertNotIn(PP.Q36, PP.PRESETS)                       # the profile is one engine option, not a preset delta
        self.assertFalse(any("KV" in n for n in PP.ENV_NAMES))

    def test_description_is_honest(self):
        for w in ("opt-in", "--kv fp16", "+36%", "one repeat", "NOT yet gated", "Q6_K_XL and Ornith not measured"):
            self.assertIn(w, PP.Q36_DESCRIPTION if w != "one repeat" else PP.Q36_NOTE)

    def test_the_engine_has_the_width_the_profile_names(self):
        src = (REPO / "engine" / "src" / "qwen35" / "q36_engine.cu").read_text(encoding="utf-8")
        self.assertIn('v == "fp16"', src)                           # q36's --kv parser accepts exactly the word the profile writes

    def test_install_own_path_calls_it(self):
        src = (ROOT / "setup.py").read_text(encoding="utf-8")
        i = src.index("def install_own_path(")
        self.assertIn("pancake_profile.apply_q36_kv(", src[i:i + 40000])


if __name__ == "__main__":
    unittest.main()
