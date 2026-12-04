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
            self.assertEqual(p["lib_dirs"], ["/opt/rocm/core-10.0/lib"])        # ROCm core-10.0, as the stock preset
            for flag, val in (("--spec", "4"), ("--spec-min-p", "0.5"), ("--kv", "int8"), ("--kv-resident", "32768")):
                self.assertEqual(p["args"][p["args"].index(flag) + 1], val)

    def test_env_names_are_registered(self):
        reg = {s["name"] for s in json.loads((ROOT / "data" / "settings-register.json").read_text(encoding="utf-8"))["settings"]}
        for name in PP.PRESETS:
            for k in preset(name)["env"]:
                self.assertIn(k, reg, k)
        self.assertEqual(PP.ENV_NAMES, set(EXACT_ENV) | set(LOSSY_ENV))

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
        self.assertEqual(PP.PROFILES, ("stock", "pancake-exact", "pancake", "pancake-q36"))      # pancake-q36: explicit opt-in, never the default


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
        self.assertIn("--profile {stock,pancake-exact,pancake,pancake-q36}", text)
        self.assertIn("pancake-q36 is opt-in only (never the default)", text)
        self.assertIn("long-context quality not yet gated", text)
        self.assertIn("LOSSY", text)
        self.assertIn("pancake-exact (default)", text)
        self.assertIn("stock (plain upstream setup)", text)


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
