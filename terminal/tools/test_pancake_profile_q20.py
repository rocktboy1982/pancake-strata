"""The EXPERIMENTAL Q2_0 profile skeleton (strata_control/pancake_profile_q20.py): `pancake-q20` (exact) and `pancake-q20-ecap` (lossy, separate).

What it pins:
* the two presets are the Q2_0 pack (type-42 experts, pack/model names) on the stock preset's shape; the exact one adds the spec 1300 `q20-exact`
  members and NOTHING arena-specific (no STRATA_RAM_KEEP_GIB, no STRATA_ADAPT_OVERLAP: the arena is the engine default for this pack); the ecap one
  is the exact one plus STRATA_VERIFY_ECAP=0 / MIN_ROWS 5 only; both notes say experimental / not measured; the ecap note says LOSSY and gated;
* every env name is in the settings register and every `--option` is parsed by the engine;
* the skeleton changes nothing in setup: strata_control/pancake_profile.py does not know the Q2_0 names (PROFILES, PRESETS, the default), so a Q2_0
  install keeps the stock config;
* applies_q20 is true for HIP / Linux / gfx1100 / one card / qwen / Q2_0 only; apply_q20 writes the delta there, and one warning + the config
  unchanged elsewhere; the lossy name warns; an unknown name warns.

    python -m unittest tools.test_pancake_profile_q20
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
from strata_control import pancake_profile as PP  # noqa: E402
from strata_control import pancake_profile_q20 as Q  # noqa: E402

PRESETS = REPO / "configs" / "pancake"
STOCK = json.loads((PRESETS / PP.STOCK_PRESET).read_text(encoding="utf-8"))
EXACT_ENV = {"STRATA_ADAPT_SWAPS_AUTO": "1", "STRATA_PROMPT_TAIL": "1", "STRATA_PROMPT_TAIL_W": "64", "STRATA_ADAPT_KMISS": "2,4"}
LOSSY_ENV = {"STRATA_VERIFY_ECAP": "0", "STRATA_VERIFY_ECAP_MIN_ROWS": "5"}
ADAPT = ["--adapt-every", "1", "--adapt-swaps", "32"]
HERE = dict(arch="gfx1100", family="qwen", model="Q2_0")


def preset(name):
    return json.loads((PRESETS / Q.Q20_PRESETS[name]).read_text(encoding="utf-8"))


class Presets(unittest.TestCase):
    def test_q2_0_pack_on_the_stock_shape(self):
        for name in Q.Q20_PROFILES:
            p = preset(name)
            a = p["args"]
            self.assertEqual(a[a.index("--pack") + 1], "<STRATA_DATA>/packs/q2_0")
            self.assertIn("Q2_0-00001-of-00002.gguf", a[a.index("--native") + 1])
            self.assertIn("Q2_0-00002-of-00002.gguf", a[a.index("--ple-gguf") + 1])
            self.assertEqual(p["model_name"], "qwen3.8-flash-next-q2_0")
            self.assertEqual(p["tokenizer"], "<STRATA_DATA>/packs/q2_0/tokenizer")
            self.assertEqual(p["log"], "<REPO>/terminal/strata-q2_0.log")
            for flag, val in (("--spec", "4"), ("--spec-min-p", "0.5"), ("--kv", "int8"), ("--kv-resident", "32768")):
                self.assertEqual(a[a.index(flag) + 1], val)
            self.assertNotIn("iq2_xs", json.dumps(p).lower().replace("arena regime like iq2_xs", ""))
            for k in STOCK:
                if k not in ("args", "env", "note", "model_name", "tokenizer", "log"):
                    self.assertEqual(p[k], STOCK[k], (name, k))

    def test_exact_members_and_no_arena_variable(self):
        p = preset(Q.Q20)
        self.assertEqual(p["env"], {**STOCK["env"], **EXACT_ENV})
        self.assertEqual(p["args"][-4:], ADAPT)
        for k in ("STRATA_RAM_KEEP_GIB", "STRATA_ADAPT_OVERLAP", "STRATA_VERIFY_ECAP", "STRATA_VERIFY_ECAP_MIN_ROWS", "STRATA_RESIDENT_HEADROOM_GIB"):
            self.assertNotIn(k, p["env"], k)
        for o in ("--resident-experts", "--mmap-experts", "--ssd-experts", "--resident-budget-gib", "--ram-keep-gib", "--conversation-spill-mib"):
            self.assertNotIn(o, p["args"], o)

    def test_ecap_is_exact_plus_the_cap_only(self):
        e, c = preset(Q.Q20), preset(Q.Q20_ECAP)
        self.assertEqual(c["env"], {**e["env"], **LOSSY_ENV})
        self.assertEqual(c["args"], e["args"])
        self.assertIn("LOSSY", c["note"])
        self.assertIn("gate", c["note"])
        self.assertNotIn("LOSSY", e["note"].replace("ECAP is OFF", ""))   # the exact note never calls itself lossy

    def test_notes_say_experimental_and_unmeasured(self):
        for name in Q.Q20_PROFILES:
            n = preset(name)["note"]
            self.assertIn("EXPERIMENTAL", n)
            self.assertIn("NOT applied by setup", n)
        self.assertIn("NOT MEASURED", preset(Q.Q20)["note"])

    def test_env_names_are_registered_and_options_parsed(self):
        reg = {s["name"] for s in json.loads((ROOT / "data" / "settings-register.json").read_text(encoding="utf-8"))["settings"]}
        for name in Q.Q20_PROFILES:
            for k in preset(name)["env"]:
                self.assertIn(k, reg, k)
        src = REPO / "engine" / "src" / "program" / "generate.cpp"
        if src.is_file():
            text = src.read_text(encoding="utf-8", errors="replace")
            for name in Q.Q20_PROFILES:
                for a in preset(name)["args"]:
                    if a.startswith("--"):
                        self.assertIn(f'"{a}"', text, a)


class NotWired(unittest.TestCase):
    def test_setup_modules_do_not_know_the_q2_0_profiles(self):
        for name in Q.Q20_PROFILES:
            self.assertNotIn(name, PP.PROFILES)
            self.assertNotIn(name, PP.PRESETS)
        self.assertEqual(PP.DEFAULT, "pancake-exact")
        self.assertFalse(PP.applies(hip=True, **HERE))        # the implicit default does not apply to Q2_0

    def test_the_stock_config_is_untouched_by_the_default(self):
        cfg = {"args": ["--spec", "4"], "env": {"A": "1"}}
        before = json.loads(json.dumps(cfg))
        PP.apply(cfg, None, ROOT, hip=True, say=lambda s: None, warn=lambda s: None, **HERE)
        self.assertEqual(cfg, before)


class Apply(unittest.TestCase):
    def cfg(self):
        return {"exe": "x", "args": ["--spec", "4", "--kv", "int8"], "env": {"STRATA_HIPBLASLT_TUNING": "t"}, "backend": "hip"}

    def run_apply(self, profile, hip=True, **ctx):
        said, warned = [], []
        c = self.cfg()
        Q.apply_q20(c, profile, ROOT, hip=hip, say=said.append, warn=warned.append, **ctx)
        return c, said, warned

    def test_applies_only_on_the_designed_setup(self):
        self.assertTrue(Q.applies_q20(hip=True, **HERE))
        self.assertTrue(Q.applies_q20(hip=True, arch="gfx1100:sramecc+:xnack-", family="qwen", model="q2_0"))
        for kw in (dict(HERE, arch="gfx1101"), dict(HERE, arch=None), dict(HERE, family="swift"), dict(HERE, model="IQ2_XS"),
                   dict(HERE, model="IQ3_S"), dict(HERE, model=None), dict(HERE, multi=[0, 1]), dict(HERE, linux=False)):
            self.assertFalse(Q.applies_q20(hip=True, **kw), kw)
        self.assertFalse(Q.applies_q20(hip=False, **HERE))

    def test_exact_writes_the_delta(self):
        c, said, warned = self.run_apply(Q.Q20, **HERE)
        self.assertEqual(c["env"], {"STRATA_HIPBLASLT_TUNING": "t", **EXACT_ENV})
        self.assertEqual(c["args"], ["--spec", "4", "--kv", "int8", *ADAPT])
        self.assertEqual(warned, [])
        self.assertTrue(said[0].startswith("profile pancake-q20 (EXPERIMENTAL"), said[0])

    def test_ecap_writes_the_cap_and_warns(self):
        c, said, warned = self.run_apply(Q.Q20_ECAP, **HERE)
        self.assertEqual(c["env"], {"STRATA_HIPBLASLT_TUNING": "t", **LOSSY_ENV, **EXACT_ENV})
        self.assertEqual(len(warned), 1)
        self.assertIn("LOSSY", warned[0])

    def test_an_option_the_config_has_is_replaced_not_doubled(self):
        said, warned = [], []
        c = {"args": ["--adapt-every", "8", "--adapt-swaps", "4", "--spec", "4"], "env": {}}
        Q.apply_q20(c, Q.Q20, ROOT, hip=True, say=said.append, warn=warned.append, **HERE)
        self.assertEqual(c["args"].count("--adapt-every"), 1)
        self.assertEqual(c["args"][c["args"].index("--adapt-every") + 1], "1")
        self.assertEqual(c["args"][c["args"].index("--adapt-swaps") + 1], "32")

    def test_elsewhere_one_warning_and_unchanged(self):
        for kw in ({}, dict(HERE, model="IQ2_XS"), dict(HERE, arch="gfx1101"), dict(HERE, multi=[0, 1])):
            c, said, warned = self.run_apply(Q.Q20, **kw)
            self.assertEqual(c, self.cfg(), kw)
            self.assertEqual((said, len(warned)), ([], 1), kw)
        c, said, warned = self.run_apply(Q.Q20, hip=False, **HERE)
        self.assertEqual((c, said, len(warned)), (self.cfg(), [], 1))

    def test_unknown_name_warns(self):
        c, said, warned = self.run_apply("pancake-q21", **HERE)
        self.assertEqual((c, said, len(warned)), (self.cfg(), [], 1))


if __name__ == "__main__":
    unittest.main()
