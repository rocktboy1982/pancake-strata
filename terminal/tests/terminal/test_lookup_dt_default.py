"""The lookup-window + DROP_TAIL default of one card (qwen4_family.LOOKUP_DT_*, serve/qwen4_kind.lookup_dt_plan / with_lookup_dt_env).

A Qwen4 UD-IQ4_XS start on the program `strata` (HIP, every card a gfx1100, the draft layer on, an engine that has it) gets `--lookup-max-t 16 --lookup-sizes 10,12,16` in its arguments and
STRATA_MTP_DROP_TAIL=1 + STRATA_MTP_MIN_CUM_P=0.3 in the engine's environment.  Every other card, backend, quant and a start with the draft layer off is byte-identical; a value of the person's
(flag, config env, environment) or STRATA_LOOKUP_DT_DEFAULT=0 leaves everything alone.

    python -I -m pytest tests/terminal/test_lookup_dt_default.py
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import engine_component as EC  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402
from serve import qwen4_kind as K  # noqa: E402
from serve import server as S  # noqa: E402

EXE = "C:/engine/shapes/q4_lite/strata.exe"
BASE = ["--native", "C:/m/trunk40.gguf", "--native-dense-gguf", "C:/m/trunk40.gguf", "--ple-gguf", "C:/m/shard2.gguf", "--spec", "2", "--max-context", "32768"]
FLAGS = list(F.LOOKUP_DT_ARGS)
NEW_ENGINE = "0.1.79"


class LookupDtDefault(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.mtp = Path(self._td.name) / "mtp-rt-1207"          # the GGUF builds' drafter: a runtime folder that holds dense.bin
        self.mtp.mkdir()
        (self.mtp / "dense.bin").write_bytes(b"m")
        clean = {k: v for k, v in os.environ.items() if k not in (*F.LOOKUP_DT_OWN_ENV, F.LOOKUP_DT_OFF_ENV)}
        for p in (mock.patch.dict(os.environ, clean, clear=True),
                  mock.patch.object(EC, "hip_archs_present", return_value=["gfx1100"]),
                  mock.patch.object(F, "installed_engine_version", return_value=NEW_ENGINE),
                  mock.patch.object(K, "probe", return_value={"arch": "x", "images": "1", "mtp": "1"})):
            p.start()
            self.addCleanup(p.stop)

    def cfg(self, **kw):
        base = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-ud-iq4_xs", "backend": "hip", "drafting": "off",
                "args": list(BASE), F.MTP_CONFIG_KEY: str(self.mtp), F.MTP_MODE_KEY: "auto", F.MTP_SPEC_CONFIG_KEY: 3}
        base.update(kw)
        return base

    def start(self, cfg=None, announce=False):
        cfg = cfg or self.cfg()
        args = K.extra_args(cfg, list(cfg["args"]), EXE, announce=announce)
        return args, K.with_lookup_dt_env(cfg, dict(os.environ, **{str(k): str(v) for k, v in (cfg.get("env") or {}).items()}))

    def assert_untouched(self, cfg=None, why=""):
        args, env = self.start(cfg)
        for flag in F.LOOKUP_DT_OWN_FLAGS:
            self.assertNotIn(flag, args, why)
        for name in F.LOOKUP_DT_ENV:
            self.assertNotIn(name, env, why)

    # ---- the card it is for ----
    def test_a_gfx1100_start_with_the_drafter_gets_the_flags_and_the_env(self):
        args, env = self.start()
        self.assertEqual(args[args.index("--lookup-max-t"):args.index("--lookup-max-t") + 4], FLAGS)
        self.assertIn("--mtp", args)
        self.assertEqual({k: env[k] for k in F.LOOKUP_DT_ENV}, {"STRATA_MTP_DROP_TAIL": "1", "STRATA_MTP_MIN_CUM_P": "0.3"})

    def test_the_arguments_are_the_old_ones_plus_the_four_words(self):
        with mock.patch.object(F, "installed_engine_version", return_value="0.1.78"):
            old, _ = self.start()
        new, _ = self.start()
        self.assertEqual(new, old + FLAGS)

    def test_k_3_and_k_4_are_taken_and_another_k_is_not(self):
        for k in (3, 4):
            args, _ = self.start(self.cfg(**{F.MTP_SPEC_CONFIG_KEY: k}))
            self.assertIn("--lookup-sizes", args, k)
        self.assertIn("--lookup-sizes", self.start(self.cfg(**{F.MTP_SPEC_CONFIG_KEY: None}))[0])      # no key: the default K
        for k in (2, 5, 8):
            self.assert_untouched(self.cfg(**{F.MTP_SPEC_CONFIG_KEY: k}), k)

    def test_the_start_says_one_honest_line(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.start(announce=True)
        lines = [l for l in out.getvalue().splitlines() if "lookup" in l]
        self.assertEqual(len(lines), 1)
        for word in ("--lookup-max-t 16", "10,12,16", "STRATA_MTP_DROP_TAIL=1", "0.3", "RX 7900 XT", "edit decode +17 to +28 % in two runs", "short about -1 %", "prompt speed unchanged", "opt out: STRATA_LOOKUP_DT_DEFAULT=0"):
            self.assertIn(word, lines[0])

    def test_child_env_carries_the_pair(self):
        cfg = self.cfg()
        env = S.child_env(cfg)
        self.assertEqual((env.get("STRATA_MTP_DROP_TAIL"), env.get("STRATA_MTP_MIN_CUM_P")), ("1", "0.3"))
        cfg_other = self.cfg(model_name="qwen4-35b-a3b-ud-q4_k_xl")
        self.assertNotIn("STRATA_MTP_DROP_TAIL", S.child_env(cfg_other))

    # ---- every other card, backend, quant ----
    def test_no_other_card_gets_anything(self):
        for archs in (["gfx1101"], ["gfx1102"], ["gfx1201"], ["gfx1151"], ["gfx1031"], ["gfx1100", "gfx1101"], ["gfx1100", "gfx1201"], []):
            with mock.patch.object(EC, "hip_archs_present", return_value=archs):
                self.assert_untouched(None, archs)

    def test_a_gfx1100_with_a_gcn_arch_suffix_is_still_gfx1100_and_two_of_them_too(self):
        with mock.patch.object(EC, "hip_archs_present", return_value=["gfx1100:sramecc-:xnack-", "gfx1100"]):
            self.assertIn("--lookup-sizes", self.start()[0])

    def test_another_backend_gets_nothing(self):
        for backend in ("cuda", "sycl", "metal"):
            self.assert_untouched(self.cfg(backend=backend), backend)
        cfg = self.cfg()
        del cfg["backend"]
        self.assert_untouched(cfg, "no backend key (cuda)")

    def test_another_quant_gets_nothing(self):
        for name in ("qwen4-35b-a3b-ud-q4_k_xl", "qwen4-35b-a3b-ud-iq3_xxs", "qwen4-35b-a3b-gsq-rco-iq3_s"):
            self.assert_untouched(self.cfg(model_name=name), name)

    def test_a_strata_tier_on_the_standalone_host_gets_nothing(self):
        cfg = self.cfg(model_name="qwen4-35b-a3b-ultra", args=["--native", "C:/m/Qwen4-35B-A3B-Ultra.strata", "--ple-gguf", "C:/m/p.gguf"])
        self.assertIsNone(K.lookup_dt_plan(cfg, cfg["args"], dict(os.environ)))

    def test_an_engine_older_than_the_feature_gets_nothing(self):
        for version in ("0.1.78", "0.1.76", None):
            with mock.patch.object(F, "installed_engine_version", return_value=version):
                self.assert_untouched(None, version)

    # ---- the draft layer ----
    def test_without_the_drafter_nothing(self):
        self.assert_untouched(self.cfg(**{F.MTP_MODE_KEY: "off"}), "mode off")
        cfg = self.cfg()
        del cfg[F.MTP_CONFIG_KEY]
        self.assert_untouched(cfg, "no key")
        self.assert_untouched(self.cfg(**{F.MTP_CONFIG_KEY: str(self.mtp) + "-gone"}), "file gone")
        self.assert_untouched(self.cfg(mtp=False), "app switch off")

    def test_with_dflash2_nothing(self):
        cfg = self.cfg(args=[*BASE, "--draft", "dflash2"])
        args, env = self.start(cfg)
        self.assertNotIn("--lookup-sizes", args)

    # ---- the person's choice ----
    def test_a_flag_of_the_person_stops_the_whole_default(self):
        for mine in (["--lookup-max-t", "8"], ["--lookup-sizes", "9,12"]):
            cfg = self.cfg(args=[*BASE, *mine])
            args, env = self.start(cfg)
            self.assertEqual(args.count("--lookup-max-t") + args.count("--lookup-sizes"), 1, mine)
            self.assertIn(mine[1], args)
            for name in F.LOOKUP_DT_ENV:
                self.assertNotIn(name, env, mine)

    def test_a_flag_in_user_args_wins_too(self):
        cfg = self.cfg(user_args=["--lookup-max-t", "0"])
        cfg["args"] = list(BASE)
        args, env = self.start(cfg)
        for name in F.LOOKUP_DT_ENV:
            self.assertNotIn(name, env)

    def test_a_name_of_the_person_in_the_config_env_or_the_environment_stops_it_any_value(self):
        for name in F.LOOKUP_DT_OWN_ENV:
            for value in ("0", "1", "0.5", ""):
                args, env = self.start(self.cfg(env={name: value}))
                self.assertNotIn("--lookup-sizes", args, (name, value))
                self.assertEqual(env[name], value)
                self.assertEqual([k for k in F.LOOKUP_DT_ENV if k != name and k in env], [], (name, value))
            with mock.patch.dict(os.environ, {name: "0"}):
                args, env = self.start()
                self.assertNotIn("--lookup-sizes", args, name)
                self.assertEqual(env[name], "0")
                self.assertEqual([k for k in F.LOOKUP_DT_ENV if k != name and k in env], [], name)

    def test_the_opt_out_turns_everything_off(self):
        for value in ("0", "off", "false", "no", " 0 ", "OFF"):
            self.assert_untouched(self.cfg(env={F.LOOKUP_DT_OFF_ENV: value}), value)
            with mock.patch.dict(os.environ, {F.LOOKUP_DT_OFF_ENV: value}):
                self.assert_untouched(None, value)
        self.assertIn("--lookup-sizes", self.start(self.cfg(env={F.LOOKUP_DT_OFF_ENV: "1"}))[0])      # =1 is not an opt-out

    def test_the_default_is_a_pure_constant_set(self):
        self.assertEqual(F.LOOKUP_DT_ARGS, ("--lookup-max-t", "16", "--lookup-sizes", "10,12,16"))
        self.assertEqual(F.LOOKUP_DT_ENV, {"STRATA_MTP_DROP_TAIL": "1", "STRATA_MTP_MIN_CUM_P": "0.3"})
        self.assertEqual(F.LOOKUP_DT_ARCH, "gfx1100")
        self.assertEqual(F.LOOKUP_DT_BUILD, "UD-IQ4_XS")


if __name__ == "__main__":
    unittest.main()
