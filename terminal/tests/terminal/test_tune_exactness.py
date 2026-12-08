"""B3: the Tune screen's answer classes and the exactness classes of the settings register are ONE mapping.

exact = E0, placement and nonrepeatable = E1, quality = LOSSY; answer_class uses the register's class for an environment switch and falls back to
its own tables for a switch without a class; the notice of the screen is the notice of the mapped answer class.  No GPU, no engine."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "terminal"))

from strata_control import tune_knobs  # noqa: E402


class AnswerClassMapping(unittest.TestCase):
    def test_mapping_is_pinned(self):
        self.assertEqual(tune_knobs.EXACT_OF_ANSWER, {"exact": "E0", "placement": "E1", "nonrepeatable": "E1", "quality": "LOSSY"})
        self.assertEqual(tune_knobs.ANSWER_OF_EXACT, {"E0": "exact", "E1": "placement", "LOSSY": "quality"})

    def test_every_answer_class_is_mapped(self):
        self.assertEqual(set(tune_knobs.EXACT_OF_ANSWER), set(tune_knobs.ANSWER_ORDER))
        self.assertEqual(set(tune_knobs.EXACT_OF_ANSWER), set(tune_knobs.ANSWER_NOTICE))

    def test_order_follows_the_exactness_order(self):
        rank = {"E0": 0, "E1": 1, "LOSSY": 2}
        ranks = [rank[tune_knobs.EXACT_OF_ANSWER[a]] for a in tune_knobs.ANSWER_ORDER]
        self.assertEqual(ranks, sorted(ranks))

    def test_round_trip_never_makes_a_class_better(self):
        for ans, exact in tune_knobs.EXACT_OF_ANSWER.items():
            back = tune_knobs.ANSWER_OF_EXACT[exact]
            self.assertLessEqual(tune_knobs.ANSWER_ORDER.index(back), tune_knobs.ANSWER_ORDER.index(ans))

    def test_notice_derives_from_the_class(self):
        for exact, ans in tune_knobs.ANSWER_OF_EXACT.items():
            self.assertEqual(tune_knobs.answer_notice_for_exactness(exact), tune_knobs.ANSWER_NOTICE[ans])
        self.assertEqual(tune_knobs.answer_notice_for_exactness("UNKNOWN"), "")


class RegistryClass(unittest.TestCase):
    def test_registry_classes_are_read(self):
        reg = tune_knobs.registry_exactness()
        self.assertEqual(reg.get("STRATA_VERIFY_ECAP"), "LOSSY")
        self.assertEqual(reg.get("STRATA_Q2_FAST"), "E0")
        raw = json.loads((REPO / "terminal" / "data" / "settings-register.json").read_text(encoding="utf-8"))["settings"]
        self.assertEqual(len(reg), sum(1 for e in raw if "exactness" in e))

    def test_env_switch_takes_the_registry_class(self):
        self.assertEqual(tune_knobs.answer_class({}, {"STRATA_VERIFY_ECAP": "9"}), ("quality", ["STRATA_VERIFY_ECAP"]))
        self.assertEqual(tune_knobs.answer_class({}, {"STRATA_ADAPT_OVERLAP": "1"}), ("placement", ["STRATA_ADAPT_OVERLAP"]))
        self.assertEqual(tune_knobs.answer_class({}, {"STRATA_Q2_FAST": "1"}), ("exact", []))

    def test_worst_class_wins_and_flags_still_count(self):
        cls, fields = tune_knobs.answer_class({"--kv": "fp8"}, {"STRATA_ADAPT_OVERLAP": "1"})
        self.assertEqual(cls, "quality")
        self.assertEqual(fields, ["--kv", "STRATA_ADAPT_OVERLAP"])
        cls, fields = tune_knobs.answer_class({"--expert-cache": 3}, {"STRATA_VERIFY_ECAP": "9"})
        self.assertEqual(cls, "quality")

    def test_unset_unknown_and_base_switches_do_not_count(self):
        self.assertEqual(tune_knobs.answer_class({}, {"STRATA_VERIFY_ECAP": None, "STRATA_ADAPT_OVERLAP": "0", "STRATA_PROMPT_TAIL": ""}), ("exact", []))
        self.assertEqual(tune_knobs.answer_class({}, {"STRATA_PF_GEMM": "1"}), ("exact", []))          # UNKNOWN: the fallback is the arm's own class
        self.assertEqual(tune_knobs.answer_class({}, {"STRATA_NO_SUCH_SWITCH": "1"}), ("exact", []))   # not in the register
        self.assertEqual(tune_knobs.answer_class({}, {"STRATA_VERIFY_ECAP": "9"}, base_env={"STRATA_VERIFY_ECAP": "9"}), ("exact", []))

    def test_flag_only_calls_are_unchanged(self):
        self.assertEqual(tune_knobs.answer_class({"--kv": "fp16"}), ("quality", ["--kv"]))
        self.assertEqual(tune_knobs.answer_class({"--adapt-every": 4}, base_args={"--adapt-every": 4}), ("exact", []))


if __name__ == "__main__":
    unittest.main()
