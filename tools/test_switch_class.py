"""B3 (switch framework): the exactness fields of terminal/data/settings-register.json and their consistency with the engine.

Fails when
  * a register entry has an unknown exactness / scope / resolution, a class E0 / E1 / LOSSY without evidence, or a requires / conflicts name that is not registered;
  * the table in engine/include/strata/core/switch_class.hpp differs from the register (class, requires), or a register switch of class E0 / E1 / LOSSY is missing from it;
  * an opt-in switch has no class and is not in the legacy list tools/switch_class_legacy.txt (a NEW switch needs a class: E0 / E1 / LOSSY with evidence, or UNKNOWN);
  * the legacy list names a switch that has a class by now (remove the line), a name that is not an opt-in switch, or is unsorted;
  * --classify rewrites the register, or the fixture schema checks stop catching a bad value.

Run:  python -m unittest tools.test_switch_class   (or pytest tools/test_switch_class.py)
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import settings_register as sr   # noqa: E402

HEADER = sr.ROOT / "engine" / "include" / "strata" / "core" / "switch_class.hpp"
LEGACY = HERE / "switch_class_legacy.txt"
ROW = re.compile(r'\{"(STRATA_[A-Z0-9_]+)", Exact::(E0|E1|LOSSY|UNKNOWN), Rule::(\w+), (nullptr|"[^"]*"), (nullptr|"STRATA_[A-Z0-9_]+")\},')


def _entries():
    return json.loads(sr.REGISTER.read_text(encoding="utf-8"))["settings"]


def _catalog():
    return {m.group(1): (m.group(2), None if m.group(5) == "nullptr" else m.group(5).strip('"')) for m in ROW.finditer(HEADER.read_text(encoding="utf-8"))}


def _fixture(extra=None):
    e = [
        {"name": "STRATA_A", "status": "opt-in", "exactness": "E0", "exactness_evidence": "parity ctest x"},
        {"name": "STRATA_B", "status": "opt-in", "exactness": "LOSSY", "exactness_evidence": "ledger T-1",
         "requires": ["STRATA_A"], "conflicts": [{"with": "STRATA_A", "scope": "global", "resolution": "documented", "note": "n"}]},
        {"name": "STRATA_C", "status": "opt-in"},
        {"name": "STRATA_D", "status": "research", "exactness": "UNKNOWN"},
    ]
    return e + (extra or [])


class Schema(unittest.TestCase):
    def test_register_passes(self):
        self.assertEqual(sr.schema_problems(_entries()), [])

    def test_fixture_is_clean(self):
        self.assertEqual(sr.schema_problems(_fixture()), [])

    def test_unknown_class_fails(self):
        bad = sr.schema_problems(_fixture([{"name": "STRATA_E", "status": "opt-in", "exactness": "E2", "exactness_evidence": "x"}]))
        self.assertTrue(any("STRATA_E" in b and "E2" in b for b in bad), bad)

    def test_proved_class_needs_evidence(self):
        bad = sr.schema_problems(_fixture([{"name": "STRATA_E", "status": "opt-in", "exactness": "E1"}]))
        self.assertTrue(any("evidence" in b for b in bad), bad)
        self.assertEqual(sr.schema_problems(_fixture([{"name": "STRATA_E", "status": "opt-in", "exactness": "UNKNOWN"}])), [])

    def test_names_must_resolve(self):
        bad = sr.schema_problems(_fixture([{"name": "STRATA_E", "status": "opt-in", "requires": ["STRATA_NOPE"],
                                            "conflicts": [{"with": "STRATA_NOPE2", "scope": "global", "resolution": "error"}]}]))
        self.assertTrue(any("STRATA_NOPE" in b and "requires" in b for b in bad), bad)
        self.assertTrue(any("STRATA_NOPE2" in b for b in bad), bad)

    def test_scope_and_resolution_values(self):
        bad = sr.schema_problems(_fixture([{"name": "STRATA_E", "status": "opt-in",
                                            "conflicts": [{"with": "STRATA_A", "scope": "sometimes", "resolution": "maybe"}]}]))
        self.assertEqual(len(bad), 2, bad)

    def test_evidence_without_class(self):
        bad = sr.schema_problems(_fixture([{"name": "STRATA_E", "status": "opt-in", "exactness_evidence": "x"}]))
        self.assertTrue(bad)


class Classify(unittest.TestCase):
    def _run(self, doc, argv):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "reg.json"
            f.write_text(json.dumps({"settings": doc}, indent=1), encoding="utf-8")
            before = f.read_bytes()
            old = sr.REGISTER
            sr.REGISTER = f
            try:
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    rc = sr.main(argv)
            finally:
                sr.REGISTER = old
            self.assertEqual(f.read_bytes(), before, "--classify must not rewrite the register")
            return rc, out.getvalue()

    def test_table_on_a_fixture(self):
        rc, out = self._run(_fixture(), ["--classify"])
        self.assertEqual(rc, 0)
        rows = [l.split("\t") for l in out.splitlines()]
        self.assertEqual(rows[0], ["name", "status", "exactness", "evidence"])
        self.assertEqual(rows[1], ["STRATA_A", "opt-in", "E0", "parity ctest x"])
        self.assertEqual(rows[3], ["STRATA_C", "opt-in", "-", ""])
        self.assertEqual(len(rows), 5)

    def test_unclassified_optin(self):
        self.assertEqual(sr.unclassified_optin(_fixture()), ["STRATA_C"])


class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = {e["name"]: e for e in _entries()}
        cls.cat = _catalog()

    def test_catalog_was_parsed(self):
        self.assertGreaterEqual(len(self.cat), 25)
        self.assertEqual(len(self.cat), HEADER.read_text(encoding="utf-8").count('{"STRATA_'))

    def test_catalog_equals_register(self):
        for name, (cls, req) in self.cat.items():
            e = self.reg.get(name)
            self.assertIsNotNone(e, f"{name} is in switch_class.hpp but not in the register")
            self.assertEqual(e.get("exactness"), cls, f"{name}: engine {cls}, register {e.get('exactness')}")
            self.assertEqual(e.get("requires", []), [req] if req else [], f"{name}: requires differ")

    def test_register_classes_are_in_the_catalog(self):
        missing = sorted(n for n, e in self.reg.items()
                         if e.get("exactness") in ("E0", "E1", "LOSSY") and n not in self.cat and n != "STRATA_SWITCH_CLASS_LINE")
        self.assertEqual(missing, [], "classed in the register but not in switch_class.hpp (the combination line would say yes for them): " + ", ".join(missing))

    def test_switch_class_line_is_report_only(self):
        e = self.reg["STRATA_SWITCH_CLASS_LINE"]
        self.assertEqual((e["status"], e["exactness"]), ("opt-in", "E0"))


class NewSwitchNeedsAClass(unittest.TestCase):
    def test_legacy_list(self):
        legacy = [l.strip() for l in LEGACY.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
        self.assertEqual(legacy, sorted(set(legacy)), "tools/switch_class_legacy.txt must be sorted, no duplicates")
        entries = {e["name"]: e for e in _entries()}
        stale = [n for n in legacy if n not in entries or "exactness" in entries[n] or entries[n].get("status") != "opt-in"]
        self.assertEqual(stale, [], "in the legacy list although classed, retired or not opt-in (remove the line): " + ", ".join(stale[:20]))
        new = [n for n in sr.unclassified_optin(list(entries.values())) if n not in set(legacy)]
        self.assertEqual(new, [], "new opt-in switches without an exactness class (add exactness + exactness_evidence to the register entry: "
                                  "E0 / E1 / LOSSY with evidence, or UNKNOWN; do not add them to the legacy list): " + ", ".join(new[:20]))


if __name__ == "__main__":
    unittest.main()
