"""serve/test_request_mode.py - pancake per-request mode (default off): the request's `strata.mode`, the engine key, the READY flag.  No GPU, no engine.

    python -m pytest -q serve/test_request_mode.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import request_mode as RM  # noqa: E402
from serve.server import StrataEngine  # noqa: E402

ON = SimpleNamespace(ecap_request=True)
OFF = SimpleNamespace(ecap_request=False)


class Attach(unittest.TestCase):
    def test_off_by_default_nothing_is_set(self):
        for eng in (OFF, SimpleNamespace()):
            for body in ({}, {"strata": {"mode": "fast"}}, {"strata": {"mode": "exact"}}):
                req = dict(body)
                RM.attach(req, eng)
                self.assertEqual(req, body)                     # the request is as it came
                self.assertNotIn(RM.REQUEST_KEY, req)

    def test_fast_and_exact_on_an_engine_that_takes_the_key(self):
        r = RM.attach({"strata": {"mode": "fast"}}, ON, environ={})
        self.assertEqual(r[RM.REQUEST_KEY], "0")
        r = RM.attach({"strata": {"mode": "exact"}}, ON, environ={})
        self.assertEqual(r[RM.REQUEST_KEY], "off")

    def test_no_mode_or_a_bad_one_sends_nothing(self):
        for body in ({}, {"strata": {}}, {"strata": "fast"}, {"strata": {"mode": "turbo"}}, {"strata": {"mode": None}}, {"strata": {"mode": ["fast"]}}):
            req = dict(body)
            RM.attach(req, ON, environ={})
            self.assertNotIn(RM.REQUEST_KEY, req, body)

    def test_a_client_cannot_set_the_internal_key(self):
        req = RM.attach({RM.REQUEST_KEY: "0"}, ON, environ={})
        self.assertNotIn(RM.REQUEST_KEY, req)
        req = RM.attach({RM.REQUEST_KEY: "0"}, OFF)
        self.assertNotIn(RM.REQUEST_KEY, req)

    def test_fast_cap_from_the_environment_is_bounded(self):
        self.assertEqual(RM.fast_cap({}), 0)
        self.assertEqual(RM.fast_cap({"STRATA_REQUEST_FAST_CAP": "2"}), 2)
        for bad in ("x", "-1", "64", ""):
            self.assertEqual(RM.fast_cap({"STRATA_REQUEST_FAST_CAP": bad}), 0, bad)
        self.assertEqual(RM.attach({"strata": {"mode": "fast"}}, ON, environ={"STRATA_REQUEST_FAST_CAP": "3"})[RM.REQUEST_KEY], "3")


class Key(unittest.TestCase):
    def test_engine_key(self):
        self.assertEqual(RM.engine_key("off"), " ecap=off")
        self.assertEqual(RM.engine_key("0"), " ecap=0")
        self.assertEqual(RM.engine_key("63"), " ecap=63")
        for bad in (None, "", "64", "-1", "x", 0, "fast", "5 6"):
            self.assertEqual(RM.engine_key(bad), "", bad)

    def test_sampling_keys_unchanged_without_the_key_and_carry_it_with(self):
        base = {"temperature": 0.7}
        plain = StrataEngine.sampling_keys(base)
        self.assertNotIn("ecap", plain)
        self.assertEqual(StrataEngine.sampling_keys({**base, RM.REQUEST_KEY: "0"}), plain + " ecap=0")
        self.assertEqual(StrataEngine.sampling_keys({**base, RM.REQUEST_KEY: "off"}), plain + " ecap=off")
        self.assertEqual(StrataEngine.sampling_keys({}), StrataEngine.sampling_keys({RM.REQUEST_KEY: None}))


class Ready(unittest.TestCase):
    def engine(self, can, batch=False):
        e = StrataEngine.__new__(StrataEngine)
        e.__dict__["can_ecap"] = can
        e.__dict__["batch"] = batch
        return e

    def test_the_engine_flag(self):
        self.assertTrue(self.engine(True).ecap_request)
        self.assertFalse(self.engine(False).ecap_request)
        self.assertFalse(self.engine(True, batch=True).ecap_request)      # never in batch slots

    def test_attach_through_the_property(self):
        self.assertEqual(RM.attach({"strata": {"mode": "fast"}}, self.engine(True), environ={})[RM.REQUEST_KEY], "0")
        self.assertNotIn(RM.REQUEST_KEY, RM.attach({"strata": {"mode": "fast"}}, self.engine(False)))


if __name__ == "__main__":
    unittest.main()
