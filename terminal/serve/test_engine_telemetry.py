"""MOD_PLAN B4: the engine's per-request telemetry in the server (STRATA_TELEMETRY=1): the two DONE fields, the history row, GET /v1/status
"telemetry", the status page rows.  Without the fields (switch off) nothing changes: no new history keys, no block, no rows.  Mock engine, no GPU.

    python -m pytest terminal/serve/test_engine_telemetry.py -v
"""
from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import engine_telemetry, status_page  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service, StrataEngine, serve  # noqa: E402
from serve.test_server import CTX, ROOT, DoneLineEngine  # noqa: E402

# the DONE line of a request with telemetry: ... chunk=.. experts_streamed=.. union_mean=.. cpu_critical_pct=..  (generate.cpp), then bandit= when set
WITH = "DONE 4 20 40.0 30.0 stop 7 12 0 9 10 0 0 0.0 20 0 chunk=0 experts_streamed=0 union_mean=7.25 cpu_critical_pct=12.5"
WITHOUT = "DONE 4 20 40.0 30.0 stop 7 12 0 9 10 0 0 0.0 20 0 chunk=0 experts_streamed=0"


class ParseDone(unittest.TestCase):
    def test_fields_are_numbers(self):
        e = SimpleNamespace()
        StrataEngine._parse_done(e, WITH)
        self.assertEqual((e.last["union_mean"], e.last["cpu_critical_pct"]), (7.25, 12.5))
        self.assertEqual((e.last["hits"], e.last["lookups"], e.last["chunk"]), (9, 10, 0))

    def test_with_the_bandit_field_after_them(self):
        e = SimpleNamespace()
        StrataEngine._parse_done(e, WITH + " bandit=chat:off*12")
        self.assertEqual((e.last["union_mean"], e.last["bandit"]), (7.25, "chat:off*12"))

    def test_absent_without_the_switch(self):
        e = SimpleNamespace()
        StrataEngine._parse_done(e, WITHOUT)
        self.assertNotIn("union_mean", e.last)
        self.assertNotIn("cpu_critical_pct", e.last)

    def test_a_field_alone_and_a_bad_value(self):
        e = SimpleNamespace()
        StrataEngine._parse_done(e, WITHOUT + " union_mean=3.5")
        self.assertEqual(e.last["union_mean"], 3.5)
        self.assertNotIn("cpu_critical_pct", e.last)
        StrataEngine._parse_done(e, WITHOUT + " union_mean=oops cpu_critical_pct=1.0")
        self.assertNotIn("union_mean", e.last)
        self.assertEqual(e.last["cpu_critical_pct"], 1.0)


class Block(unittest.TestCase):
    def test_none_without_the_switch_and_without_data(self):
        self.assertIsNone(engine_telemetry.block([{"hit_rate": 0.9}], env={}))

    def test_switch_on_before_a_request(self):
        b = engine_telemetry.block([], env={"STRATA_TELEMETRY": "1"})
        self.assertEqual(b, {"enabled": True, "requests_with_data": 0, "last": None, "mean": None})

    def test_values_from_history(self):
        hist = [{"hit_rate": 0.8, "pcie_share": 0.1, "union_mean": 6.0, "cpu_critical_pct": 10.0},
                {"hit_rate": 0.9},                                           # a request without the fields (skipped)
                {"hit_rate": 0.95, "pcie_share": 0.0, "union_mean": 8.0, "cpu_critical_pct": 20.0}]
        b = engine_telemetry.block(hist, env={"STRATA_TELEMETRY": "1"})
        self.assertEqual(b["requests_with_data"], 2)
        self.assertEqual(b["last"], {"union_mean": 8.0, "cpu_critical_pct": 20.0, "hit_rate": 0.95, "pcie_share": 0.0})
        self.assertEqual(b["mean"], {"union_mean": 7.0, "cpu_critical_pct": 15.0})

    def test_data_without_the_env(self):
        b = engine_telemetry.block([{"union_mean": 5.0}], env={})
        self.assertFalse(b["enabled"])
        self.assertEqual(b["mean"], {"union_mean": 5.0})

    def test_the_lock_is_taken(self):
        lock = threading.Lock()
        self.assertIsNotNone(engine_telemetry.block([{"union_mean": 1.0}], status_lock=lock, env={}))
        self.assertFalse(lock.locked())


class Http(unittest.TestCase):
    def run_requests(self, lines):
        tok = ByteTokenizer()
        svc = Service(DoneLineEngine(tok, "</think>\n\nok", max_context=CTX, done_lines=list(lines)), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.status_hardware = {}
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            for _ in lines:
                body = json.dumps({"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]})
                with urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", data=body.encode(),
                                                                   headers={"Content-Type": "application/json"}), timeout=30) as r:
                    self.assertEqual(r.status, 200)
            get = lambda p: json.loads(urllib.request.urlopen(base + p, timeout=10).read())  # noqa: E731
            return get("/metrics"), get("/v1/status"), get("/status.json")
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_on_history_status_and_page(self):
        import os
        os.environ["STRATA_TELEMETRY"] = "1"
        try:
            metrics, status, page = self.run_requests([WITH])
        finally:
            del os.environ["STRATA_TELEMETRY"]
        row = metrics["requests"][0]
        self.assertEqual((row["union_mean"], row["cpu_critical_pct"]), (7.25, 12.5))
        self.assertAlmostEqual(row["hit_rate"], 0.9, places=3)                      # the existing field keeps its meaning
        self.assertEqual(status["telemetry"]["last"]["union_mean"], 7.25)
        self.assertEqual(status["telemetry"]["mean"]["cpu_critical_pct"], 12.5)
        self.assertTrue(status["telemetry"]["enabled"])
        self.assertEqual((page["live"]["expert_union_last"], page["live"]["cpu_critical_pct_last"]), (7.25, 12.5))
        caches = {r[0]: r[1] for r in next(s for s in page["view"] if s["id"] == "caches")["rows"]}
        self.assertEqual(caches["Expert union per layer, last request"], "7.2")
        self.assertEqual(caches["CPU-critical windows, last request"], "12.5 %")
        self.assertIn("Expert cache hit, last request", caches)                      # the old rows are still there

    def test_off_nothing_new(self):
        metrics, status, page = self.run_requests([WITHOUT])
        row = metrics["requests"][0]
        self.assertNotIn("union_mean", row)
        self.assertNotIn("cpu_critical_pct", row)
        self.assertNotIn("telemetry", status)
        self.assertNotIn("expert_union_last", page["live"])
        caches = {r[0] for r in next(s for s in page["view"] if s["id"] == "caches")["rows"]}
        self.assertNotIn("Expert union per layer, last request", caches)
        self.assertEqual(len(caches), 9)                                             # the nine rows of the page as it was


class StatusPage(unittest.TestCase):
    def test_telemetry_live_only_with_data(self):
        self.assertEqual(status_page.telemetry_live([{"hit_rate": 0.5}]), {})
        self.assertEqual(status_page.telemetry_live([{"union_mean": 4.0}, {"hit_rate": 0.5}]),
                         {"expert_union_last": 4.0, "cpu_critical_pct_last": None})


if __name__ == "__main__":
    unittest.main()
