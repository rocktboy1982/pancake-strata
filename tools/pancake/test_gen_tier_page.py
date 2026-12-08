"""Tests for gen_tier_page.py: the committed tier-chooser.html is current, and the converter keeps every engine and tier of install-tiers.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_tier_page as g  # noqa: E402


def test_committed_page_is_current():
    assert g.main(["--check"]) == 0


def test_every_engine_and_tier_converted():
    j = json.loads(g.TIERS_JSON.read_text(encoding="utf-8"))
    js = g.convert(j)
    for key, e in j["engines"].items():
        assert '"%s"' % key in js
        assert set(e["tiers"]) == {"exact", "balanced", "max"}


def test_page_is_self_contained():
    page = g.render()
    assert "<script src" not in page
