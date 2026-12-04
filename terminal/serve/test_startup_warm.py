"""STRATA_STARTUP_WARM (serve/startup_warm.py): off by default, two throw-away requests when on, never raises.  No engine, no GPU.

Run: python3 -m pytest -q terminal/serve/test_startup_warm.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from serve import startup_warm as W  # noqa: E402


class Tok:
    def encode(self, text, parse_special=False, plain=()):
        return [ord(c) % 251 for c in text]   # one id per character


class Engine:
    def __init__(self, boom=False):
        self.calls = []
        self.boom = boom

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls.append((len(ids), max_new, dict(sampling)))
        if self.boom:
            raise RuntimeError("engine died")
        yield 1
        yield None      # a heartbeat
        yield 2


def test_off_by_default_does_nothing():
    for env in ({}, {"STRATA_STARTUP_WARM": ""}, {"STRATA_STARTUP_WARM": "0"}, {"STRATA_STARTUP_WARM": "off"}):
        e = Engine()
        assert W.maybe_warm(e, Tok(), environ=env, say=lambda s: None) is None
        assert e.calls == []                  # not one request is sent


def test_on_sends_a_short_and_a_long_request():
    e, lines = Engine(), []
    res = W.maybe_warm(e, Tok(), environ={"STRATA_STARTUP_WARM": "1", "STRATA_STARTUP_WARM_TOKENS": "1000"}, say=lines.append)
    assert res["ok"] is True and res["long_tokens"] == 1000
    assert [c[0] for c in e.calls] == [W.SHORT_TOKENS, 1000]
    assert [c[1] for c in e.calls] == [8, 2]
    assert any("done" in s for s in lines)    # the log line that proves it ran


def test_token_count_is_clamped_and_default():
    assert W.warm_tokens({}) == W.DEFAULT_TOKENS
    assert W.warm_tokens({"STRATA_STARTUP_WARM_TOKENS": "junk"}) == W.DEFAULT_TOKENS
    assert W.warm_tokens({"STRATA_STARTUP_WARM_TOKENS": "5"}) == W.SHORT_TOKENS
    assert W.warm_tokens({"STRATA_STARTUP_WARM_TOKENS": "99999999"}) == W.MAX_TOKENS


def test_the_two_prompts_share_no_prefix():
    a, b = W.make_ids(Tok(), 300, 1), W.make_ids(Tok(), 300, 2)
    assert len(a) == len(b) == 300 and a[:4] != b[:4]


def test_failure_never_raises_and_lazy_is_skipped():
    lines = []
    res = W.maybe_warm(Engine(boom=True), Tok(), environ={"STRATA_STARTUP_WARM": "1"}, say=lines.append)
    assert res["ok"] is False and any("stopped early" in s for s in lines)
    e = Engine()
    assert W.maybe_warm(e, Tok(), lazy=True, environ={"STRATA_STARTUP_WARM": "1"}, say=lambda s: None) is None and e.calls == []


def test_level_two_adds_two_edit_like_requests():
    assert W.warm_level({"STRATA_STARTUP_WARM": "1"}) == 1 and W.warm_level({"STRATA_STARTUP_WARM": "true"}) == 1
    assert W.warm_level({"STRATA_STARTUP_WARM": "2"}) == 2
    e1, e2 = Engine(), Engine()
    W.maybe_warm(e1, Tok(), environ={"STRATA_STARTUP_WARM": "1", "STRATA_STARTUP_WARM_TOKENS": "500"}, say=lambda s: None)
    r = W.maybe_warm(e2, Tok(), environ={"STRATA_STARTUP_WARM": "2", "STRATA_STARTUP_WARM_TOKENS": "500"}, say=lambda s: None)
    assert len(e1.calls) == 2                                   # level 1 is unchanged: short + long
    assert [c[1] for c in e2.calls] == [8, 2, W.EDIT_NEW, W.EDIT_NEW]
    assert all(abs(c[0] - W.EDIT_TOKENS) <= 1 for c in e2.calls[2:])
    assert len(r["edit_s"]) == 2 and r["ok"] is True
