"""T-1186: abtest.request() mid-run 503 retry (ABTEST_MIDRUN_503_RETRIES) and the full START-FAILED reason, against a real local HTTP server
that plays a script of answers (no engine)."""
import http.server
import json
import threading
import urllib.error

import pytest

import abtest as A

OK = (200, {}, json.dumps({"choices": [{"message": {"content": "hello"}}]}))


class Fake:
    def __init__(self, script, then=None):
        self.script, self.then, self.n = list(script), then, 0
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.n += 1
                code, headers, body = outer.script.pop(0) if outer.script else outer.then
                self.send_response(code)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body.encode())

            def log_message(self, *a):
                pass
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


class Clock:
    def __init__(self):
        self.t, self.waits = 0.0, []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.waits.append(s)
        self.t += s


BUSY = (503, {}, json.dumps({"error": {"message": "busy: queue full"}}))
EMPTY = (503, {}, "")
DIED = (503, {}, json.dumps({"error": {"message": "the engine stopped unexpectedly (exit code -15); the next request restarts it"}}))


@pytest.fixture
def fake():
    made = []

    def make(*a, **k):
        made.append(Fake(*a, **k))
        return made[-1]
    A.MIDRUN_503_COUNT[0] = 0
    yield make
    for f in made:
        f.close()


def call(f, clk, say, **kw):
    return A.request(f.url, "hi", clock=clk, sleep=clk.sleep, up=lambda: True, say=say.append, kind="measured, case long64k, pass 0, ~64000 prompt tokens", **kw)


def test_503_busy_three_times_then_200_is_retried_with_backoff(fake, monkeypatch):
    monkeypatch.delenv("ABTEST_MIDRUN_503_RETRIES", raising=False)
    f, clk, said = fake([BUSY, BUSY, BUSY, OK]), Clock(), []
    assert call(f, clk, said, midrun=True) == "hello"
    assert f.n == 4 and clk.waits == [5.0, 10.0, 20.0]
    assert said == [f"MIDRUN-503 retry {i}/6: busy: queue full" for i in (1, 2, 3)]
    assert A.MIDRUN_503_COUNT[0] == 3


def test_503_retry_after_is_honoured_and_capped(fake):
    f, clk, said = fake([(503, {"Retry-After": "90"}, ""), (503, {"Retry-After": "9999"}, "busy"), OK]), Clock(), []
    assert call(f, clk, said, midrun=True) == "hello"
    assert clk.waits == [90.0, 300.0]   # longer than the schedule (5, 10): honoured; capped at 300 s
    assert said[0] == "MIDRUN-503 retry 1/6: (empty body)"


def test_503_engine_died_is_not_retried_and_the_reason_has_the_body(fake):
    f, clk, said = fake([DIED, OK]), Clock(), []
    with pytest.raises(urllib.error.HTTPError) as ei:
        call(f, clk, said, midrun=True)
    assert f.n == 1 and clk.waits == [] and said == []
    r = A.failure_reason(ei.value)
    assert "stopped unexpectedly" in r and "request: measured, case long64k, pass 0, ~64000 prompt tokens" in r and "after 0 s" in r


def test_empty_503_forever_gives_up_after_n_with_the_full_reason(fake, monkeypatch):
    monkeypatch.setenv("ABTEST_MIDRUN_503_RETRIES", "6")
    f, clk, said = fake([], then=EMPTY), Clock(), []
    with pytest.raises(urllib.error.HTTPError) as ei:
        call(f, clk, said, midrun=True)
    assert f.n == 7 and clk.waits == [5.0, 10.0, 20.0, 40.0, 60.0, 60.0]   # 1 try + 6 retries, 195 s
    assert len(said) == 6 and said[-1] == "MIDRUN-503 retry 6/6: (empty body)"
    r = A.failure_reason(ei.value)
    assert "HTTPError: HTTP Error 503" in r and "body: ''" in r and "after 195 s" in r and "6 MIDRUN-503 retries" in r and "~64000 prompt tokens" in r
    assert A.http_error_note(ei.value) == ""   # a second read (main) gives the same cached answer, not a consumed stream


def test_retries_zero_restores_the_old_wait_through_503(fake, monkeypatch):
    monkeypatch.setenv("ABTEST_MIDRUN_503_RETRIES", "0")
    assert A.midrun_503_retries() == 0
    f, clk, said = fake([BUSY, BUSY, OK]), Clock(), []
    assert call(f, clk, said, midrun=True) == "hello"
    assert clk.waits == [5.0, 5.0] and said == ["SLOWLOAD waiting for the engine: HTTP 503, elapsed 0 s"]   # the old 'engine still loading' wait
    assert A.MIDRUN_503_COUNT[0] == 0


def test_start_up_requests_keep_the_loading_wait(fake):
    f, clk, said = fake([BUSY, BUSY, OK]), Clock(), []
    assert call(f, clk, said) == "hello"   # midrun=False
    assert clk.waits == [5.0, 5.0] and A.MIDRUN_503_COUNT[0] == 0


def test_gone_engine_is_not_retried_and_other_codes_pass_through(fake):
    f, clk, said = fake([BUSY, OK]), Clock(), []
    with pytest.raises(urllib.error.HTTPError):
        A.request(f.url, "hi", clock=clk, sleep=clk.sleep, up=lambda: False, say=said.append, midrun=True)
    assert f.n == 1 and clk.waits == []
    g = fake([(500, {}, "boom")])
    with pytest.raises(urllib.error.HTTPError):
        call(g, clk, said, midrun=True)
    assert g.n == 1


def test_slowload_reason_has_kind_and_body(fake, monkeypatch):
    monkeypatch.setenv("ABTEST_READY_MAX_S", "10")
    f, clk = fake([], then=BUSY), Clock()
    with pytest.raises(A.SlowLoad, match=r"HTTP 503 after 10 s, request: start-up, body: 'busy: queue full'"):
        A.request(f.url, "hi", clock=clk, sleep=clk.sleep, up=lambda: True, say=lambda m: None, kind="start-up")


def test_kind_of_names_case_pass_and_prompt_tokens():
    assert A.kind_of({"short": "x" * 320}, "short", 1, "measured") == "measured, case short, pass 1, ~100 prompt tokens"
    assert A.kind_of({}, "long64k", 0) == "case long64k, pass 0, ~64000 prompt tokens"
