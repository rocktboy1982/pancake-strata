"""Host test of pf_cmp.py: no GPU, no engine.  A fake harness (start / stop / quiet gate / config) and a fake chat server stand in for the engine.

    python -m pytest tools/pancake/box_queue/pf27/test_pf_cmp.py
"""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pf_cmp  # noqa: E402

SPEC_DIR = HERE.parents[3] / "bench" / "specs"


def spec(name="1916-pf27-cmp-ornith"):
    return json.load(open(SPEC_DIR / f"{name}.json", encoding="utf-8"))


def tasks(n=150):
    return [{"id": f"t{i:03d}", "kind": "code_edit", "prompt": "p" * (480 + 26 * i) + f" {i}"} for i in range(n)]


def corpus(chars):
    return ("// source line of the frozen corpus\n" * (chars // 30 + 1))[:chars]


class Proc:
    pid = 1

    def poll(self):
        return None


class FakeAb:
    """The harness functions pf_cmp uses.  `server` = the shared fake HTTP server (state in .mode)."""

    def __init__(self, server, logs):
        self.server, self.logs, self.starts, self.slow_first = server, logs, [], set()

    def stop_servers(self):
        pass

    def quiet_gate(self, *a):
        return True

    def make_config(self, base, arm, path):
        Path(path).write_text(json.dumps(arm))

    def start_server(self, cfg, out, port):
        arm = json.load(open(cfg))
        log = arm["config"]["log"]
        self.starts.append(log)
        env = arm.get("env") or {}
        name = "pfg" if env.get("STRATA_Q36_PF_GROUPED") else "rq-fa" if env.get("STRATA_Q36_REQUANT_DOWN") else "def"
        n_start = sum(1 for s in self.starts if Path(s).name.startswith(Path(log).name.split("-r0")[0]))
        slow = name in self.slow_first and n_start == 1
        self.server.mode = (name, slow)
        lines = ["strata-q36: m.gguf: 753 tensors (layout checked), 1.65 GiB on the GPU in 0.3 s",
                 "strata-q36: hybrid experts: 130 of 256 per layer in VRAM (9.47 GiB), all pinned",
                 "strata serve: session 1: prompt 10 tokens = 0 reused + 10 read in 5 ms",
                 "strata-q36: prefill timing (STRATA_Q36_PREFILL_TIMING=1): 31407 tokens in 16 chunks 380216 ms"]
        if name == "pfg":
            lines += ["strata-q36: STRATA_Q36_PF_GROUPED=1: 20 of 41 layers have no faster prompt route",
                      "strata-q36: prompt experts: 0 of 41 layers on the fused int8 kernels, 21 on our int8 kernels, 20 on MMQ (int8)"]
        if name == "rq-fa":
            lines += ["strata-q36: prompt experts: 0 of 41 layers on the fused int8 kernels, 41 on our int8 kernels, 0 on MMQ (int8)",
                      "strata-q36: prompt route census: 0 of 41 layers have no route faster than the grouped kernels (n_grouped); the prompt path is on",
                      "strata-q36: STRATA_Q36_FA=1: prompt attention on the WMMA flash kernel (FP16-level lossy)",
                      "strata-q36: STRATA_Q36_FA_HEAVY_FIRST=1: the flash attention's blocks start longest first"]
        if name == "def":
            lines += ["strata-q36: prompt experts on the native grouped kernels"]
        Path(log).write_text("\n".join(lines) + "\n")
        return Proc(), None

    class NoiseMonitor:
        def __init__(self, pids):
            pass

        def start(self):
            pass

        def result(self):
            return 1.0, []


def make_server(diverge_at):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = body["messages"][-1]["content"]
            name, slow = self.server.mode
            n = max(1, len(text) // 3)
            base_rate = 80.0 if name == "def" else (60.0 if slow else 900.0)
            prompt = "".join(chr(97 + (i * 7) % 26) for i in range(40))
            if name != "def" and "Say hello" not in text:
                k = diverge_at(text)
                gen = prompt[:k] + "#" + prompt[k + 1:]
            else:
                gen = prompt
            r = {"choices": [{"message": {"content": gen}, "finish_reason": "length"}], "usage": {"completion_tokens": 40},
                 "timings": {"prompt_n": n, "cache_n": 0, "prompt_ms": n / base_rate * 1000, "prompt_per_second": base_rate,
                             "predicted_n": 40, "predicted_ms": 275.0, "predicted_per_second": 145.0 if name == "def" else 143.0}}
            data = json.dumps(r).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = HTTPServer(("127.0.0.1", 0), H)
    srv.mode = ("def", False)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_pick_and_set_are_deterministic():
    sp = spec()
    s1 = pf_cmp.build_set(sp, tasks(), corpus)
    s2 = pf_cmp.build_set(sp, tasks(), corpus)
    assert s1["sha1"] == s2["sha1"] and len(s1["prompts"]) == 24
    assert [r["id"] for r in pf_cmp.request_list(s1, True)][0] == "long16k" and pf_cmp.request_list(s1, True)[-1]["id"] == "long32k"
    assert "long32k" not in [r["id"] for r in pf_cmp.request_list(s1, False)]
    assert s1["longs"]["long16k"]["messages"][0]["content"] != s1["longs"]["long32k"]["messages"][0]["content"][: len(s1["longs"]["long16k"]["messages"][0]["content"])]


def run_all(tmp, diverge_at, slow_first=()):
    sp = spec()
    sset = pf_cmp.build_set(sp, tasks(), corpus)
    srv = make_server(diverge_at)
    ab = FakeAb(srv, [])
    ab.slow_first = set(slow_first)
    url_port = srv.server_address[1]
    out = Path(tmp)
    recs = {}
    # run_arm talks to port 8080 by default: point it at the fake server's port
    for arm in sp["cmp"]["order"]:
        rec = None
        for attempt in (0, 1):
            rec = pf_cmp.run_arm(ab, sp, "base.json", arm, sset, str(out), url_port, attempt, attempt == 0, 60)
            if rec["status"] == "ok":
                break
            Path(rec["log"]).rename(Path(rec["log"]).with_suffix(".slowlog"))
        rec["proof"] = dict(zip(("inert", "foreign"), pf_cmp.proof_of(sp, arm, rec["log"])))
        (out / f"{arm}.cmp.json").write_text(json.dumps(rec))
        recs[arm] = rec
    srv.shutdown()
    return sp, recs, ab


def test_run_and_verdict_speed_yes_quality_not_close(tmp_path, capsys):
    sp, recs, ab = run_all(tmp_path, lambda text: 5)
    assert all(r["status"] == "ok" for r in recs.values())
    assert recs["orn-def"]["resident"]["n"] == 130
    assert not any(r["proof"]["inert"] or r["proof"]["foreign"] for r in recs.values()), {k: r["proof"] for k, r in recs.items()}
    # the default arm did not read 32K, the candidates did
    assert "long32k" not in [x["id"] for x in recs["orn-def"]["recs"]] and "long32k" in [x["id"] for x in recs["orn-pfg"]["recs"]]
    rc = pf_cmp.main(["verdict", "--spec", str(SPEC_DIR / "1916-pf27-cmp-ornith.json"), "--out", str(tmp_path), "--name", "t"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "long32k: prefill 900.0 tok/s vs 82.1" in out and "HISTORIC" in out
    assert "KEEP-CANDIDATE orn-pfg: speed yes, quality not close" in out
    assert "DECISION orn-pfg: NEEDS-MORE" in out


def test_identical_text_with_kl_gives_keep_candidate(tmp_path, capsys):
    sp, recs, ab = run_all(tmp_path, lambda text: 39)       # divergence at the last character only: > the lossy references (47)? 39 < 47: still not close
    # make the divergence late enough: rerun with no divergence by patching the stored records to the default's text
    for arm in ("orn-pfg", "orn-rq-fa"):
        p = tmp_path / f"{arm}.cmp.json"
        d = json.load(open(p))
        ref = {x["id"]: x for x in recs["orn-def"]["recs"]}
        for x in d["recs"]:
            if x["id"] in ref:
                x["text"] = ref[x["id"]]["text"]
            else:
                x["text"] = recs["orn-def"]["recs"][0]["text"]
        p.write_text(json.dumps(d))
    kl = {"lens": {"4096": {"arms": {"pfg": {"mean_kl": 0.0001, "top1": 1.0, "step0_kl": 0.0001}, "rq-fa": {"mean_kl": 0.004, "top1": 0.97, "step0_kl": 0.0001}}}}}
    (tmp_path / "t.kl.json").write_text(json.dumps(kl))
    rc = pf_cmp.main(["verdict", "--spec", str(SPEC_DIR / "1916-pf27-cmp-ornith.json"), "--out", str(tmp_path), "--name", "t", "--kl", str(tmp_path / "t.kl.json")])
    out = capsys.readouterr().out
    assert rc == 0
    assert "KEEP-CANDIDATE orn-pfg: speed yes, quality close" in out
    assert "KEEP-CANDIDATE orn-rq-fa: speed yes, quality not close" in out        # KL above the lossy reference mean
    assert "EQUIVALENT-WITHIN-ROUNDING" in out and "NOT-SHOWN-EQUIVALENT" in out


def test_slow_regime_start_is_redone_once(tmp_path):
    sp, recs, ab = run_all(tmp_path, lambda text: 5, slow_first=("pfg",))
    assert recs["orn-pfg"]["status"] == "ok" and recs["orn-pfg"]["attempt"] == 1 and not recs["orn-pfg"]["slow"]
    assert (tmp_path / "orn-pfg-r0-a0.engine.slowlog").exists()
    # the proof check sees ONLY the used attempt's log
    import pf_proof
    rcode = pf_proof.main(["pf_proof", str(SPEC_DIR / "1916-pf27-cmp-ornith.json"), "--glob-dir", str(tmp_path), "orn-pfg"])
    assert rcode == 0


def test_inert_arm_is_reported(tmp_path):
    sp = spec()
    log = tmp_path / "x.log"
    log.write_text("strata-q36: hybrid experts: 130 of 256 per layer in VRAM (9.47 GiB)\n")
    inert, foreign = pf_cmp.proof_of(sp, "orn-pfg", str(log))
    assert inert and not foreign


STUB_STORE = r"""
import json, sys
CALLS = []
def main(argv):
    CALLS.append(argv)
    open(sys.modules[__name__].__file__ + ".calls", "a").write(json.dumps(argv) + "\n")
    return 0
"""


def _store_case(tmp_path, stub):
    ft = tmp_path / "ft"
    ft.mkdir()
    (ft / "bs_store.py").write_text(stub)
    sys.modules.pop("bs_store", None)
    sp = spec()
    rec = {"recs": [{"id": "long16k", "pps": 81.7}, {"id": "p01", "pps": 99.0}, {"id": "long32k", "pps": 82.5}, {"id": "bad", "pps": None}]}
    fp = {"exe": "e", "preset": "pp", "set": "0123456789abcdef", "env": ["A=1"], "kind": "cmp"}
    res = tmp_path / "results"
    (res / "pf27cmpo.d").mkdir(parents=True)
    return ft, sp, rec, fp, res


def test_store_baseline_puts_long_reads_only(tmp_path, monkeypatch):
    ft, sp, rec, fp, res = _store_case(tmp_path, STUB_STORE)
    monkeypatch.setenv("RD_LABEL", "pf27cmpo")
    pf_cmp.store_baseline(res / "pf27cmpo.d", ft, res / "refcache", sp, rec, "KEY123", fp)
    calls = [json.loads(x) for x in (ft / "bs_store.py.calls").read_text().splitlines() if x]
    assert [c[c.index("--case") + 1] for c in calls] == ["pfcmp-long16k@0123456789ab", "pfcmp-long32k@0123456789ab"]
    c = calls[0]
    assert c[c.index("--pack") + 1] == "Ornith-1.5-35B-Q4_K_M" and c[c.index("--metric") + 1] == "prefill_tps" and c[c.index("--values") + 1] == "81.7"
    assert c[c.index("--stage") + 1] == "pf27cmpo" and c[c.index("--clean") + 1] == "yes" and c[c.index("--refcache-key") + 1] == "KEY123"
    assert c[c.index("--root") + 1] == str(res / "baselines") and c[c.index("--rd-binary") + 1] == str(res / "pf27cmpo.rd-binary.txt")


def test_store_baseline_never_fails_the_stage(tmp_path, capsys):
    ft, sp, rec, fp, res = _store_case(tmp_path, "def main(argv):" + chr(10) + "    raise RuntimeError('boom')" + chr(10))
    pf_cmp.store_baseline(res / "pf27cmpo.d", ft, res / "refcache", sp, rec, "K", fp)       # must not raise
    assert "baseline store: skipped (RuntimeError: boom)" in capsys.readouterr().out
    (tmp_path / "x").mkdir()
    ft2, sp, rec, fp, res = _store_case(tmp_path / "x", "raise SystemExit(5)" + chr(10))
    pf_cmp.store_baseline(res / "pf27cmpo.d", ft2, res / "refcache", sp, rec, "K", fp)      # SystemExit inside the store is caught too
    assert "skipped" in capsys.readouterr().out
    pf_cmp.store_baseline(res / "pf27cmpo.d", tmp_path / "nowhere", res / "refcache", sp, rec, "K", fp)   # no bs_store.py at all
    assert "skipped" in capsys.readouterr().out


def test_selftest():
    assert pf_cmp.selftest() == 0
