#!/usr/bin/env python3
"""dg_run.py - the DECISION-GRADE RUNNER: one stage per feature = preflight -> screen -> (confirm) -> (quality) -> ONE verdict file (KEEP / DROP / NEEDS-MORE).

    python3 dg_run.py plan  CONFIG.json            print the steps, the preflight result and the verdict rule; run nothing
    python3 dg_run.py run   CONFIG.json            run it (each step is a command the config names: the existing pieces, none rewritten)
    python3 dg_run.py selftest

CONFIG.json (all paths absolute or relative to "cwd"):
  {"feature": "q36-tail4", "cwd": "...", "out": "results/dg-q36-tail4",            -> out.dg.json + out.dg.txt (the ONE verdict file)
   "lossy": true, "exact_parity_cmd": "",                                            lossy arms need the quality step, exact (E0) arms the parity step instead
   "arms": ["tail4"], "base": "base", "late": "base-late", "floor_pct": null,       floor_pct: stored noise floor of the pack for one-start screens (pf_noise)
   "preflight": {"files": ["..."], "exe": "...", "exe_env_arms": {"tail4": ["STRATA_ROUTE_TAIL_SKIP"]}, "spec": "spec.json",
                 "rocm_forbid": ["/opt/rocm/core-10.0"], "proof": [{"regex": "...", "sample": "engine.log"}], "post_check": ["results/x-summary.txt"]},
   "screen":  {"cmd": "...", "jsonl": "..."},
   "confirm": {"cmd": "...", "jsonl": "..."},
   "quality": {"cmd": "...", "summary": "results/x-summary.txt", "gate_regex": "GATE ([^ :]+): (\\\\w+)"}}
Rule (owner decision-grade protocol, feedback-decision-grade-testing.md): the screen's words come from dg_verdict.py (KEEP-CANDIDATE / DROP / NEEDS-MORE, with intervals).
  all arms DROP                     -> verdict DROP, stop (the row is the verdict file)
  any KEEP-CANDIDATE or NEEDS-MORE  -> ONE confirm for those arms (never a second); its dg_verdict decides again; NEEDS-MORE after the confirm stays NEEDS-MORE (reported, no third step)
  confirmed KEEP-CANDIDATE, lossy   -> ONE quality step: the summary's GATE line per arm: PASS -> KEEP, else DROP; no GATE line = NEEDS-MORE (never KEEP by silence)
  confirmed KEEP-CANDIDATE, exact   -> parity step (rc 0) -> KEEP, else DROP
Preflight failure writes verdict PREFLIGHT-FAIL (nothing run): the voids of 2026-12-05/06 (10.0 paths, inert env arms, stale proof regexes, wrong post-check file, missing
venv / PF_ENVF, preset conflicts) are each one check here.
"""
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dg_verdict as V   # noqa: E402


def exe_has_env(exe, names):
    """{name: bool}: the engine binary mentions the env name (a getenv string literal).  An inert env arm (a switch the binary does not read) = a void run."""
    out = {n: False for n in names}
    try:
        with open(exe, "rb") as fh:
            tail = b""
            while True:
                chunk = fh.read(32 << 20)
                if not chunk:
                    break
                buf = tail + chunk
                for n in names:
                    if not out[n] and n.encode() in buf:
                        out[n] = True
                tail = buf[-256:]
    except OSError:
        pass
    return out


def preflight(cfg):
    pf = cfg.get("preflight") or {}
    cwd = cfg.get("cwd") or "."
    res = []

    def P(p):
        return p if os.path.isabs(p) else os.path.join(cwd, p)
    for f in pf.get("files", []):
        res.append((os.path.exists(P(f)), "file exists: " + f))
    exe = pf.get("exe")
    if exe:
        res.append((os.path.isfile(P(exe)), "engine binary exists: " + exe))
        arms = pf.get("exe_env_arms") or {}
        names = sorted({n for v in arms.values() for n in v})
        if names and os.path.isfile(P(exe)):
            seen = exe_has_env(P(exe), names)
            for arm, ns in arms.items():
                for n in ns:
                    res.append((seen.get(n, False), "arm %s: the binary reads %s (inert-arm check)" % (arm, n)))
    spec = pf.get("spec")
    if spec and os.path.exists(P(spec)):
        text = open(P(spec), encoding="utf-8", errors="replace").read()
        for bad in pf.get("rocm_forbid", ["/opt/rocm/core-10.0", "rocm-10.0"]):
            res.append((bad not in text, "spec has no %s path" % bad))
        try:
            d = json.loads(text)
            for name, arm in (d.get("arms") or {}).items():
                a = arm.get("args") or {}
                res.append((len(a) == len({k.lower() for k in a}), "arm %s: no duplicate flag keys" % name))
        except ValueError:
            res.append((False, "spec is valid JSON"))
    elif spec:
        res.append((False, "spec exists: " + spec))
    for pr in pf.get("proof", []):
        try:
            rx = re.compile(pr["regex"])
            smp = pr.get("sample")
            if smp and os.path.exists(P(smp)):
                res.append((rx.search(open(P(smp), errors="replace").read()) is not None, "proof regex matches a real engine log (%s): %s" % (smp, pr["regex"][:60])))
            else:
                res.append((True, "proof regex compiles: " + pr["regex"][:60]))
        except re.error as e:
            res.append((False, "proof regex compiles (%s)" % e))
    for f in pf.get("post_check", []):
        d = os.path.dirname(P(f))
        res.append((os.path.isdir(d or "."), "post-check directory exists for " + f))
    return res


def sh(cmd, cwd, timeout):
    t0 = time.time()
    p = subprocess.run(cmd, shell=True, cwd=cwd, timeout=timeout, capture_output=True, text=True)
    return p.returncode, time.time() - t0, (p.stdout + p.stderr)[-2000:]


def gates(summary, rx):
    out = {}
    try:
        for m in re.finditer(rx, open(summary, errors="replace").read()):
            out[m.group(1)] = m.group(2)
    except OSError:
        pass
    return out


def decide(cfg, runner=sh):
    cwd = cfg.get("cwd") or "."
    log = {"feature": cfg["feature"], "steps": [], "t0": time.strftime("%F %T")}

    def P(p):
        return p if os.path.isabs(p) else os.path.join(cwd, p)

    def finish(verdict, why, arms=None):
        log.update(verdict=verdict, why=why, arms=arms or {}, t1=time.strftime("%F %T"))
        return log
    pf = preflight(cfg)
    bad = [m for ok, m in pf if not ok]
    log["preflight"] = {"checked": len(pf), "failed": bad}
    if bad:
        return finish("PREFLIGHT-FAIL", "; ".join(bad))
    base, late = cfg.get("base", "base"), cfg.get("late", "base-late")
    fp = cfg.get("floor_pct")

    def step(name):
        s = cfg[name]
        rc, dt, tail = runner(s["cmd"], cwd, s.get("timeout", 4 * 3600))
        log["steps"].append({"step": name, "rc": rc, "seconds": round(dt, 1), "tail": tail[-300:]})
        return rc

    def read(name):
        return V.run(P(cfg[name]["jsonl"]), base, late, 3000, 7, 5.0, 10.0, -3.0, fp)
    if step("screen") != 0:
        return finish("NEEDS-MORE", "the screen stage failed (rc != 0): no verdict")
    s1 = read("screen")
    arms = {a: {"screen": v["verdict"], "screen_why": v["why"]} for a, v in s1.items() if not cfg.get("arms") or a in cfg["arms"]}
    todo = [a for a, v in arms.items() if v["screen"] != "DROP"]
    if not arms:
        return finish("NEEDS-MORE", "the screen jsonl has no arm rows")
    if not todo:
        return finish("DROP", "every arm dropped at the screen", arms)
    if "confirm" in cfg:
        if step("confirm") != 0:
            return finish("NEEDS-MORE", "the confirm stage failed (rc != 0)", arms)
        s2 = read("confirm")
        for a in todo:
            v = s2.get(a, {"verdict": "NEEDS-MORE", "why": "arm missing in the confirm jsonl"})
            arms[a].update(confirm=v["verdict"], confirm_why=v["why"])
        todo = [a for a in todo if arms[a]["confirm"] != "DROP"]
        if not todo:
            return finish("DROP", "every arm dropped at the confirm", arms)
    cand = [a for a in todo if arms[a].get("confirm", arms[a]["screen"]) == "KEEP-CANDIDATE"]
    for a in todo:
        if a not in cand:
            arms[a]["final"] = "NEEDS-MORE"
    if cand and cfg.get("lossy", True):
        if "quality" not in cfg:
            return finish("NEEDS-MORE", "lossy candidate but no quality step configured", arms)
        step("quality")
        g = gates(P(cfg["quality"]["summary"]), cfg["quality"].get("gate_regex", r"GATE ([^ :]+): (\w+)"))
        for a in cand:
            w = g.get(a)
            arms[a]["quality"] = w or "NO GATE LINE"
            arms[a]["final"] = "KEEP" if w == "PASS" else ("DROP" if w else "NEEDS-MORE")
    elif cand:
        cmd = cfg.get("exact_parity_cmd")
        if not cmd:
            return finish("NEEDS-MORE", "exact candidate but no parity step configured", arms)
        rc, dt, tail = runner(cmd, cwd, 3600)
        log["steps"].append({"step": "parity", "rc": rc, "seconds": round(dt, 1), "tail": tail[-300:]})
        for a in cand:
            arms[a]["final"] = "KEEP" if rc == 0 else "DROP"
    finals = {a: v.get("final", "DROP") for a, v in arms.items()}
    verdict = "KEEP" if "KEEP" in finals.values() else ("NEEDS-MORE" if "NEEDS-MORE" in finals.values() else "DROP")
    return finish(verdict, "per arm: " + ", ".join("%s=%s" % (a, f) for a, f in finals.items()), arms)


def write(cfg, log):
    out = cfg["out"] if os.path.isabs(cfg["out"]) else os.path.join(cfg.get("cwd") or ".", cfg["out"])
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(log, open(out + ".dg.json", "w"), indent=1)
    lines = ["%s: VERDICT %s (%s)" % (cfg["feature"], log["verdict"], log["why"])]
    for a, v in log.get("arms", {}).items():
        lines.append("  %-14s screen %-14s confirm %-14s quality %-12s final %s" % (a, v.get("screen", "-"), v.get("confirm", "-"), v.get("quality", "-"), v.get("final", "-")))
    lines += ["  step %-8s rc %d  %.0f s" % (s["step"], s["rc"], s["seconds"]) for s in log["steps"]]
    open(out + ".dg.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def selftest():
    import tempfile
    td = tempfile.mkdtemp()
    os.makedirs(os.path.join(td, "res"))
    def w(name, text):
        p = os.path.join(td, name)
        open(p, "w").write(text)
        return p

    def rec(arm, rep, short, start):
        rows = [{"case": "short", "pass": k, "decode_tps": v} for k, v in enumerate(short)]
        return json.dumps({"arm": arm, "rep": rep, "rows": rows, "engine_start_id": start})
    flat = "\n".join(rec("base", r, [100, 100, 100, 100], "b%d" % r) + "\n" + rec("x", r, [100.5, 100.2, 100.4, 100.3], "x%d" % r) for r in range(2))
    gain = "\n".join(rec("base", r, [100, 100.4, 99.8, 100.1], "b%d" % r) + "\n" + rec("x", r, [110, 110.5, 109.7, 110.1], "x%d" % r) for r in range(2))
    w("flat.jsonl", flat)
    w("gain.jsonl", gain)
    w("spec.json", json.dumps({"arms": {"x": {"args": {"--a": "1"}}}}))
    w("exe.bin", "xx STRATA_ROUTE_TAIL_SKIP yy")
    w("eng.log", "strata: STRATA_ROUTE_TAIL_SKIP=4 (changes the output)")
    w("sum_pass.txt", "g GATE x: PASS\n")
    w("sum_fail.txt", "g GATE x: REJECT\n")
    base = {"feature": "t", "cwd": td, "out": "res/dg-t", "arms": ["x"],
            "preflight": {"exe": "exe.bin", "exe_env_arms": {"x": ["STRATA_ROUTE_TAIL_SKIP"]}, "spec": "spec.json",
                          "proof": [{"regex": r"STRATA_ROUTE_TAIL_SKIP=\d", "sample": "eng.log"}], "post_check": ["res/x-summary.txt"]},
            "screen": {"cmd": "true", "jsonl": "flat.jsonl"}}
    calls = []

    def runner(cmd, cwd, timeout):
        calls.append(cmd)
        return 0, 0.1, ""
    # 1 flat -> DROP at the screen, nothing else runs
    r = decide(base, runner)
    assert r["verdict"] == "DROP" and len(r["steps"]) == 1, r
    # 2 gain, lossy, quality PASS -> KEEP after screen + confirm + quality
    c = dict(base, screen={"cmd": "s", "jsonl": "gain.jsonl"}, confirm={"cmd": "c", "jsonl": "gain.jsonl"}, quality={"cmd": "q", "summary": "sum_pass.txt"}, lossy=True)
    r = decide(c, runner)
    assert r["verdict"] == "KEEP" and [s["step"] for s in r["steps"]] == ["screen", "confirm", "quality"], r
    # 3 quality REJECT -> DROP
    r = decide(dict(c, quality={"cmd": "q", "summary": "sum_fail.txt"}), runner)
    assert r["verdict"] == "DROP", r
    # 4 no GATE line -> NEEDS-MORE (never KEEP by silence)
    r = decide(dict(c, quality={"cmd": "q", "summary": "missing.txt"}), runner)
    assert r["verdict"] == "NEEDS-MORE", r
    # 5 exact: parity rc 0 -> KEEP
    r = decide(dict(c, lossy=False, exact_parity_cmd="parity"), runner)
    assert r["verdict"] == "KEEP" and r["steps"][-1]["step"] == "parity", r
    # 6 preflight failures stop everything: inert env arm, 10.0 path, stale proof regex
    w("spec.json", json.dumps({"arms": {"x": {"env": {"LD": "/opt/rocm/core-10.0/lib"}}}}))
    w("exe.bin", "no names here")
    w("eng.log", "something else")
    n0 = len(calls)
    r = decide(c, runner)
    assert r["verdict"] == "PREFLIGHT-FAIL" and len(calls) == n0, r
    assert len(r["preflight"]["failed"]) >= 3, r["preflight"]
    write(c, r)
    assert os.path.exists(os.path.join(td, "res", "dg-t.dg.json"))
    print("dg_run selftest OK (preflight caught: %s)" % "; ".join(x[:40] for x in r["preflight"]["failed"]))


def main():
    if len(sys.argv) < 2 or sys.argv[1] == "selftest":
        return selftest()
    mode, cfgp = sys.argv[1], sys.argv[2]
    cfg = json.load(open(cfgp))
    if mode == "plan":
        for ok, m in preflight(cfg):
            print(("PASS " if ok else "FAIL ") + m)
        for k in ("screen", "confirm", "quality"):
            if k in cfg:
                print("step %-8s %s" % (k, cfg[k]["cmd"][:200]))
        print("rule: see the module doc (DROP stops at the screen; ONE confirm; ONE quality step; one verdict file %s.dg.json)" % cfg["out"])
    elif mode == "run":
        log = decide(cfg)
        write(cfg, log)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
