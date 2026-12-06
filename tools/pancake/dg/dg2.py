#!/usr/bin/env python3
"""dg2.py - the testing-v2 RUNNER SKELETON: plan + run over feature cards.  stdlib only.  The PC runs plan and the stub run; nothing here starts an engine unless --exec is given on the box.

    python3 dg2.py plan CARD [CARD ...] [--budget-min N] [--ok-over-budget] [--store DIR] [--box D --map F=T --facts FILE --logs DIR] [--no-preflight] [--json]
    python3 dg2.py compile CARD                       the queue line the card compiles to (qinstall appends it; nothing new on the waiter)
    python3 dg2.py spec CARD                          the harness spec JSON the card compiles to
    python3 dg2.py run CARD [--stub FILE | --exec] [--cwd D] [--store DIR] [--box ...]   one card, one record results/dg/<id>.json
    python3 dg2.py selftest

THE LADDER (what `plan` prints; what `run` executes per card):
  L0 static preflight      preflight_v2.py, no GPU, < 2 min; a FAIL ends the card (record verdict PREFLIGHT-FAIL), nothing started
  L1 screen                breadth first for ALL cards together: one engine start per distinct start config (request-time arms folded into it, start-time arms grouped by identical
                           exe + env + args), candidates first, the default from the BASELINE STORE (bs_store) trusted only after a CANARY start; engine's own timers, slow-start abort at load
  L2 decision              dg_verdict (the owner's rule: KEEP-CANDIDATE if best case >= +5% (prefill >= +10%) and no case worse than -3% and the interval lower bound > 0): DROP ends the card
  L3 depth                 ONLY for KEEP-CANDIDATEs: one confirm (n=3 starts) + the quality step of the class: E0 parity once; E1/lossy ONE one-run comparison (pf_cmp, cached reference),
                           the sequential task gate only when that result is NEEDS-MORE
  L4 integration           once per pack: combined stack of the KEEP arms + no-regression + final comparison vs stock (printed by plan, not run by this skeleton)
Interfaces to the existing tools (class Tools; BoxTools builds the command strings, StubTools answers from a JSON file for tests / dry runs):
  screen   -> hx_driver.py (abtest_ft.py)      verdict  -> dg_verdict.py            quality -> pf_cmp.py (verdict) / gate_seq.py        baseline + canary -> bs_store.py
Exit codes: plan 0 ok, 1 preflight FAIL, 3 over budget without --ok-over-budget; run 0 KEEP/DROP/NEEDS-MORE recorded, 1 preflight FAIL, 4 canary FAIL.
"""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import card as C                      # noqa: E402
import preflight_v2 as P              # noqa: E402

# the sibling tools (fasttest / baselines packages; on the box they sit in $D/hl/ft or tools/pancake/dg): optional imports, a missing one is reported, never hidden
for extra in (os.environ.get("DG2_TOOLS"), os.path.join(HERE, "tools"), HERE):
    if extra and os.path.isdir(extra) and extra not in sys.path:
        sys.path.insert(0, extra)
try:
    import dg_verdict as V            # noqa: E402
except ImportError:
    V = None
try:
    import bs_store as BS             # noqa: E402
except ImportError:
    BS = None

RULE_TEXT = ("owner 2026-12-06: KEEP-CANDIDATE if the best case is >= +%g%% (prefill cases >= +%g%%) and no case is worse than %g%% and its interval lower bound is > 0; "
             "DROP if the best case upper bound is below the bar or a case upper bound is below the floor; else NEEDS-MORE; one confirm, one quality step, never silence = KEEP")


# ---------------------------------------------------------------------------------------------------------------- compile
def to_spec(card):
    """the harness spec (arms: exe, env, args, config; proof per arm) the card compiles to.  A late base arm is appended when decision.late_base."""
    eng = card["engine"]
    arms = {}
    for a in card["arms"]:
        arms[a["name"]] = {"exe": eng["exe"], "env": dict(a["start_env"]), "args": dict(a["start_args"]),
                           "config": {"model_name": card["model"]["name"]}}
        if a["request"]:
            arms[a["name"]]["request_overrides"] = dict(a["request"])
    base = card["decision"]["base"]
    if card["decision"].get("late_base") and base in arms:
        arms[base + "-late"] = json.loads(json.dumps(arms[base]))
    spec = {"base": (card["preflight"].get("preset") or ""), "drift_check": True, "lossy": card["class"] != "E0",
            "prefill": any(c["metric"] == "prompt_tps" for c in card["cases"]), "reps": card["decision"]["starts"],
            "cases": [c["name"] for c in card["cases"]], "note": card["title"],
            "proof": {a["name"]: list(a["proof"]) for a in card["arms"]}, "arms": arms}
    if any(a["request"] for a in card["arms"]):
        spec["share_start"] = True
    return spec


def compile_line(card):
    return C.stage_line(card)


# ---------------------------------------------------------------------------------------------------------------- plan
def start_key(card, group):
    a = next(x for x in card["arms"] if x["name"] == group["arms"][0])
    return json.dumps([card["engine"]["exe"], a["start_env"], a["start_args"]], sort_keys=True)


def pack_of(card):
    return card["model"]["pack"]


def plan(cards, budget_min=300.0, store=None, rates=None):
    """pure planner: returns a dict (also printed by render_plan).  Shared starts: identical start config across cards = ONE start (cases = the superset, cost = the largest).
    Baseline store: a card with baseline.use_store whose pack has a canary arm drops its base start and rides on ONE canary start per pack."""
    canary = {}
    for c in cards:
        if all(a["role"] == "canary" for a in c["arms"]):
            canary[c["id"]] = c
    plain = [c for c in cards if c["id"] not in canary]
    canary_arm_for = {}
    for cc in canary.values():
        for a in cc["arms"]:
            canary_arm_for[(a["start_args"].get("--native", ""), cc["engine"]["exe"])] = (cc, a)
    starts = {}                    # key -> {"cards": [...], "arms": [...], "seconds": s, "pack": pack, "kind": "candidate"|"base"|"canary"}
    saved_store = 0.0
    for c in plain:
        est = C.estimate(c, rates)
        item_by_arms = {tuple(i["arms"]): i for i in est["items"]}
        for g in C.start_groups(c):
            sec = item_by_arms.get(tuple(g["arms"]), {"seconds": 0.0})["seconds"]
            roles = {x["role"] for x in c["arms"] if x["name"] in g["arms"]}
            is_base = "base" in roles
            pack = pack_of(c)
            if is_base and c["baseline"]["use_store"] and (c["model"]["pack"], c["engine"]["exe"]) in canary_arm_for:        # same pack AND same exe: the store key includes the exe sha1
                saved_store += sec
                continue
            k = start_key(c, g)
            e = starts.setdefault(k, {"cards": [], "arms": [], "seconds": 0.0, "pack": pack, "build": c["engine"]["build"], "kind": "base" if is_base else "candidate"})
            e["cards"].append(c["id"])
            e["arms"] += ["%s:%s" % (c["id"], n) for n in g["arms"]]
            e["seconds"] = max(e["seconds"], sec)
        if any(i["arms"][0].endswith("-late") for i in est["items"]):
            late = next(i for i in est["items"] if i["arms"][0].endswith("-late"))
            starts.setdefault("late:" + c["id"], {"cards": [c["id"]], "arms": ["%s:%s" % (c["id"], late["arms"][0])], "seconds": late["seconds"], "pack": pack_of(c), "build": c["engine"]["build"], "kind": "late-base"})
        q = c["quality"].get("minutes", 0) * 60.0
        if q:
            starts["quality:" + c["id"]] = {"cards": [c["id"]], "arms": ["%s:quality(%s)" % (c["id"], c["quality"]["kind"])], "seconds": q, "pack": pack_of(c), "build": c["engine"]["build"], "kind": "quality-if-keep"}
    # one canary start per pack that a store-using card relies on (plus the canary card itself when asked for)
    for c in plain:
        if c["baseline"]["use_store"] and (c["model"]["pack"], c["engine"]["exe"]) in canary_arm_for:
            cc, a = canary_arm_for[(c["model"]["pack"], c["engine"]["exe"])]
            k = "canary:" + c["model"]["pack"]
            if k not in starts:
                est = C.estimate(cc, rates)
                sec = next((i["seconds"] for i in est["items"] if i["arms"] == [a["name"]]), 0.0)
                starts[k] = {"cards": [cc["id"]], "arms": ["%s:%s" % (cc["id"], a["name"])], "seconds": sec, "pack": c["model"]["pack"], "build": cc["engine"]["build"], "kind": "canary"}
            if c["id"] not in starts[k]["cards"]:
                starts[k]["cards"].append(c["id"])
    for c in canary.values():
        for a in c["arms"]:
            k = "canary:" + a["start_args"].get("--native", "")
            if k not in starts:
                est = C.estimate(c, rates)
                sec = next((i["seconds"] for i in est["items"] if i["arms"] == [a["name"]]), 0.0)
                starts[k] = {"cards": [c["id"]], "arms": ["%s:%s" % (c["id"], a["name"])], "seconds": sec, "pack": a["start_args"].get("--native", ""), "build": c["engine"]["build"], "kind": "canary"}
    # queue order: group by (build, pack); canary first, candidates, bases, late bases, quality last
    rank = {"canary": 0, "candidate": 1, "base": 2, "late-base": 3, "quality-if-keep": 4}
    order = sorted(starts.values(), key=lambda e: (e["build"], e["pack"], rank[e["kind"]]))
    windows = {}
    for e in order:
        windows.setdefault((e["build"], e["pack"]), []).append(e)
    total_sec = sum(e["seconds"] for e in order)
    unshared = sum(C.estimate(c, rates)["minutes"] for c in plain)
    return {"cards": [c["id"] for c in plain], "canary_cards": list(canary), "starts": order, "windows": [{"build": k[0], "pack": k[1], "starts": v, "minutes": round(sum(x["seconds"] for x in v) / 60.0, 1)} for k, v in windows.items()],
            "minutes_total": round(total_sec / 60.0, 1), "minutes_if_cards_run_alone": round(unshared, 1), "minutes_saved_by_store_and_sharing": round(unshared - total_sec / 60.0, 1),
            "budget_min": budget_min, "over_budget": total_sec / 60.0 > budget_min, "lines": [compile_line(c) for c in plain]}


def render_plan(pl, cards, pre):
    out = []
    out.append("PLAN %d card(s): %s%s" % (len(pl["cards"]), ", ".join(pl["cards"]), ("  + canary " + ", ".join(pl["canary_cards"])) if pl["canary_cards"] else ""))
    out.append("LADDER")
    out.append("  L0 static preflight   %s" % ("; ".join("%s=%s" % (k, v) for k, v in pre.items()) if pre else "(not run: --no-preflight)"))
    out.append("  L1 screen             breadth first, ALL cards: %d engine start(s) in %d window(s) (per build + pack); default from the baseline store after one canary start per pack" % (len(pl["starts"]), len(pl["windows"])))
    out.append("  L2 decision           dg_verdict, owner rule; DROP ends a card")
    out.append("  L3 depth              KEEP-CANDIDATEs only: one confirm (n=3) + quality: " + "; ".join("%s=%s" % (c["id"], c["quality"]["kind"]) for c in cards if c["id"] in pl["cards"]))
    out.append("  L4 integration        once per pack after L3: combined stack of the KEEP arms vs stock (not run by the skeleton)")
    out.append("ENGINE STARTS (shared across cards; request-time arms fold into the start that carries them)")
    for w in pl["windows"]:
        out.append("  window %s | %s | %.1f min" % (w["build"], os.path.basename(w["pack"]), w["minutes"]))
        for e in w["starts"]:
            out.append("    %-15s %5.1f min  %s%s" % (e["kind"], e["seconds"] / 60.0, ", ".join(e["arms"]), "  [shared by %s]" % ",".join(sorted(set(e["cards"]))) if len(set(e["cards"])) > 1 else ""))
    out.append("MINUTES  total %.1f min (cards run alone: %.1f min; saved by the store + shared starts: %.1f min; ESTIMATE from the cards' labelled rates; quality steps count only if the card reaches L3)" % (pl["minutes_total"], pl["minutes_if_cards_run_alone"], pl["minutes_saved_by_store_and_sharing"]))
    out.append("BUDGET   %.0f min: %s" % (pl["budget_min"], "OVER BUDGET: refused without the owner's OK (--ok-over-budget)" if pl["over_budget"] else "ok"))
    out.append("QUEUE LINES (qinstall --lines FILE; the waiter is unchanged)")
    out += ["  " + l[:170] for l in pl["lines"]]
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------------------------- tools
class Tools:
    """interface to the existing tools; every method returns plain data."""
    name = "abstract"

    def screen(self, card, spec_path, jsonl):
        raise NotImplementedError

    def canary(self, card):
        raise NotImplementedError

    def confirm(self, card, arms, jsonl):
        raise NotImplementedError

    def quality(self, card, arms):
        raise NotImplementedError


def sh_quote(s):
    return "'" + str(s).replace("'", "'\\''") + "'"


class BoxTools(Tools):
    """command builders for the existing box tools (run only with --exec; the PC never runs them)."""
    name = "box"

    def __init__(self, d=P.BOX_D, execute=False):
        self.d, self.execute, self.log = d, execute, []
        self.dry = not execute

    def _sh(self, cmd, timeout):
        self.log.append(cmd)
        if not self.execute:
            return 0
        import subprocess
        return subprocess.run(cmd, shell=True, cwd=self.d, timeout=timeout).returncode

    def screen(self, card, spec_path, jsonl):
        cmd = "python3 %s/hl/ft/hx_driver.py --spec %s --tier screen --reps %d --early-abort-load 0.8 --no-warmup-arm --out %s" % (self.d, sh_quote(spec_path), card["decision"]["starts"], sh_quote(jsonl))
        return self._sh(cmd, 4 * 3600)

    def confirm(self, card, arms, jsonl):
        cmd = "python3 %s/hl/ft/hx_driver.py --spec %s --tier confirm --reps 3 --arms %s --out %s" % (self.d, sh_quote("results/dg/%s.spec.json" % card["id"]), ",".join(arms), sh_quote(jsonl))
        return self._sh(cmd, 4 * 3600)

    def quality(self, card, arms):
        q = card["quality"]
        if q["kind"] == "one-run-cmp":
            self._sh("python3 %s/hl/pf27/pf_cmp.py serve --spec %s --out %s/results/dg/%s.cmp && python3 %s/hl/pf27/pf_cmp.py verdict --spec %s --out %s/results/dg/%s.cmp" % (
                self.d, sh_quote(q["spec"]), self.d, card["id"], self.d, sh_quote(q["spec"]), self.d, card["id"]), 3 * 3600)
        elif q["kind"] == "task-gate":
            self._sh("python3 %s/hl/ft/gate_seq.py run --spec %s" % (self.d, sh_quote(q["spec"])), 3 * 3600)
        else:
            self._sh("python3 %s/hl/ft/dg_run.py parity %s" % (self.d, sh_quote(card["id"])), 3600)
        return {a: "NEEDS-MORE" for a in arms}     # the verdict files are parsed by the box wrapper; the skeleton does not guess

    def canary(self, card):
        self._sh("python3 %s/dg/dg2.py run %s/dg/cards/canary-v1.json" % (self.d, self.d), 3600)
        return {}


class StubTools(Tools):
    """answers from a script dict: {"screen": [records...] | jsonl text, "canary": {"long64k": 641.2}, "confirm": [...], "quality": {"arm": "PASS"}, "screen_rc": 0}."""
    name = "stub"

    def __init__(self, script):
        self.s, self.log = script, []

    def _write(self, jsonl, recs):
        os.makedirs(os.path.dirname(jsonl) or ".", exist_ok=True)
        with open(jsonl, "w") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")

    def screen(self, card, spec_path, jsonl):
        self.log.append("screen " + spec_path)
        self._write(jsonl, self.s["screen"])
        return self.s.get("screen_rc", 0)

    def confirm(self, card, arms, jsonl):
        self.log.append("confirm " + ",".join(arms))
        self._write(jsonl, self.s.get("confirm", self.s["screen"]))
        return 0

    def quality(self, card, arms):
        self.log.append("quality " + ",".join(arms))
        return {a: self.s.get("quality", {}).get(a, "NEEDS-MORE") for a in arms}

    def canary(self, card):
        self.log.append("canary")
        return dict(self.s.get("canary", {}))


# ---------------------------------------------------------------------------------------------------------------- run
def sha1(path):
    try:
        with open(path, "rb") as fh:
            return hashlib.sha1(fh.read()).hexdigest()
    except OSError:
        return None


def box_fingerprint(env):
    fp = {"hostname": None, "kernel": None, "mem_available_gib": env.mem_available_gib(), "nvme_free_gib": env.nvme_free_gib(), "load1": None}
    try:
        fp["hostname"] = os.uname().nodename
        fp["kernel"] = os.uname().release
        fp["load1"] = os.getloadavg()[0]
    except (AttributeError, OSError):
        pass
    if env.facts:
        fp.update({k: v for k, v in env.facts.items() if k in ("hostname", "kernel", "load1", "memlock_kb", "mem_total_gib")})
    return fp


def stored_base_records(card, store, trusted_fields):
    """base-arm records rebuilt from the baseline store (per_start values): the same record shape the harness writes, flagged stored."""
    recs = []
    if BS is None:
        return recs
    try:
        d = json.load(open(os.path.join(store, BS.key_of(trusted_fields) + ".json")))
    except (OSError, ValueError):
        return recs
    base = card["decision"]["base"]
    n = max((len(m.get("per_start", [])) for cs in d["cases"].values() for m in cs.values() if isinstance(m, dict)), default=0)
    for i in range(n):
        rows = []
        for case, ms in d["cases"].items():
            for metric, m in ms.items():
                if isinstance(m, dict) and i < len(m.get("per_start", [])):
                    v = m["per_start"][i]
                    rows += [{"case": case, "pass": k, "decode_tps" if metric == "decode_tps" else "prompt_tps": v} for k in range(3)]
        recs.append({"arm": base, "rep": i, "rows": rows, "engine_start_id": "stored-%d" % i, "stored": True})
    return recs


def verdict_words(card, jsonl):
    dcs = card["decision"]
    late = dcs["base"] + "-late"
    if V is None:
        raise RuntimeError("dg_verdict.py not importable (set DG2_TOOLS to the fasttest directory)")
    return V.run(jsonl, dcs["base"], late, 3000, 7, float(dcs["keep_pct"]), float(dcs["keep_pct_prefill"]), float(dcs["floor_pct"]), dcs.get("floor_pct_store"))


def kill_hits(card, words):
    hits = []
    for k in card["kill"]:
        if "ratio_lt" in k and "arm" in k and "case" in k and k["arm"] in words:
            cs = words[k["arm"]]["cases"]
            key = k["case"] if k["case"] in cs else (k["case"] + ".pf" if (k["case"] + ".pf") in cs else None)
            if key and 1 + cs[key]["pct"] / 100.0 < k["ratio_lt"]:
                hits.append({"arm": k["arm"], "case": k["case"], "effect": k.get("effect", "drop"), "text": k["text"], "observed_ratio": round(1 + cs[key]["pct"] / 100.0, 4)})
    return hits


def run_canary(card, tools, env, cwd, out_dir="results/dg"):
    """canary card: known-answer prefill per arm vs expect +- tolerance_pct.  FAIL = box drift or harness regression (card.canary.fail_means), never a feature."""
    vals = tools.canary(card)
    rows, bad = [], []
    for a in card["arms"]:
        case = (a.get("cases") or [card["cases"][0]["name"]])[0]
        want = (a["expect"].get("prefill_by_case") or {}).get(case) or a["expect"].get("prefill_tps") or a["expect"].get("decode_tps")
        got = vals.get(case)
        tol = a.get("tolerance_pct", 1.0)
        dev = None if got is None else 100.0 * (got - want) / want
        ok = dev is not None and abs(dev) <= tol
        rows.append({"arm": a["name"], "case": case, "expected": want, "measured": got, "deviation_pct": None if dev is None else round(dev, 2), "tolerance_pct": tol, "ok": ok})
        if not ok:
            bad.append("%s %s: %s vs %.1f +-%g%%" % (a["name"], case, "no value" if got is None else "%.1f (%+.2f%%)" % (got, dev), want, tol))
    rec = {"schema": "record/1", "id": card["id"], "card_id": card["id"], "started": time.strftime("%Y-%m-%d %H:%M:%S"), "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
           "rule_text": "canary: measured within +-tolerance of the stored known answer; a FAIL stops feature verdicts (box drift or harness regression)", "steps": [{"step": "canary", "rc": 0, "tool": tools.name}],
           "provenance": {"exe_path": card["engine"]["exe"], "exe_sha1": sha1(env.p(card["engine"]["exe"])), "preset_path": None, "preset_sha1": None, "rocm_root": card["engine"]["rocm_root"],
                          "hipblaslt_key": card["engine"]["hipblaslt_key"], "engine_ref": card["engine"]["ref"], "box": box_fingerprint(env), "card_sha1": hashlib.sha1(json.dumps(card, sort_keys=True).encode()).hexdigest()},
           "arms": [{"name": a["name"], "role": a["role"], "env": a["start_env"], "args": a["start_args"], "request": a["request"]} for a in card["arms"]],
           "cases": [{"arm": r["arm"], "case": r["case"], "metric": "prompt_tps", "n": 1, "value": r["measured"], "pct_vs_base": r["deviation_pct"], "lo": None, "hi": None, "unit": "known-answer deviation"} for r in rows],
           "decisions": {r["arm"]: {"screen": "OK" if r["ok"] else "FAIL", "final": "OK" if r["ok"] else "FAIL"} for r in rows},
           "baseline": {"mode": "none", "key": None, "trusted": None, "reason": "canary"}, "canary": {"rows": rows, "fail_means": card["canary"]["fail_means"] if bad else None, "action": card["canary"]["action"] if bad else None},
           "preflight": {"verdict": "SKIPPED", "counts": {}, "findings": []}, "sources": [], "verdict": "CANARY-FAIL" if bad else "CANARY-OK",
           "why": ("; ".join(bad)) if bad else "all canary arms within tolerance", "minutes": {"estimated": C.estimate(card)["minutes"], "actual": 0.0}}
    path = os.path.join(cwd, out_dir, card["id"] + ".json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    errs = validate_record(rec)
    if errs:
        rec["record_errors"] = errs
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=1)
    rec["_path"] = path
    return rec


def run_card(card, tools, env, cwd, store=None, out_dir="results/dg", preflight=True):
    if all(a["role"] == "canary" for a in card["arms"]):
        return run_canary(card, tools, env, cwd, out_dir)
    t0 = time.time()
    rec = {"schema": "record/1", "id": card["id"], "card_id": card["id"], "started": time.strftime("%Y-%m-%d %H:%M:%S"), "rule_text": RULE_TEXT % (
        card["decision"]["keep_pct"], card["decision"]["keep_pct_prefill"], card["decision"]["floor_pct"]), "steps": [], "sources": []}
    eng = card["engine"]
    pre = card["preflight"]
    preset_path = env.p(pre["harness_tree"] + "/" + pre["preset"]) if pre.get("harness_tree") and pre.get("preset") else None
    rec["provenance"] = {"exe_path": eng["exe"], "exe_sha1": sha1(env.p(eng["exe"])), "preset_path": preset_path, "preset_sha1": sha1(preset_path) if preset_path else None,
                         "rocm_root": eng["rocm_root"], "hipblaslt_key": eng["hipblaslt_key"], "engine_ref": eng["ref"], "box": box_fingerprint(env), "card_sha1": hashlib.sha1(json.dumps(card, sort_keys=True).encode()).hexdigest()}
    rec["arms"] = [{"name": a["name"], "role": a["role"], "env": a["start_env"], "args": a["start_args"], "request": a["request"]} for a in card["arms"]]
    rec["cases"] = []
    rec["decisions"] = {}
    rec["baseline"] = {"mode": "measured", "key": None, "trusted": None, "reason": "base arm measured in this run"}
    rec["canary"] = None

    def finish(v, why):
        rec["verdict"], rec["why"] = v, why
        rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        rec["minutes"] = {"estimated": C.estimate(card)["minutes"], "actual": round((time.time() - t0) / 60.0, 2)}
        path = os.path.join(cwd, out_dir, card["id"] + ".json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        errs = validate_record(rec)
        if errs:
            rec["record_errors"] = errs
        with open(path, "w") as fh:
            json.dump(rec, fh, indent=1)
        rec["_path"] = path
        return rec
    # L0
    if preflight:
        F = P.run(card, env)
        rec["preflight"] = {"verdict": P.verdict(F), "counts": P.summarize(F), "findings": [f.as_dict() for f in F if f.level in ("FAIL", "WARN")]}
        if P.verdict(F) == "FAIL":
            return finish("PREFLIGHT-FAIL", "; ".join(f.msg[:90] for f in F if f.level == "FAIL")[:300])
    else:
        rec["preflight"] = {"verdict": "SKIPPED", "counts": {}, "findings": []}
    spec = to_spec(card)
    spec_path = os.path.join(cwd, out_dir, card["id"] + ".spec.json")
    os.makedirs(os.path.dirname(spec_path), exist_ok=True)
    json.dump(spec, open(spec_path, "w"), indent=1)
    rec["sources"].append(spec_path)
    # baseline store + canary
    base_arm = next(a for a in card["arms"] if a["name"] == card["decision"]["base"])
    stored = []
    if card["baseline"]["use_store"] and store and BS is not None:
        fields = dict(card["baseline"]["key_fields"], exe_sha1=rec["provenance"]["exe_sha1"] or "unknown")
        cv = tools.canary(card)
        rec["canary"] = {"values": cv}
        if cv:
            case = card["cases"][-1]["name"] if card["cases"] else "short"
            metric = "prefill_tps" if card["cases"][-1]["metric"] == "prompt_tps" else "decode_tps"
            ok, med, tol, why = BS.use(store, fields, fields.get("case", case), metric, list(cv.values()))
            rec["baseline"] = {"mode": "stored" if ok else "measured", "key": BS.key_of(fields), "trusted": ok, "reason": why}
            rec["canary"]["trusted"] = ok
            if ok:
                stored = stored_base_records(card, store, fields)
    # L1 screen
    jsonl = os.path.join(cwd, out_dir, card["id"] + ".screen.jsonl")
    rc = tools.screen(card, spec_path, jsonl)
    rec["steps"].append({"step": "screen", "rc": rc, "tool": tools.name})
    rec["sources"].append(jsonl)
    if getattr(tools, "dry", False):
        return finish("NEEDS-MORE", "dry run: the commands were printed, nothing was executed")
    if rc != 0:
        return finish("NEEDS-MORE", "screen stage rc %d: no verdict" % rc)
    if not os.path.exists(jsonl):
        return finish("NEEDS-MORE", "the screen wrote no result file %s" % os.path.basename(jsonl))
    if stored:
        with open(jsonl, "a") as fh:
            for r in stored:
                fh.write(json.dumps(r) + "\n")
    # L2
    words = verdict_words(card, jsonl)
    hits = kill_hits(card, words)
    rec["kill_hits"] = hits
    killed = {h["arm"] for h in hits if h["effect"] == "drop"}
    cand = []
    for arm, w in words.items():
        d = {"screen": w["verdict"], "screen_why": w["why"]}
        for ck, cc in w["cases"].items():
            rec["cases"].append({"arm": arm, "case": ck, "metric": "prompt_tps" if (ck.endswith(".pf") or ck.startswith("long") and not ck.startswith("longdec")) else "decode_tps",
                                 "n": cc["n_units"], "pct_vs_base": round(cc["pct"], 2), "lo": None if cc["lo"] is None else round(cc["lo"], 2), "hi": None if cc["hi"] is None else round(cc["hi"], 2), "unit": "start-median ratio"})
        if arm in killed:
            d["final"] = "DROP"
            d["final_why"] = "kill criterion hit"
        elif w["verdict"] == "DROP":
            d["final"] = "DROP"
        else:
            cand.append(arm)
        rec["decisions"][arm] = d
    if not cand:
        return finish("DROP", "every arm dropped at the screen (no confirm, no quality step)")
    # L3: ONE confirm, then the quality step of the class
    cjsonl = os.path.join(cwd, out_dir, card["id"] + ".confirm.jsonl")
    tools.confirm(card, cand, cjsonl)
    rec["steps"].append({"step": "confirm", "rc": 0, "tool": tools.name})
    rec["sources"].append(cjsonl)
    w2 = verdict_words(card, cjsonl) if os.path.exists(cjsonl) else {}
    keep = []
    for arm in cand:
        v = w2.get(arm, {"verdict": "NEEDS-MORE", "why": "arm missing in the confirm"})
        rec["decisions"][arm].update(confirm=v["verdict"], confirm_why=v["why"])
        if v["verdict"] == "DROP":
            rec["decisions"][arm]["final"] = "DROP"
        elif v["verdict"] == "KEEP-CANDIDATE":
            keep.append(arm)
        else:
            rec["decisions"][arm]["final"] = "NEEDS-MORE"
    if keep:
        qres = tools.quality(card, keep)
        rec["steps"].append({"step": "quality:" + card["quality"]["kind"], "rc": 0, "tool": tools.name})
        for arm in keep:
            w = qres.get(arm, "NEEDS-MORE")
            rec["decisions"][arm]["quality"] = w
            rec["decisions"][arm]["final"] = "KEEP" if w == "PASS" else ("DROP" if w in ("FAIL", "REJECT") else "NEEDS-MORE")
    finals = [d.get("final", "DROP") for d in rec["decisions"].values()]
    v = "KEEP" if "KEEP" in finals else ("NEEDS-MORE" if "NEEDS-MORE" in finals else "DROP")
    return finish(v, "per arm: " + ", ".join("%s=%s" % (a, d.get("final", "DROP")) for a, d in rec["decisions"].items()))


def validate_record(rec):
    sc = json.load(open(os.path.join(HERE, "record.schema.json")))
    return C.check_schema({k: v for k, v in rec.items() if not k.startswith("_")}, sc)


# ---------------------------------------------------------------------------------------------------------------- CLI
def load_cards(paths):
    return [C.load(p) for p in paths]


def env_from(a):
    maps = [tuple(m.split("=", 1)) for m in (a.map or [])]
    facts = json.load(open(a.facts)) if a.facts else None
    return P.Env(a.box, maps, a.logs, facts, getattr(a, "stages", None))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("cards", nargs="*")
    ap.add_argument("--budget-min", type=float, default=300.0)
    ap.add_argument("--ok-over-budget", action="store_true")
    ap.add_argument("--store")
    ap.add_argument("--box", default=P.BOX_D)
    ap.add_argument("--map", action="append")
    ap.add_argument("--facts")
    ap.add_argument("--logs")
    ap.add_argument("--no-preflight", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--stub")
    ap.add_argument("--exec", action="store_true")
    ap.add_argument("--cwd")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        import runpy
        runpy.run_path(os.path.join(HERE, "test_dg2.py"), run_name="__main__")
        return 0
    cards = load_cards(a.cards)
    if a.cmd == "compile":
        for c in cards:
            print(compile_line(c))
        return 0
    if a.cmd == "spec":
        print(json.dumps(to_spec(cards[0]), indent=1))
        return 0
    env = env_from(a)
    if a.cmd == "plan":
        pre = {}
        bad = False
        if not a.no_preflight:
            for c in cards:
                F = P.run(c, env)
                pre[c["id"]] = P.verdict(F)
                bad = bad or P.verdict(F) == "FAIL"
        pl = plan(cards, a.budget_min, a.store)
        if a.json:
            print(json.dumps(pl, indent=1))
        else:
            print(render_plan(pl, cards, pre))
        if bad:
            print("PREFLIGHT FAIL on a card: run `preflight_v2.py CARD --box D -v` and fix before queueing")
            return 1
        if pl["over_budget"] and not a.ok_over_budget:
            return 3
        return 0
    if a.cmd == "run":
        card = cards[0]
        tools = StubTools(json.load(open(a.stub))) if a.stub else BoxTools(a.box, execute=a.exec)
        rec = run_card(card, tools, env, a.cwd or a.box, a.store, preflight=not a.no_preflight)
        print("%s: %s (%s)  record %s" % (card["id"], rec["verdict"], rec.get("why", "")[:160], rec.get("_path")))
        if isinstance(tools, BoxTools) and not a.exec:
            print("dry run: the commands the box run would execute:")
            for l in tools.log:
                print("  " + l[:200])
        return 1 if rec["verdict"] == "PREFLIGHT-FAIL" else (4 if rec["verdict"] == "CANARY-FAIL" else 0)
    ap.error("unknown command")


if __name__ == "__main__":
    sys.exit(main())
