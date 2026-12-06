#!/usr/bin/env python3
"""card.py - FEATURE CARD loader / validator / planner helpers (testing v2).  stdlib only, no GPU, reads files only.

One functionality = one card (JSON, schema card.schema.json).  The card replaces a bespoke stage script: arms, cases, decision rule, kill criteria, quality step,
baseline key, expected minutes and the proofs of every arm live in ONE file that preflight_v2.py checks and dg2.py plans / runs.

    python3 card.py validate CARD.json [...]      schema + semantic checks, exit 1 on any error
    python3 card.py groups   CARD.json            the engine starts the card needs (request-time arms folded into one start)
    python3 card.py minutes  CARD.json            expected minutes computed from the card's expect.* rates (labelled) next to the declared estimate
    python3 card.py selftest

Library:  load(path) -> card dict (raises CardError);  validate(card) -> [error strings];  start_groups(card);  estimate(card, rates=None);  stage_line(card, d).
Rules enforced beyond the schema (each one is a void/waste class seen on 2026-12-05/06, see README-testv2.txt):
  * exactly one base arm (canary cards: only canary arms); decision.base names it; kill[].arm / case name existing arms / cases;
  * every STRATA_* env name matches ^STRATA_[A-Z0-9_]+$; no env/arg key duplicated case-insensitively inside an arm; no arm carries a ROCm 10.0 path;
  * every proof regex compiles; a candidate arm has at least one proof regex (an arm without proof cannot be shown to have acted: INERT is invisible);
  * class vs quality: E0 -> parity or one-run-cmp; E1 / lossy -> one-run-cmp or task-gate (never none, never silence);
  * every expect.* number carries a source label MEASURED / ESTIMATE / UNVERIFIED (schema pattern) and the declared estimate is within 2x of the computed one (else error: a stale estimate).
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA_PATH = os.path.join(HERE, "card.schema.json")

# rates of the box, MEASURED (tl3_report 2026-12-05..06: per engine start mean load 33 s, between starts 10 s settle, warm-up 2 s from the engine logs "warmed up in 1.6 s")
DEFAULT_RATES = {"load_s": 33.0, "between_s": 10.0, "warm_s": 2.0, "hdd_cold_load_s": 175.0, "first_token_overhead_s": 1.0,
                 "source": "MEASURED: fasttest/reports/tl3_report.txt (load 33 s, between 10 s), engine logs (warmed up 1.6-2.1 s), tfa-q36q6 cold HDD load 175-180 s"}
ENV_RE = re.compile(r"^STRATA_[A-Z0-9_]+$")


class CardError(Exception):
    pass


# ---------------------------------------------------------------- a small JSON-schema subset (type, enum, const, required, properties, additionalProperties, items, minItems, minimum, maximum, pattern, minLength)
def _type_ok(v, t):
    if t == "object":
        return isinstance(v, dict)
    if t == "array":
        return isinstance(v, list)
    if t == "string":
        return isinstance(v, str)
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == "boolean":
        return isinstance(v, bool)
    if t == "null":
        return v is None
    return True


def check_schema(v, sc, path="$"):
    errs = []
    if "const" in sc and v != sc["const"]:
        errs.append("%s: must be %r" % (path, sc["const"]))
    if "enum" in sc and v not in sc["enum"]:
        errs.append("%s: %r not in %s" % (path, v, sc["enum"]))
    t = sc.get("type")
    if t is not None:
        ts = t if isinstance(t, list) else [t]
        if not any(_type_ok(v, x) for x in ts):
            return errs + ["%s: expected %s, got %s" % (path, "/".join(ts), type(v).__name__)]
    if isinstance(v, dict):
        for k in sc.get("required", []):
            if k not in v:
                errs.append("%s: missing required field %r" % (path, k))
        props = sc.get("properties", {})
        for k, x in v.items():
            if k in props:
                errs += check_schema(x, props[k], "%s.%s" % (path, k))
            elif sc.get("additionalProperties") is False:
                errs.append("%s: unknown field %r" % (path, k))
    if isinstance(v, list):
        if len(v) < sc.get("minItems", 0):
            errs.append("%s: needs at least %d items" % (path, sc["minItems"]))
        if "items" in sc:
            for i, x in enumerate(v):
                errs += check_schema(x, sc["items"], "%s[%d]" % (path, i))
    if isinstance(v, str):
        if "pattern" in sc and not re.search(sc["pattern"], v):
            errs.append("%s: %r does not match %s" % (path, v[:60], sc["pattern"]))
        if len(v) < sc.get("minLength", 0):
            errs.append("%s: shorter than %d" % (path, sc["minLength"]))
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if "minimum" in sc and v < sc["minimum"]:
            errs.append("%s: %s below minimum %s" % (path, v, sc["minimum"]))
        if "maximum" in sc and v > sc["maximum"]:
            errs.append("%s: %s above maximum %s" % (path, v, sc["maximum"]))
    return errs


def load_schema():
    with open(SCHEMA_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def load(path):
    try:
        with open(path, encoding="utf-8") as fh:
            card = json.load(fh)
    except (OSError, ValueError) as e:
        raise CardError("%s: cannot read card: %s" % (path, e))
    errs = validate(card)
    if errs:
        raise CardError("%s: %d error(s): %s" % (path, len(errs), "; ".join(errs[:6])))
    return card


def _dupe_keys(d):
    seen = {}
    for k in d:
        seen.setdefault(k.lower().lstrip("-"), []).append(k)
    return [v for v in seen.values() if len(v) > 1]


def validate(card):
    """schema + semantic errors (list of strings, empty = valid)."""
    errs = check_schema(card, load_schema())
    if errs:
        return errs
    arms = card["arms"]
    names = [a["name"] for a in arms]
    if len(set(names)) != len(names):
        errs.append("arm names are not unique")
    roles = [a["role"] for a in arms]
    canary = roles.count("canary") == len(roles)
    if canary:
        pass
    else:
        if roles.count("base") != 1:
            errs.append("exactly one arm needs role 'base' (found %d)" % roles.count("base"))
        if "canary" in roles:
            errs.append("canary arms only belong in a canary card")
        if card["decision"]["base"] not in names:
            errs.append("decision.base %r is not an arm" % card["decision"]["base"])
        elif arms[names.index(card["decision"]["base"])]["role"] != "base":
            errs.append("decision.base %r does not have role base" % card["decision"]["base"])
    cnames = [c["name"] for c in card["cases"]]
    for a in arms:
        for k in a["start_env"]:
            if k.startswith("STRATA_") and not ENV_RE.match(k):
                errs.append("arm %s: env name %r is malformed" % (a["name"], k))
        for label, d in (("start_env", a["start_env"]), ("start_args", a["start_args"])):
            for dup in _dupe_keys(d):
                errs.append("arm %s: duplicate %s keys %s" % (a["name"], label, dup))
        blob = json.dumps(a)
        for bad in ("core-10.0", "rocm-10.0"):
            if bad in blob:
                errs.append("arm %s: carries a ROCm 10.0 path (%s)" % (a["name"], bad))
        for rx in a["proof"]:
            try:
                re.compile(rx)
            except re.error as e:
                errs.append("arm %s: proof regex does not compile (%s): %s" % (a["name"], e, rx[:50]))
        if a["role"] == "candidate" and not a["proof"]:
            errs.append("arm %s: a candidate needs a proof regex (otherwise an inert arm cannot be seen)" % a["name"])
        if a["role"] != "canary" and not (a["expect"].get("prefill_tps") or a["expect"].get("prefill_by_case") or a["expect"].get("decode_tps")):
            errs.append("arm %s: expect needs prefill_tps or decode_tps (the minutes estimate is computed from it)" % a["name"])
    for k in card["kill"]:
        if "arm" in k and k["arm"] not in names:
            errs.append("kill criterion names unknown arm %r" % k["arm"])
        if "case" in k and k["case"] not in cnames:
            errs.append("kill criterion names unknown case %r" % k["case"])
    q = card["quality"]["kind"]
    cl = card["class"]
    if not canary:
        if cl == "E0" and q not in ("parity", "one-run-cmp"):
            errs.append("class E0 needs quality parity or one-run-cmp (got %s)" % q)
        if cl in ("E1", "lossy") and q not in ("one-run-cmp", "task-gate"):
            errs.append("class %s needs quality one-run-cmp or task-gate (got %s)" % (cl, q))
        if q in ("one-run-cmp", "task-gate", "parity") and not card["quality"].get("tool"):
            errs.append("quality %s needs a tool" % q)
    if not errs:
        calc = estimate(card)["minutes"]
        decl = card["estimate"]["minutes"]
        if decl > 2 * calc or calc > 2 * decl:
            errs.append("declared estimate %.0f min is off the computed %.0f min by more than 2x" % (decl, calc))
    return errs


# ---------------------------------------------------------------- planner helpers
def _start_sig(card, arm):
    return json.dumps([card["engine"]["exe"], arm["start_env"], arm["start_args"]], sort_keys=True)


def start_groups(card):
    """list of engine starts: arms with identical exe + start env + start args share ONE start (request-time differences are applied per request)."""
    groups, order = {}, []
    for a in card["arms"]:
        s = _start_sig(card, a)
        if s not in groups:
            groups[s] = []
            order.append(s)
        groups[s].append(a["name"])
    return [{"arms": groups[s], "start_env": next(a for a in card["arms"] if a["name"] == groups[s][0])["start_env"],
             "shared": len(groups[s]) > 1} for s in order]


def arm_seconds(card, arm):
    """seconds of the measured cases of one arm for ONE pass set (a start): prefill by prompt tokens / expected prefill rate, decode by gen tokens / expected decode rate."""
    sec = 0.0
    for c in card["cases"]:
        if arm.get("cases") and c["name"] not in arm["cases"]:
            continue
        passes = c.get("passes", 1)
        pt, gt = c.get("prompt_tokens", 0), c.get("gen_tokens", 0)
        e = arm["expect"]
        pf = (e.get("prefill_by_case") or {}).get(c["name"]) or e.get("prefill_tps")
        if pt and pf:
            sec += passes * pt / pf
        if gt and e.get("decode_tps"):
            sec += passes * gt / e["decode_tps"]
    return sec


def estimate(card, rates=None, hdd_first=None):
    """minutes = sum over engine starts [load + warm + between + cases] x decision.starts (+ the late base start) + quality minutes.  Every input is a labelled number of the card / the rates table."""
    r = dict(DEFAULT_RATES, **(card["estimate"].get("rates") or {}), **(rates or {}))
    arms = {a["name"]: a for a in card["arms"]}
    starts = card["decision"]["starts"]
    items = []
    total = 0.0
    hdd = card["model"].get("on_hdd_ok") if hdd_first is None else hdd_first
    for gi, g in enumerate(start_groups(card)):
        load = r["load_s"]
        sec_cases = sum(arm_seconds(card, arms[n]) for n in g["arms"])
        n_start = starts
        s = n_start * (load + r["warm_s"] + r["between_s"]) + n_start * sec_cases
        if hdd and gi == 0:
            s += r["hdd_cold_load_s"] - load       # the first start reads the HDD cold
        items.append({"arms": g["arms"], "starts": n_start, "seconds": round(s, 1)})
        total += s
    if card["decision"].get("late_base"):
        base = arms[card["decision"]["base"]]
        s = r["load_s"] + r["warm_s"] + r["between_s"] + arm_seconds(card, base)
        items.append({"arms": [base["name"] + "-late"], "starts": 1, "seconds": round(s, 1)})
        total += s
    q = card["quality"].get("minutes", 0.0) * 60.0
    if q:
        items.append({"arms": ["quality:" + card["quality"]["kind"]], "starts": 0, "seconds": round(q, 1)})
        total += q
    return {"minutes": round(total / 60.0, 1), "items": items, "rates": r["source"]}


def stage_line(card, d="/home/dan/clone-of-d/pancake-box/leads-test", quiet=1):
    """the queue line a card compiles to (name|quiet|command): the existing waiter / qinstall path, nothing new on the box.  No gate word appears on the line."""
    name = "dg-" + card["id"]
    runner = (card["preflight"].get("stage") or {}).get("runner", "nb102/rd_run.sh")
    cmd = ("RD_STAGE=%s RD_LABEL=%s sh %s/" + runner + " %s python3 %s/dg/dg2.py run %s/dg/cards/%s.json") % (name, name, d, card["engine"]["build"], d, d, card["id"])
    return "%s|%d|%s" % (name, quiet, cmd)


def main(argv):
    if len(argv) < 2 or argv[1] == "selftest":
        return selftest()
    cmd = argv[1]
    rc = 0
    for p in argv[2:]:
        try:
            c = load(p)
        except CardError as e:
            print("INVALID", e)
            rc = 1
            continue
        if cmd == "validate":
            print("OK %s (%s, %d arms, %d cases, class %s, quality %s)" % (c["id"], os.path.basename(p), len(c["arms"]), len(c["cases"]), c["class"], c["quality"]["kind"]))
        elif cmd == "groups":
            for i, g in enumerate(start_groups(c)):
                print("start %d: arms %s%s" % (i + 1, ",".join(g["arms"]), " (shared start)" if g["shared"] else ""))
        elif cmd == "minutes":
            e = estimate(c)
            print("%s: computed %.1f min, declared %.1f min (%s)" % (c["id"], e["minutes"], c["estimate"]["minutes"], c["estimate"]["basis"][:70]))
    return rc


def selftest():
    import copy
    base = {"schema": "card/1", "id": "t-card", "title": "selftest card", "class": "E0",
            "model": {"name": "m", "kind": "q36", "pack": "/p.gguf"},
            "engine": {"build": "build-dev27-102", "exe": "/x/strata", "ref": "dev-v0227@abc", "rocm_root": "/opt/rocm/core-10.2", "hipblaslt_key": "100500"},
            "arms": [{"name": "def", "role": "base", "start_env": {}, "start_args": {"--mtp": "2"}, "request": {}, "proof": [], "expect": {"prefill_tps": 600.0, "decode_tps": 100.0, "source": "MEASURED: x"}},
                     {"name": "feat", "role": "candidate", "start_env": {"STRATA_Q36_FA": "1"}, "start_args": {"--mtp": "2"}, "request": {}, "proof": ["FA=1"], "expect": {"prefill_tps": 900.0, "source": "ESTIMATE: y"}}],
            "cases": [{"name": "long32k", "metric": "prompt_tps", "prompt_tokens": 31000, "gen_tokens": 32}],
            "decision": {"rule": "owner-2026-12-06", "base": "def", "keep_pct": 5, "keep_pct_prefill": 10, "floor_pct": -3, "interval": "lower>0", "starts": 2, "late_base": True},
            "kill": [{"text": "feat below +3% at long32k in two clean pairs", "arm": "feat", "case": "long32k"}],
            "quality": {"kind": "parity", "tool": "pf_cmp"}, "baseline": {"use_store": True, "key_fields": {"case": "long32k"}},
            "estimate": {"minutes": 8, "basis": "selftest"}, "preflight": {}, "sources": ["spec-x"]}
    assert validate(base) == [], validate(base)
    e = estimate(base)
    assert 5 < e["minutes"] < 20, e
    # semantic failures, one by one
    def bad(mut, frag):
        c = copy.deepcopy(base)
        mut(c)
        errs = validate(c)
        assert any(frag in x for x in errs), (frag, errs)
    bad(lambda c: c["arms"][1].update(role="base"), "exactly one arm")
    bad(lambda c: c["arms"][1].update(proof=[]), "needs a proof regex")
    bad(lambda c: c["arms"][1]["proof"].append("(unclosed"), "does not compile")
    bad(lambda c: c["arms"][1]["start_env"].update(STRATA_x="1"), "malformed")
    bad(lambda c: c["arms"][1]["start_args"].update({"--MTP": "3"}), "duplicate")
    bad(lambda c: c["arms"][0]["start_env"].update(L="/opt/rocm/core-10.0/lib"), "ROCm 10.0")
    bad(lambda c: c["arms"][1]["expect"].update(source="whatever"), "does not match")
    bad(lambda c: c.update(**{"class": "lossy"}), "needs quality one-run-cmp")
    bad(lambda c: c["kill"][0].update(arm="nope"), "unknown arm")
    bad(lambda c: c["estimate"].update(minutes=90), "off the computed")
    bad(lambda c: c.pop("sources"), "missing required field 'sources'")
    bad(lambda c: c["engine"].update(rocm_root="/opt/rocm/core-10.0"), "must be")
    bad(lambda c: c["engine"].update(build="build-dev27"), "does not match")
    g = start_groups(base)
    assert len(g) == 2 and not g[0]["shared"]
    c2 = copy.deepcopy(base)
    c2["arms"][1]["start_env"] = {}
    c2["arms"][1]["request"] = {"mode": "fast"}
    assert len(start_groups(c2)) == 1 and start_groups(c2)[0]["shared"]      # request-time arm folded into one start
    assert stage_line(base).startswith("dg-t-card|1|RD_STAGE=dg-t-card")
    for w in ("abtest", "strata", "ctest", "ninja", "cmake", "clang", "bench-", "quality_gate", "server.py", "force_check", "replay_turns", "build.sh", "smoke.py", "task_gate"):
        assert w not in stage_line(base), w
    print("card selftest OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
