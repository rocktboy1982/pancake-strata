#!/usr/bin/env python3
"""specclass.py - classify the arms of abtest specs: START-TIME (needs its own engine start) vs REQUEST-TIME (can share a start).

    python3 specclass.py SPEC.json|DIR ... [--json out.json]

Engine facts this encodes (read from the engine source 2026-12-06, dev-v0227):
  * every STRATA_* environment variable and every engine --flag is read ONCE per process (lazily at first use): START-TIME.  There is no way to change
    them between two requests.  (engine/include/strata/core/arch_defaults.hpp: "they are read lazily, at first use"; 1369 names in conversation_disk_env.def.)
  * the request line carries a fixed set of keys (engine/src/program/generate.cpp): logit_bias, pen_from, cvec, loop_passes, ckpt, prefill, pin, hold,
    temperature, top_p, top_k, logprobs, allowed, min_p, penalty_*, seed, grammar, pcie_frac, spec_min_p, draft, domain, pipe, aux_cpus, slot_read, ecap, cls.
    Of these only the ones that CHANGE ENGINE BEHAVIOUR for a speed/quality arm matter: pcie_frac, spec_min_p, pipe (prefill_pipe), aux_cpus, ecap
    (needs STRATA_REQUEST_ECAP=1 at start), draft (needs --draft auto = a dual start).
  * the harness (abtest.py "Shared start") already runs arms with identical rendered config in ONE start when an arm carries "request_overrides"
    (SHARE_TUNE: spec_min_p, pcie_frac, prefill_pipe, aux_cpus).  The patched copy adds "mode": "fast"|"exact" (the per-request ECAP: STRATA_REQUEST_ECAP=1).
Classes of an arm against the spec's base arm:
  SAME       identical rendered config (warmup, base, base-late, repeats): shares the base start in share mode
  REQUEST    differs only by request_overrides: shares
  CONVERTIBLE differs only by env/args that have a request-time equivalent (table below): can be rewritten as request_overrides (needs a validation run)
  START      differs by another env / arg / exe / config: its own start
"""
import argparse
import glob
import json
import os
import sys

# env or arg  ->  request_overrides key (value mapping noted).  Only keys the server forwards (SHARE_TUNE) or the patched copy adds.
CONVERT = {
    "STRATA_PCIE_FRAC": "pcie_frac", "--pcie-frac": "pcie_frac",
    "STRATA_PREFILL_PIPE": "prefill_pipe", "--prefill-pipe": "prefill_pipe",
    "STRATA_AUX_CPUS": "aux_cpus", "--aux-cpus": "aux_cpus",
    "--spec-min-p": "spec_min_p", "STRATA_SPEC_MIN_P": "spec_min_p",
    "STRATA_VERIFY_ECAP": "mode", "STRATA_VERIFY_ECAP_MIN_ROWS": "mode",   # per-request ECAP: fast = cap 0 (STRATA_REQUEST_FAST_CAP at start), exact = off
}
START_ONLY_NOTE = "engine reads it once per process"


def rendered(arm, keys=("exe", "env", "args", "config", "drafting")):
    return {k: arm.get(k) for k in keys if k in arm}


def diff(base, arm):
    """(env_diff, args_diff, other_diff) of an arm against the base arm."""
    be, ae = base.get("env") or {}, arm.get("env") or {}
    ba, aa = base.get("args") or {}, arm.get("args") or {}
    ed = sorted(k for k in set(be) | set(ae) if be.get(k) != ae.get(k))
    ad = sorted(k for k in set(ba) | set(aa) if ba.get(k) != aa.get(k))
    od = sorted(k for k in set(base) | set(arm) if k not in ("env", "args", "request_overrides", "note") and base.get(k) != arm.get(k))
    return ed, ad, od


def classify_spec(spec):
    arms = spec.get("arms") or {}
    if not arms:
        return None
    base_name = "base" if "base" in arms else next(iter(arms))
    base = arms[base_name]
    out = []
    for name, arm in arms.items():
        ed, ad, od = diff(base, arm)
        ro = arm.get("request_overrides") or {}
        if not ed and not ad and not od:
            cls = "REQUEST" if ro and ro != (base.get("request_overrides") or {}) else "SAME"
        elif not od and all(k in CONVERT for k in ed + ad):
            cls = "CONVERTIBLE"
        else:
            cls = "START"
        out.append({"arm": name, "class": cls, "env": ed, "args": ad, "other": od, "request_overrides": ro})
    # starts per round with current rules (identical rendered config shares only when share_start is on) vs all-sharing
    keys = {}
    for name, arm in arms.items():
        keys.setdefault(json.dumps(rendered(arm), sort_keys=True), []).append(name)
    conv_keys = {}
    for r in out:
        a = arms[r["arm"]]
        e = dict(a.get("env") or {})
        g = dict(a.get("args") or {})
        if r["class"] == "CONVERTIBLE":
            for k in r["env"]:
                e.pop(k, None)
            for k in r["args"]:
                g.pop(k, None)
        rr = rendered(a)
        rr["env"], rr["args"] = e, g
        conv_keys.setdefault(json.dumps(rr, sort_keys=True), []).append(r["arm"])
    return {"base": base_name, "arms": out, "n_arms": len(arms), "starts_unshared": len(arms), "starts_share_now": len(keys), "starts_share_ext": len(conv_keys),
            "share_start_flag": bool(spec.get("share_start")), "reps": spec.get("reps"), "cases": spec.get("cases")}


def collect(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, fs in os.walk(p):
                files += [os.path.join(root, f) for f in fs if f.endswith(".json")]
        else:
            files += glob.glob(p)
    return sorted(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--json")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    tot = {"SAME": 0, "REQUEST": 0, "CONVERTIBLE": 0, "START": 0}
    s_un = s_now = s_ext = 0
    rows = []
    for f in collect(a.paths):
        try:
            spec = json.load(open(f))
        except (OSError, ValueError):
            continue
        if not isinstance(spec, dict) or not isinstance(spec.get("arms"), dict):
            continue
        r = classify_spec(spec)
        if not r:
            continue
        c = {k: sum(1 for x in r["arms"] if x["class"] == k) for k in tot}
        for k in tot:
            tot[k] += c[k]
        s_un += r["starts_unshared"]
        s_now += r["starts_share_now"]
        s_ext += r["starts_share_ext"]
        rows.append({"file": f, **{k: r[k] for k in ("n_arms", "starts_unshared", "starts_share_now", "starts_share_ext", "share_start_flag")}, "classes": c})
        if a.v or c["REQUEST"] or c["CONVERTIBLE"]:
            print("%-60s arms %2d  SAME %2d REQUEST %2d CONVERTIBLE %2d START %2d | starts/round: separate %2d, share-now %2d, share-ext %2d%s" % (
                os.path.basename(f)[:60], r["n_arms"], c["SAME"], c["REQUEST"], c["CONVERTIBLE"], c["START"], r["starts_unshared"], r["starts_share_now"], r["starts_share_ext"],
                "  [share_start on]" if r["share_start_flag"] else ""))
    print("specs %d: arms SAME %d, REQUEST %d, CONVERTIBLE %d, START %d (START = %.0f%% of arms); engine starts per round: one per arm %d, share (identical config) %d, "
          "share + convertible %d" % (len(rows), tot["SAME"], tot["REQUEST"], tot["CONVERTIBLE"], tot["START"],
                                      100 * tot["START"] / max(1, sum(tot.values())), s_un, s_now, s_ext))
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
