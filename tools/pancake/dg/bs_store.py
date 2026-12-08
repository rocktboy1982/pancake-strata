#!/usr/bin/env python3
"""bs_store.py - PROPOSED baseline store (design reference + selftest; NOT installed anywhere).

One small JSON per key under results/baselines/<key>.json, written by a stage when its base/ref arm produced GOOD starts
(clean, not slow-regime, not discarded, ROCm 10.2, proofs ok); read by a stage that runs with --use-stored-base.

key = sha1 of canonical JSON of: exe_sha1, arm config signature (env minus log paths, args, preset sha1), pack file (path+size+mtime),
      runtime (/opt/rocm/core-10.2 only), harness driver sha1, case definition (name, prompt sha1, gen tokens), box_policy_id.
value = {key_fields, case: {metric: {per_start: [...], median, spread_pct, n_good}}, text_hash, date, stage, canary_ref}

use(store, key, canary_values): stored baseline is TRUSTED only if every canary value is within tol of the stored median:
      tol = max(3 * stored spread_pct, floor)   floor: prefill 1.0 %, decode(short/edit) 3.0 %; long-context decode is NOT stored (CV 5-10 %: measured).
Usage:  python3 bs_store.py selftest
"""
import hashlib, json, os, statistics, sys

FLOOR = {"prefill_tps": 1.0, "decode_tps": 3.0}


def key_of(fields):
    return hashlib.sha1(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def put(root, fields, case, metric, per_start, stage, date, text_hash=None):
    os.makedirs(root, exist_ok=True)
    k = key_of(fields)
    p = os.path.join(root, k + ".json")
    try:
        d = json.load(open(p))
    except (OSError, ValueError):
        d = {"fields": fields, "cases": {}, "stage": stage, "date": date}
    med = statistics.median(per_start)
    spread = (max(per_start) - min(per_start)) / med * 100 if len(per_start) > 1 else None
    d["cases"].setdefault(case, {})[metric] = {"per_start": per_start, "median": med, "spread_pct": spread, "n_good": len(per_start)}
    if text_hash:
        d["cases"][case]["text_hash"] = text_hash
    d["stage"], d["date"] = stage, date
    json.dump(d, open(p, "w"), indent=1)
    return k


def use(root, fields, case, metric, canary_values):
    """returns (trusted, stored_median, tol_pct, reason)"""
    p = os.path.join(root, key_of(fields) + ".json")
    try:
        d = json.load(open(p))
        m = d["cases"][case][metric]
    except (OSError, ValueError, KeyError):
        return False, None, None, "no stored baseline for this key"
    if fields.get("runtime") != "/opt/rocm/core-10.2":
        return False, m["median"], None, "runtime is not 10.2"
    tol = max(3 * (m["spread_pct"] or 0), FLOOR[metric])
    worst = max(abs(v - m["median"]) / m["median"] * 100 for v in canary_values)
    if worst <= tol:
        return True, m["median"], tol, "canary within tolerance (worst %.2f%% <= %.2f%%)" % (worst, tol)
    return False, m["median"], tol, "canary OUTSIDE tolerance (worst %.2f%% > %.2f%%): box state differs, rerun the base arm" % (worst, tol)


def selftest():
    import tempfile
    root = tempfile.mkdtemp()
    f = {"exe_sha1": "c542b266669a", "arm": {"env": {"STRATA_DECODE_TIMING": "1"}, "args": {"--mtp": "2", "--max-context": "131072"}},
         "pack": "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf", "runtime": "/opt/rocm/core-10.2", "case": "long64k"}
    # real values: ft-q36-p1 base 641.0 (12-06 09:11), s1q36res base 641.0 (11:10), ft-q36-p1b base 640.8 (11:33)
    put(root, f, "long64k", "prefill_tps", [641.0, 641.0], "ft-q36-p1+s1q36res", "2026-12-06")
    print(use(root, f, "long64k", "prefill_tps", [640.8]))        # trusted
    print(use(root, f, "long64k", "prefill_tps", [588.1]))        # the unclean s1q36fl start (foreign CPU 11 %, reclaim 3.6): rejected
    f2 = dict(f, runtime="/opt/rocm/core-10.0")
    print(use(root, f2, "long64k", "prefill_tps", [641.0]))       # wrong runtime: no entry
    assert use(root, f, "long64k", "prefill_tps", [640.8])[0] and not use(root, f, "long64k", "prefill_tps", [588.1])[0]
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    else:
        print(__doc__)
