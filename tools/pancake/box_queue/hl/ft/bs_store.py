#!/usr/bin/env python3
"""bs_store.py - the BASELINE STORE (write side + canary read side).  stdlib only, no GPU, no engine.  PC-written 2026-12-06, owner click 2026-12-06.

One JSON per key under ROOT (default $D/results/baselines):  ROOT/<key>.json
  key = sha1[:16] of the canonical JSON of {pack, build, exe_sha1, arm_sha1, case, metric}
        pack = model / pack name, build = build dir name (build-dev27-102), exe_sha1 = sha1 of the executable,
        arm_sha1 = sha1 of (preset sha1 + arm env/args) ('' for the seeded rows: the arm definition was not recorded then), case, metric (prefill_tps | decode_tps).
  value = {fields, entries: [{values, n_starts, date, source_stage, clean, slow, regime, fingerprint, runtime, exe_sha1, nonfinite, source}], values (pooled),
           median, spread_pct (max-min over median), n_starts, canary_eligible, note}

WRITE (never overwrites an entry: a second put ADDS an entry, the pooled median / spread are recomputed; the seed skips an existing key):
  put            one stage's post step:   bs_store.py put --pack P --build B --exe EXE|--exe-sha1 H --case C --metric M --values a,b,c --stage S --clean yes --rd-binary FILE|--runtime R
  put-from-jsonl the coordinator, by hand, for ANY finished ft / s1 / pf stage (nothing in the stage is patched):
                 bs_store.py put-from-jsonl JSONL --spec SPEC --arm ARM --pack P --build B --exe EXE --stage S [--rd-binary FILE] [--engine-log FILE] [--dry-run]
  seed           bs_store.py seed --inventory usable_baselines.csv --exe-sha1 build=hex ... --bin-sha256 build=hex ...   (Qwen3.6 + Ornith default arms only)
VALIDITY (put refuses with 'REJECT <rule>', rc 3; put-from-jsonl prints the same per case and stores the rest):
  R1 ROCm 10.2 only (runtime must read /opt/rocm/core-10.2: --runtime, or the 'runtime=' of the rd-binary header the shim wrote)
  R2 clean starts only (clean yes; the jsonl path drops clean=False, regime-discarded and slow starts)
  R3 a Qwen4 start with a non-finite event is rejected (--nonfinite N > 0, or 'non-finite' in --engine-log)
  R4 IQ2_XS decode (decode_tps on an IQ2_XS pack) is not stored before ftval1 has run: state/ftval1.done must exist ($BS_STATE_DIR or $D/state)
  R5 long-context decode (longdec*, long<N>k decode) is noisy (CV 5-12 %, measured): refused unless --allow-noisy; stored with canary_eligible false
READ (canary):  bs_store.py check --canary v1[,v2] [--retry v] --pack P --build B --exe EXE|--exe-sha1 H --case C --metric M [--arm-sha1 H]
  tolerance = max(3 x measured spread_pct, floor)  floor: prefill 1.0 %, decode 3.0 %.  One canary start; outside the tolerance -> ONE retry start; outside again -> DRIFT.
  rc 0 TRUSTED | 12 RETRY (first canary outside, no --retry given: run one more start and call again) | 10 DRIFT (both outside) | 11 NO-BASELINE | 13 NOT-ELIGIBLE (n < 2: the spread is not measured, or long decode)
Other: list [--root R], selftest.
"""
import argparse, csv, hashlib, json, os, re, statistics, sys, time

D = os.environ.get("BS_D", "/home/dan/clone-of-d/pancake-box/leads-test")
DEFAULT_ROOT = os.environ.get("BS_ROOT", D + "/results/baselines")
RUNTIME_OK = "/opt/rocm/core-10.2"
FLOOR = {"prefill_tps": 1.0, "decode_tps": 3.0}
METRICS = ("prefill_tps", "decode_tps")


def sha1_file(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def key_fields(pack, build, exe_sha1, arm_sha1, case, metric):
    return {"pack": pack, "build": build, "exe_sha1": exe_sha1, "arm_sha1": arm_sha1 or "", "case": case, "metric": metric}


def key_of(f):
    return hashlib.sha1(json.dumps(f, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def is_long_decode(case, metric):
    return metric == "decode_tps" and bool(re.match(r"^long", case))


def pool(entries):
    vals = [v for e in entries for v in e["values"]]
    med = statistics.median(vals)
    spread = (max(vals) - min(vals)) / med * 100 if len(vals) > 1 and med else None
    return vals, med, spread


# ------------------------------------------------------------------ box state fingerprint (best effort, Linux only)
def fingerprint():
    fp = {"free_2mib_blocks": None, "min_free_kbytes": None, "kcompactd_ticks": None}
    try:
        n = 0
        for l in open("/proc/buddyinfo"):
            c = l.split("zone", 1)[1].split()[1:]
            n += sum(int(x) << (o - 9) for o, x in enumerate(c) if o >= 9)
        fp["free_2mib_blocks"] = n
    except (OSError, IndexError, ValueError):
        pass
    try:
        fp["min_free_kbytes"] = int(open("/proc/sys/vm/min_free_kbytes").read().strip())
    except (OSError, ValueError):
        pass
    try:
        t = 0
        for pid in os.listdir("/proc"):
            if pid.isdigit():
                try:
                    st = open("/proc/%s/stat" % pid).read()
                except OSError:
                    continue
                comm = st[st.index("(") + 1: st.rindex(")")]
                if comm.startswith("kcompactd"):
                    f = st[st.rindex(")") + 2:].split()
                    t += int(f[11]) + int(f[12])
        fp["kcompactd_ticks"] = t
    except (OSError, ValueError, IndexError):
        pass
    return fp


# ------------------------------------------------------------------ validity
def runtime_of(a):
    if getattr(a, "runtime", None):
        return a.runtime
    p = getattr(a, "rd_binary", None)
    if p and os.path.exists(p):
        m = re.search(r"runtime=(\S+)", open(p, errors="replace").read())
        if m:
            return m.group(1)
    return None


def state_dir():
    return os.environ.get("BS_STATE_DIR", D + "/state")


def reject_reason(pack, case, metric, runtime, clean, nonfinite, allow_noisy):
    if runtime != RUNTIME_OK:
        return "R1 runtime is %r, only %s is stored" % (runtime, RUNTIME_OK)
    if not clean:
        return "R2 not a clean start (only clean starts are stored)"
    if nonfinite and re.search(r"qwen-?4|q4[-_ ]?lite|qwen4", pack, re.I):
        return "R3 Qwen4 start with %s non-finite event(s)" % nonfinite
    if metric == "decode_tps" and re.search(r"iq2_?xs", pack, re.I) and not os.path.exists(os.path.join(state_dir(), "ftval1.done")):
        return "R4 IQ2_XS decode is not stored before ftval1 has run (no state/ftval1.done)"
    if is_long_decode(case, metric) and not allow_noisy:
        return "R5 long-context decode is noisy (CV 5-12 %%), not stored without --allow-noisy"
    if metric not in METRICS:
        return "metric must be prefill_tps or decode_tps"
    return None


# ------------------------------------------------------------------ store
def load(root, k):
    try:
        return json.load(open(os.path.join(root, k + ".json"), encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save(root, k, d):
    os.makedirs(root, exist_ok=True)
    p = os.path.join(root, k + ".json")
    json.dump(d, open(p + ".tmp", "w", encoding="utf-8", newline="\n"), indent=1)
    os.replace(p + ".tmp", p)


def store(root, f, entry, allow_noisy=False, seeded=False):
    """add an entry to the record of key f; returns (key, status).  Never removes an entry."""
    k = key_of(f)
    d = load(root, k)
    eid = hashlib.sha1(json.dumps([entry["source_stage"], entry["values"], entry.get("date")], sort_keys=True).encode()).hexdigest()[:12]
    entry["id"] = eid
    if d is None:
        d = {"fields": f, "entries": []}
    elif seeded:
        return k, "exists (seed never overwrites)"
    if any(e.get("id") == eid for e in d["entries"]):
        return k, "duplicate entry (same stage + values + date): not added"
    d["entries"].append(entry)
    d["values"], d["median"], d["spread_pct"] = pool(d["entries"])
    d["n_starts"] = len(d["values"])
    long_dec = is_long_decode(f["case"], f["metric"])
    d["canary_eligible"] = d["n_starts"] >= 2 and not long_dec
    d["note"] = ("long-context decode: noisy, not canary-eligible" if long_dec else "n < 2: spread not measured, not canary-eligible" if d["n_starts"] < 2 else "")
    save(root, k, d)
    return k, "stored (n=%d median=%.4g spread=%s)" % (d["n_starts"], d["median"], "%.2f%%" % d["spread_pct"] if d["spread_pct"] is not None else "n/a")


def make_entry(values, stage, runtime, exe_sha1, clean=True, nonfinite=0, source="stage", date=None, fp=None, regime=None):
    return {"values": [float(v) for v in values], "n_starts": len(values), "date": date or time.strftime("%Y-%m-%d %H:%M:%S"), "source_stage": stage,
            "clean": bool(clean), "slow": False, "regime": regime or {"clean_only": True}, "fingerprint": fp if fp is not None else fingerprint(), "runtime": runtime,
            "exe_sha1": exe_sha1, "nonfinite": int(nonfinite or 0), "source": source}


def exe_info(a):
    sha, build = getattr(a, "exe_sha1", None), getattr(a, "build", None)
    if getattr(a, "exe", None):
        if not sha:
            sha = sha1_file(a.exe)
        if not build:
            build = os.path.basename(os.path.dirname(os.path.abspath(a.exe)))
    return sha, build


def yes(s):
    return str(s).lower() in ("1", "yes", "y", "true")


def cmd_put(a):
    sha, build = exe_info(a)
    if not sha or not build:
        print("put: need --exe or --exe-sha1 + --build"); return 2
    rt = runtime_of(a)
    vals = [float(x) for x in a.values.split(",") if x]
    why = reject_reason(a.pack, a.case, a.metric, rt, yes(a.clean), a.nonfinite, a.allow_noisy)
    if why:
        print("REJECT %s: %s %s %s" % (why, a.pack, a.case, a.metric)); return 3
    f = key_fields(a.pack, build, sha, a.arm_sha1, a.case, a.metric)
    entry = make_entry(vals, a.stage, rt, sha, True, a.nonfinite, "stage", a.date)
    if a.refcache_key:
        entry["refcache_key"] = a.refcache_key
    k, st = store(a.root, f, entry)
    print("bs_store put %s %s %s %s: %s" % (k, a.case, a.metric, a.stage, st))
    return 0


def metric_of(case):
    return "prefill_tps" if (case.startswith("long") and not case.startswith("longdec")) else "decode_tps"


def cmd_put_from_jsonl(a):
    sha, build = exe_info(a)
    if not sha or not build:
        print("put-from-jsonl: need --exe or --exe-sha1 + --build"); return 2
    rt = runtime_of(a)
    arm = a.arm
    nonfinite = 0
    if a.engine_log and os.path.exists(a.engine_log):
        nonfinite = len(re.findall(r"non-?finite", open(a.engine_log, errors="replace").read(), re.I))
    per = {}                                    # case -> [start value]
    nrec = nclean = 0
    for l in open(a.jsonl, encoding="utf-8", errors="replace"):
        l = l.strip()
        if not l.startswith("{"):
            continue
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if r.get("arm") != arm:
            continue
        nrec += 1
        reg = r.get("regime") or {}
        if r.get("clean") is False or reg.get("discarded") or reg.get("slow"):
            continue
        nclean += 1
        byc = {}
        for x in r.get("rows") or []:
            byc.setdefault(x.get("case"), []).append(x)
        for c, xs in byc.items():
            v = [x.get("prompt_tps" if metric_of(c) == "prefill_tps" else "decode_tps") for x in xs]
            v = [float(y) for y in v if isinstance(y, (int, float))]
            if len(v) > 1:
                v = v[1:]                       # the first request of a start pays the cold state (pf_verdict screen1 rule)
            if v:
                per.setdefault(c, []).append(sum(v) / len(v))
    print("put-from-jsonl: arm %s: %d record(s), %d clean, runtime %s, non-finite events %d" % (arm, nrec, nclean, rt, nonfinite))
    rc = 0
    for c in sorted(per):
        m = metric_of(c)
        # prefill is stored for the long* prefill cases; decode for the others (short / edit / longdec*)
        why = reject_reason(a.pack, c, m, rt, True, nonfinite, a.allow_noisy)
        if why:
            print("  REJECT %s %s: %s" % (c, m, why)); continue
        f = key_fields(a.pack, build, sha, a.arm_sha1, c, m)
        if a.dry_run:
            print("  would store %s %s %s values %s" % (key_of(f), c, m, per[c])); continue
        k, st = store(a.root, f, make_entry(per[c], a.stage, rt, sha, True, nonfinite, "put-from-jsonl"))
        print("  %s %s %s %s: %s" % (k, c, m, per[c], st))
    return rc


SEED_PACKS = ("Qwen3.6-35B-A3B-UD-Q4_K_XL", "Ornith-1.5-35B-Q4_K_M")
SEED_BUILDS = ("build-dev27-102", "build-pf27-102")
SEED_ARMS = {"base": None, "late": ("base-late",), "warmup": ("warmup",)}      # late / warmup rows only where their body IS the default arm (pf27tim, pf27orn); pf27fa excluded (not the default arm)
SEED_STAGES_LATE = ("pf27tim", "pf27orn")


def cmd_seed(a):
    shas = dict(x.split("=", 1) for x in a.exe_sha1)
    b256 = dict(x.split("=", 1) for x in a.bin_sha256)
    groups = {}
    for r in csv.DictReader(open(a.inventory, encoding="utf-8")):
        if r["pack"] not in SEED_PACKS or r["build"] not in SEED_BUILDS or r.get("valid102") != "1":
            continue
        ak = r["arm_kind"]
        if ak == "base":
            pass
        elif ak in ("late", "warmup") and r["stage"] in SEED_STAGES_LATE and r["arm"] in SEED_ARMS[ak]:
            pass
        else:
            continue
        if r["metric"] not in METRICS or not r["median_good"]:
            continue
        groups.setdefault((r["pack"], r["build"], r["case"], r["metric"]), []).append(r)
    n_new = n_old = 0
    for (pack, build, case, metric), rows in sorted(groups.items()):
        if build not in shas or build not in b256:
            print("seed: no --exe-sha1 / --bin-sha256 for %s: skipped" % build); continue
        bad = [r for r in rows if not r["bin_sha256"] or not b256[build].startswith(r["bin_sha256"])]
        if bad:
            print("seed: %s %s: inventory bin_sha256 %s does not match the box binary %s: skipped" % (pack, build, bad[0]["bin_sha256"], b256[build][:12])); continue
        vals = [float(r["median_good"]) for r in sorted(rows, key=lambda r: (r["date_last"], r["stage"], r["arm"]))]
        stages = ",".join(sorted({"%s:%s" % (r["stage"], r["arm"]) for r in rows}))
        date = max(r["date_last"] for r in rows)
        e = make_entry(vals, "seeded-from-inventory[" + stages + "]", RUNTIME_OK, shas[build], True, 0, "seeded-from-inventory", date, fp={"free_2mib_blocks": None, "min_free_kbytes": None, "kcompactd_ticks": None, "note": "historical rows: box state not recorded"})
        e["seeded_on"] = time.strftime("%Y-%m-%d")
        f = key_fields(pack, build, shas[build], "", case, metric)
        if a.dry_run:
            print("  would seed %s %s %s %s %s" % (key_of(f), build, case, metric, vals)); continue
        k, st = store(a.root, f, e, seeded=True)
        n_new += st.startswith("stored")
        n_old += st.startswith("exists")
        print("  %s %-28s %-15s %-8s %-12s %s: %s" % (k, pack[:28], build, case, metric, vals, st))
    print("seed done: %d stored, %d existed (never overwritten)" % (n_new, n_old))
    return 0


def check(root, f, canary, retry=None, arm_sha1=None):
    """returns (rc, word, text)"""
    d = load(root, key_of(f))
    if d is None:
        return 11, "NO-BASELINE", "no stored baseline for key %s %s" % (key_of(f), json.dumps(f, sort_keys=True))
    if not d.get("canary_eligible"):
        return 13, "NOT-ELIGIBLE", "stored n=%d: %s" % (d["n_starts"], d.get("note") or "not canary-eligible")
    spread = d["spread_pct"] or 0.0
    tol = max(3 * spread, FLOOR[f["metric"]])
    med = d["median"]
    dev = lambda xs: max(abs(v - med) / med * 100 for v in xs)
    w1 = dev(canary)
    base = "stored median %.4g (n=%d, spread %.2f%%) tol %.2f%%" % (med, d["n_starts"], spread, tol)
    if w1 <= tol:
        return 0, "TRUSTED", "canary %s worst %.2f%% <= %s" % (canary, w1, base)
    if not retry:
        return 12, "RETRY", "canary %s worst %.2f%% > %s: run ONE more canary start (a single dirty start can be the cause) and call again with --retry" % (canary, w1, base)
    w2 = dev(retry)
    if w2 <= tol:
        return 0, "TRUSTED", "retry %s worst %.2f%% <= %s (first canary %.2f%% was outside: dirty start)" % (retry, w2, base, w1)
    return 10, "DRIFT", "canary %.2f%% and retry %.2f%% both > %s: box state differs, run the base arm normally and log BASELINE_DRIFT" % (w1, w2, base)


def cmd_check(a):
    sha, build = exe_info(a)
    if not sha or not build:
        print("check: need --exe or --exe-sha1 + --build"); return 2
    f = key_fields(a.pack, build, sha, a.arm_sha1, a.case, a.metric)
    can = [float(x) for x in a.canary.split(",") if x]
    rt = [float(x) for x in a.retry.split(",") if x] if a.retry else None
    rc, word, text = check(a.root, f, can, rt)
    print("BS_CANARY %s rc=%d %s" % (word, rc, text))
    return rc


def cmd_list(a):
    if not os.path.isdir(a.root):
        print("no store at %s" % a.root); return 0
    for fn in sorted(os.listdir(a.root)):
        if fn.endswith(".json"):
            d = json.load(open(os.path.join(a.root, fn), encoding="utf-8"))
            f = d["fields"]
            print("%s %-22s %-16s %-14s %-12s n=%-2d med=%-9.4g spread=%-7s elig=%s src=%s" % (fn[:-5], f["pack"][:22], f["build"], f["case"][:14], f["metric"], d["n_starts"], d["median"],
                  "%.2f%%" % d["spread_pct"] if d["spread_pct"] is not None else "n/a", d["canary_eligible"], ",".join(sorted({e["source"] for e in d["entries"]}))))
    return 0


def selftest():
    import tempfile
    root = tempfile.mkdtemp(prefix="bs_selftest_")
    os.environ["BS_STATE_DIR"] = tempfile.mkdtemp(prefix="bs_state_")
    ok = lambda c, m: (print(("ok   " if c else "FAIL ") + m), None)[1] or c
    res = []
    f = key_fields("Qwen3.6-35B-A3B-UD-Q4_K_XL", "build-dev27-102", "c542b2", "", "long64k", "prefill_tps")
    e = make_entry([641.0, 640.8, 641.0], "t1", RUNTIME_OK, "c542b2", fp={})
    store(root, f, e)
    res.append(ok(check(root, f, [640.9])[0] == 0, "canary inside tolerance is TRUSTED"))
    r = check(root, f, [588.1])
    res.append(ok(r[0] == 12, "one dirty canary (588.1, the unclean s1q36fl start) asks for a retry: %s" % r[1]))
    res.append(ok(check(root, f, [588.1], [641.2])[0] == 0, "retry inside tolerance: TRUSTED after retry"))
    res.append(ok(check(root, f, [588.1], [590.0])[0] == 10, "both outside: DRIFT"))
    res.append(ok(check(root, dict(f, exe_sha1="other"), [641.0])[0] == 11, "another exe: NO-BASELINE"))
    f1 = key_fields("Ornith-1.5-35B-Q4_K_M", "build-dev27-102", "c542b2", "", "long64k", "prefill_tps")
    store(root, f1, make_entry([76.4], "t2", RUNTIME_OK, "c542b2", fp={}))
    res.append(ok(check(root, f1, [76.4])[0] == 13, "n=1: NOT-ELIGIBLE (spread unmeasured)"))
    res.append(ok(reject_reason("Qwen3.6", "long64k", "prefill_tps", "/opt/rocm/core-10.0", True, 0, False).startswith("R1"), "R1 runtime 10.0 rejected"))
    res.append(ok(reject_reason("Qwen3.6", "short", "decode_tps", RUNTIME_OK, False, 0, False).startswith("R2"), "R2 unclean rejected"))
    res.append(ok(reject_reason("Qwen4-35B-A3B-IQ4_XS", "short", "decode_tps", RUNTIME_OK, True, 2, False).startswith("R3"), "R3 Qwen4 non-finite rejected"))
    res.append(ok(reject_reason("Qwen4-35B-A3B-IQ4_XS", "short", "decode_tps", RUNTIME_OK, True, 0, False) is None, "R3 Qwen4 without non-finite accepted"))
    res.append(ok(reject_reason("IQ2_XS stack", "short", "decode_tps", RUNTIME_OK, True, 0, False).startswith("R4"), "R4 IQ2_XS decode before ftval1 rejected"))
    open(os.path.join(os.environ["BS_STATE_DIR"], "ftval1.done"), "w").close()
    res.append(ok(reject_reason("IQ2_XS stack", "short", "decode_tps", RUNTIME_OK, True, 0, False) is None, "R4 IQ2_XS decode after ftval1 accepted"))
    res.append(ok(reject_reason("IQ2_XS stack", "long64k", "prefill_tps", RUNTIME_OK, True, 0, False) is None, "IQ2_XS prefill needs no ftval1"))
    res.append(ok(reject_reason("Qwen3.6", "longdec32k", "decode_tps", RUNTIME_OK, True, 0, False).startswith("R5"), "R5 long decode rejected"))
    res.append(ok(is_long_decode("longdec32k", "decode_tps") and not is_long_decode("short", "decode_tps") and not is_long_decode("long64k", "prefill_tps"), "long decode detector"))
    k, st = store(root, f, make_entry([641.0, 640.8, 641.0], "t1", RUNTIME_OK, "c542b2", fp={}))
    res.append(ok("duplicate" in st, "same entry twice is not added"))
    k, st = store(root, f, make_entry([641.3], "t3", RUNTIME_OK, "c542b2", fp={}), seeded=True)
    res.append(ok("never overwrites" in st, "seed never overwrites an existing key"))
    k, st = store(root, f, make_entry([641.3], "t3", RUNTIME_OK, "c542b2", fp={}))
    res.append(ok(load(root, k)["n_starts"] == 4, "a second put adds an entry (pooled n=4)"))
    print("selftest ok" if all(res) else "selftest FAILED")
    return 0 if all(res) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")

    def common(p, w=True):
        p.add_argument("--root", default=DEFAULT_ROOT)
        p.add_argument("--pack"); p.add_argument("--build"); p.add_argument("--exe"); p.add_argument("--exe-sha1", dest="exe_sha1")
        p.add_argument("--arm-sha1", dest="arm_sha1", default="")
    p = sub.add_parser("put"); common(p)
    p.add_argument("--case", required=True); p.add_argument("--metric", required=True); p.add_argument("--values", required=True); p.add_argument("--stage", required=True)
    p.add_argument("--clean", default="no"); p.add_argument("--runtime"); p.add_argument("--rd-binary", dest="rd_binary"); p.add_argument("--nonfinite", type=int, default=0)
    p.add_argument("--allow-noisy", action="store_true"); p.add_argument("--date"); p.add_argument("--refcache-key", dest="refcache_key")
    p = sub.add_parser("put-from-jsonl"); common(p); p.add_argument("jsonl"); p.add_argument("--spec"); p.add_argument("--arm", required=True); p.add_argument("--stage", required=True)
    p.add_argument("--runtime"); p.add_argument("--rd-binary", dest="rd_binary"); p.add_argument("--engine-log", dest="engine_log"); p.add_argument("--allow-noisy", action="store_true"); p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("seed"); p.add_argument("--root", default=DEFAULT_ROOT); p.add_argument("--inventory", required=True)
    p.add_argument("--exe-sha1", dest="exe_sha1", action="append", default=[]); p.add_argument("--bin-sha256", dest="bin_sha256", action="append", default=[]); p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("check"); common(p); p.add_argument("--canary", required=True); p.add_argument("--retry"); p.add_argument("--case", required=True); p.add_argument("--metric", required=True)
    p = sub.add_parser("list"); p.add_argument("--root", default=DEFAULT_ROOT)
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        return selftest()
    if a.cmd in ("put", "put-from-jsonl", "check") and not a.pack:
        print("--pack is required"); return 2
    fn = {"put": cmd_put, "put-from-jsonl": cmd_put_from_jsonl, "seed": cmd_seed, "check": cmd_check, "list": cmd_list}.get(a.cmd)
    if not fn:
        ap.print_help(); return 2
    return fn(a)


if __name__ == "__main__":
    sys.exit(main())
