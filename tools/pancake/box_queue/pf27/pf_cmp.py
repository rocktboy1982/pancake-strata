#!/usr/bin/env python3
"""pf_cmp.py - ONE-RUN comparison of a prefill feature against the default on the q36 engine (Qwen3.6, Ornith): speed, text agreement, KL, a written verdict.

Owner 2026-12-06: "Why are the winner tests so long? 1 run and a comparison should work, not a 7 h test."  Decision-grade rule (feedback-decision-grade-testing): per
functionality the owner needs KEEP / DROP, not 100 tests.  This replaces the confirm (n=3 starts) + KL + task-gate package of the first pf27 design with ONE engine start per
arm and the comparison inside the run.

    python3 pf_cmp.py plan    --spec SPEC --repo REPO --tasks TASKS.json --out DIR [--refcache-root DIR] [--ft-dir DIR]
    python3 pf_cmp.py serve   --spec SPEC --repo REPO --tasks TASKS.json --out DIR [--refcache-root DIR] [--ft-dir DIR] [--port 8080]
    python3 pf_cmp.py verdict --spec SPEC --out DIR [--kl DIR/NAME.kl.json] [--gguf FILE --tools-dir DIR --q36kv-dir DIR]
    python3 pf_cmp.py selftest

serve : per arm (candidates first, the slow default LAST, or taken from the reference cache) ONE engine start through the harness's own start / stop / quiet-gate functions; then
        every arm gets the SAME fixed request set, one at a time, greedy (temperature 0, seed 1000), 128 new tokens:
          long16k (one ~16K-token read: also the slow-regime check), N real repo-history prompts (481-4428 characters, picked by length so every size class is in), long32k (optional
          on the default arm: see cmp.long32k_on_default).  Per request the engine's own clock (response `timings`: prompt_n, prompt_ms, predicted_*) and the reply text.
        The proof regexes of the spec are checked per start on the engine log it wrote (pf_proof.check_log): INERT / CONTAMINATED = rc 7 (data kept).
        A start whose long16k prefill is below the arm's regime floor is a SLOW-REGIME start: it is abandoned after that read and redone once (kept as *.engine.slowlog).
        The default arm's records are stored in the reference cache (refcache.py key: exe sha1 + preset sha1 + set sha1 + env/args + kind cmp) and loaded by the next stage that
        has the same key, so the slow default (Ornith: 76-82 tok/s cold) is paid once.
verdict: per candidate vs the default, in this run: speed ratio per request (median + paired bootstrap 95% interval over requests, token-weighted aggregate, the long reads),
        text agreement (first-divergence index and % equal positions over the first 128 tokens; the reply is re-tokenised because the server returns text, not ids), the teacher-forced
        KL / top-1 of pf_kl.py (4096 tokens, one run per arm), the numbers next to the KNOWN lossy references, and a final line per candidate.
        Nothing is invented: the reference values come from the spec's cmp.known_refs (measured earlier on this engine, ids in the spec).
The null (the default run twice) is NOT run: it costs ~20 min on Ornith.  The verdict prints the existing evidence for it instead.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import re
import statistics as S
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
NEW_TOKENS = 128
SEED = 1000
BOOT = 4000
CHARS_PER_TOKEN = 3.0        # ESTIMATE for the prompt set's token count (code / prose); the engine's own prompt_n is what is recorded
LONG_CPT = 3.2               # the harness's own constant for the long corpus (LONG_CPT in the harness)
SUMMARIZE = "Summarize what each of these source files does, one paragraph per file.\n\n"
RESIDENT = re.compile(r"hybrid experts: ([0-9]+) of ([0-9]+) per layer in VRAM \(([0-9.]+) GiB\)")


def say(msg):
    print(f"[pf_cmp {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ the request set
def pick_prompts(tasks, n):
    """n tasks spread evenly over the length-sorted task list (every size class in): deterministic."""
    ordered = sorted(tasks, key=lambda t: (len(t.get("prompt") or ""), t["id"]))
    n = min(n, len(ordered))
    return [ordered[(2 * i + 1) * len(ordered) // (2 * n)] for i in range(n)]


def messages_of(task):
    msgs = list(task["messages"]) if task.get("messages") else [{"role": "user", "content": task["prompt"]}]
    if task.get("system") and not (msgs and msgs[0]["role"] == "system"):
        msgs.insert(0, {"role": "system", "content": task["system"]})
    return msgs


def long_text(corpus_fn, name, tokens, label):
    """The ~tokens prompt: the harness's frozen corpus, with a FIXED first line (same text in every arm, unique per long read so no read reuses another's prefix)."""
    return f"[pf-cmp {label}]\n" + SUMMARIZE + corpus_fn(int(tokens * LONG_CPT))[: int(tokens * LONG_CPT)]


def build_set(spec, tasks, corpus_fn):
    """The fixed request set: {'prompts': [...], 'longs': {...}, 'sha1'}.  Pure given the corpus; the sha1 is the set's identity (cache key)."""
    c = spec["cmp"]
    picked = pick_prompts(tasks, int(c["n_prompts"]))
    prompts = [{"id": t["id"], "messages": messages_of(t), "chars": len(t["prompt"])} for t in picked]
    longs = {}
    for name, tok in c["longs"].items():
        longs[name] = {"tokens": tok, "messages": [{"role": "user", "content": long_text(corpus_fn, name, tok, name)}]}
    body = {"new_tokens": NEW_TOKENS, "temperature": 0, "seed": SEED, "prompts": [{"id": p["id"], "messages": p["messages"]} for p in prompts],
            "longs": {k: {"tokens": v["tokens"], "sha1": hashlib.sha1(v["messages"][0]["content"].encode()).hexdigest()} for k, v in longs.items()}}
    sha = hashlib.sha1(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return {"prompts": prompts, "longs": longs, "body": body, "sha1": sha}


def request_list(sset, with_long32):
    """Order of requests in one engine start: long16k first (the slow-regime check comes before any other work), the prompts, the 32K read last."""
    reqs = []
    names = list(sset["longs"])
    first = [n for n in names if n != "long32k"]
    for n in first:
        reqs.append({"id": n, "kind": "long", "messages": sset["longs"][n]["messages"]})
    for p in sset["prompts"]:
        reqs.append({"id": p["id"], "kind": "prompt", "messages": p["messages"]})
    if with_long32 and "long32k" in sset["longs"]:
        reqs.append({"id": "long32k", "kind": "long", "messages": sset["longs"]["long32k"]["messages"]})
    return reqs


# ------------------------------------------------------------------ one request
def chat(url, messages, timeout):
    body = {"model": "x", "messages": messages, "max_tokens": NEW_TOKENS, "temperature": 0, "seed": SEED, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    try:
        r = json.load(urllib.request.urlopen(req, timeout=timeout))
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read()[:200].decode('utf-8', 'replace')}", "elapsed": time.time() - t0}
    except (urllib.error.URLError, ConnectionError, OSError) as e:
        reason = getattr(e, "reason", e)
        if isinstance(reason, (ConnectionRefusedError, ConnectionResetError, BrokenPipeError)) or isinstance(e, ConnectionError):
            raise ConnectionError(str(reason)) from e
        return {"error": f"{type(reason).__name__}: {reason}"[:200], "elapsed": time.time() - t0}
    except ValueError as e:
        return {"error": f"bad JSON from the server: {e}", "elapsed": time.time() - t0}
    try:
        ch = r["choices"][0]
        t = r.get("timings") or {}
        return {"text": ch["message"].get("content") or "", "finish": ch.get("finish_reason"), "elapsed": time.time() - t0,
                "completion_tokens": (r.get("usage") or {}).get("completion_tokens"),
                "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"), "prompt_ms": t.get("prompt_ms"), "pps": t.get("prompt_per_second"),
                "predicted_n": t.get("predicted_n"), "predicted_ms": t.get("predicted_ms"), "dps": t.get("predicted_per_second")}
    except (KeyError, IndexError, TypeError):
        return {"error": "no choices in the response", "elapsed": time.time() - t0}


# ------------------------------------------------------------------ one arm = one engine start
def run_arm(ab, spec, base, arm, sset, out, port, attempt, stop_on_slow, timeout):
    """One engine start of `arm` and the whole request set.  Returns the arm record.  status: ok | slow (abandoned after long16k) | failed."""
    c = spec["cmp"]
    a = copy.deepcopy(spec["arms"][arm])
    log = str(Path(out) / f"{arm}-r0-a{attempt}.engine.log")
    a.setdefault("config", {})["log"] = log
    Path(log).unlink(missing_ok=True)
    floor = float(c["floors"].get(arm, 0))
    with_long32 = arm != c["ref_arm"] or bool(c.get("long32k_on_default"))
    reqs = request_list(sset, with_long32)
    rec = {"arm": arm, "attempt": attempt, "status": "failed", "floor": floor, "log": log, "recs": [], "slow": False, "t_start": time.strftime("%F %T")}
    ab.stop_servers()
    ab.quiet_gate(0.0, 25.0, [], 600)
    cfg = str(Path(out) / f"{arm}.json")
    ab.make_config(base, a, cfg)
    say(f"{arm}: starting the engine (attempt {attempt + 1})")
    srv, err = ab.start_server(cfg, str(Path(out) / f"{arm}-a{attempt}.out"), port)
    if err:
        rec["error"] = f"start failed: {err}"
        ab.stop_servers()
        return rec
    url = f"http://127.0.0.1:{port}"
    mon = None
    try:
        try:
            chat(url, [{"role": "user", "content": "Say hello."}], timeout)      # warm-up, not counted
        except ConnectionError:
            pass
        try:
            mon = ab.NoiseMonitor([srv.pid])
            mon.start()
        except Exception:                                   # noqa: BLE001  the monitor is information only
            mon = None
        for i, rq in enumerate(reqs):
            t0 = time.time()
            r = chat(url, rq["messages"], timeout)
            if srv.poll() is not None:
                raise ConnectionError("the server process exited")
            r["id"], r["kind"] = rq["id"], rq["kind"]
            rec["recs"].append(r)
            if r.get("error"):
                say(f"{arm}: {rq['id']}: ERROR {r['error']}")
            elif rq["kind"] == "long":
                say(f"{arm}: {rq['id']}: prefill {r.get('pps')} tok/s ({r.get('prompt_n')} read, {r.get('cache_n')} reused), decode {r.get('dps')} tok/s, {time.time() - t0:.0f} s")
            if rq["id"] == "long16k" and floor and not r.get("error"):
                if (r.get("pps") or 0) < floor:
                    rec["slow"] = True
                    say(f"{arm}: SLOW-REGIME start: long16k prefill {r.get('pps')} < floor {floor}" + (" (abandoned, will be redone)" if stop_on_slow else " (kept: the redo was already used)"))
                    if stop_on_slow:
                        rec["status"] = "slow"
                        return rec
        rec["status"] = "ok"
    except ConnectionError as e:
        rec["error"] = f"server gone: {e}"
        rec["status"] = "failed"
    finally:
        if mon is not None:
            try:
                noise, top = mon.result()
                rec["foreign_cpu"] = round(noise, 1)
            except Exception:                               # noqa: BLE001
                pass
        ab.stop_servers()
    try:
        txt = Path(log).read_text(errors="replace")
        m = RESIDENT.search(txt)
        rec["resident"] = {"n": int(m.group(1)), "of": int(m.group(2)), "gib": float(m.group(3))} if m else None
    except OSError:
        rec["resident"] = None
    return rec


def proof_of(spec, arm, log):
    import pf_proof
    own = list((spec.get("proof") or {}).get(arm) or [])
    text = Path(log).read_text(errors="replace")
    return pf_proof.check_log(text, own, pf_proof.switch_patterns(spec)) if own else (["no proof patterns in the spec"], [])


def usable_for_cache(rec, proof):
    return rec["status"] == "ok" and not rec.get("slow") and not proof[0] and not proof[1] and rec["recs"] and not any(r.get("error") for r in rec["recs"])


# ------------------------------------------------------------------ the reference cache
def cache_key(spec, base, sset_path, refcache):
    c = spec["cmp"]
    a = spec["arms"][c["ref_arm"]]
    env = [f"{k}={v}" for k, v in sorted((a.get("env") or {}).items())] + [f"ARG{k}={v}" for k, v in sorted((a.get("args") or {}).items())]
    key, fp = refcache.key(a["exe"], base, sset_path, env, "cmp")
    return key, fp


def load_refcache(ft_dir):
    sys.path.insert(0, ft_dir)
    import refcache                                         # noqa: PLC0415
    return refcache


# ------------------------------------------------------------------ the baseline store (best effort, owner 2026-12-06)
def store_baseline(out, ft_dir, refcache_root, spec, rec, key, fp):
    """After a CLEAN default arm: write its long16k (and long32k when read) prefill to the baseline store (ft_dir/bs_store.py put).  Never raises, never changes the stage rc:
    any failure prints one note.  Store key = pack (model file stem), build dir name, exe sha1, arm sha1 (preset sha1 + env/args: the same ingredients as the reference-cache key
    `key`, recorded in the entry as refcache_key), case 'pfcmp-<id>@<request-set sha1[:12]>', metric prefill_tps.  The runtime (ROCm 10.2) is read from results/<RD_LABEL>.rd-binary.txt."""
    try:
        sys.path.insert(0, str(ft_dir))
        import bs_store                                     # noqa: PLC0415
        c = spec["cmp"]
        arm = spec["arms"][c["ref_arm"]]
        native = (arm.get("args") or {}).get("--native") or ""
        pack = Path(native).stem if native else str(spec.get("model") or c["ref_arm"])
        arm_sha1 = hashlib.sha1(json.dumps({"preset": fp["preset"], "env": fp["env"]}, sort_keys=True).encode()).hexdigest()
        stage = Path(out).name[:-2] if Path(out).name.endswith(".d") else Path(out).name
        rdb = Path(out).parent / f"{os.environ.get('RD_LABEL', stage)}.rd-binary.txt"
        root = Path(refcache_root).parent / "baselines"
        n = 0
        for r in rec.get("recs") or []:
            if r.get("id") not in ("long16k", "long32k") or r.get("error") or not isinstance(r.get("pps"), (int, float)):
                continue
            rc = bs_store.main(["put", "--root", str(root), "--pack", pack, "--exe", arm["exe"], "--arm-sha1", arm_sha1, "--case", f"pfcmp-{r['id']}@{fp['set'][:12]}",
                                "--metric", "prefill_tps", "--values", str(r["pps"]), "--stage", stage, "--clean", "yes", "--rd-binary", str(rdb), "--refcache-key", key])
            n += rc == 0
        say(f"baseline store: {n} value(s) written to {root}")
    except (Exception, SystemExit) as e:                     # noqa: BLE001  the store must never fail the stage
        say(f"baseline store: skipped ({type(e).__name__}: {e})")


# ------------------------------------------------------------------ the three subcommands that touch the box
def prepare(a):
    spec = json.load(open(a.spec, encoding="utf-8"))
    sys.path.insert(0, str(Path(a.repo) / "tools" / "pancake"))
    import abtest as ab                                     # noqa: PLC0415
    tasks = json.load(open(a.tasks, encoding="utf-8"))["tasks"]
    sset = build_set(spec, tasks, ab.corpus)
    base = spec["base"] if os.path.isabs(spec["base"]) else str(Path(a.repo) / spec["base"])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    sp = Path(a.out) / "request-set.json"
    sp.write_text(json.dumps(sset["body"], indent=1), encoding="utf-8")
    return spec, ab, sset, base, str(sp)


def est_minutes(spec, sset, arm):
    """ESTIMATE from the measured rates in spec cmp.rates (not a measurement of this run)."""
    c = spec["cmp"]
    r = c["rates"][arm]
    toks = sum(p["chars"] for p in sset["prompts"]) / CHARS_PER_TOKEN
    long_toks = sum(v["tokens"] for k, v in sset["longs"].items() if k != "long32k" or arm != c["ref_arm"] or c.get("long32k_on_default"))
    n_req = len(sset["prompts"]) + len([k for k in sset["longs"] if k != "long32k" or arm != c["ref_arm"] or c.get("long32k_on_default")])
    sec = r["load_s"] + toks / r["short_pps"] + long_toks / r["long_pps"] + n_req * NEW_TOKENS / r["dps"] + n_req * 1.0
    return sec / 60.0, toks


def cmd_plan(a):
    spec, ab, sset, base, sp = prepare(a)
    c = spec["cmp"]
    total = 0.0
    say(f"plan: {len(sset['prompts'])} prompts ({min(p['chars'] for p in sset['prompts'])}-{max(p['chars'] for p in sset['prompts'])} chars), longs {list(c['longs'])}, "
        f"{NEW_TOKENS} new tokens, temperature 0, set sha1 {sset['sha1'][:12]}")
    refc = None
    if a.refcache_root and a.ft_dir:
        refc = load_refcache(a.ft_dir)
        key, fp = cache_key(spec, base, sp, refc)
        hit = (Path(a.refcache_root) / key).is_dir()
        say(f"reference cache key {key} ({'HIT: the default arm is not run' if hit else 'MISS: the default arm runs and is stored'}); root {a.refcache_root}")
    else:
        hit = False
    for arm in c["order"]:
        if arm == c["ref_arm"] and hit:
            say(f"  {arm}: cached (0 min)")
            continue
        m, toks = est_minutes(spec, sset, arm)
        total += m
        say(f"  {arm}: ESTIMATE {m:.1f} min (engine load + {toks:.0f} prompt tokens + long reads + decode; rates in spec cmp.rates)")
    say(f"plan: serve part ESTIMATE {total:.0f} min")
    return 0


def cmd_serve(a):
    spec, ab, sset, base, sp = prepare(a)
    c = spec["cmp"]
    out = Path(a.out)
    refc, key = None, None
    if a.refcache_root and a.ft_dir:
        refc = load_refcache(a.ft_dir)
        key, fp = cache_key(spec, base, sp, refc)
    cached_dir = (Path(a.refcache_root) / key) if key else None
    worst = 0
    for arm in c["order"]:
        if arm == c["ref_arm"] and cached_dir is not None and cached_dir.is_dir() and (cached_dir / "default-arm.json").exists():
            rec = json.load(open(cached_dir / "default-arm.json"))
            rec["status"], rec["cached_from"] = "cached", str(cached_dir)
            (out / f"{arm}.cmp.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
            say(f"{arm}: CACHED from {cached_dir} (the slow default run is not repeated)")
            continue
        rec = None
        for attempt in (0, 1):
            rec = run_arm(ab, spec, base, arm, sset, a.out, a.port, attempt, attempt == 0, a.timeout)
            if rec["status"] == "ok":
                break
            lg = Path(rec["log"])
            if lg.exists():
                lg.rename(lg.with_suffix(".slowlog") if rec["status"] == "slow" else lg.with_name(lg.name.replace(".engine.log", ".failed.slowlog")))
            say(f"{arm}: attempt {attempt + 1} {rec['status']}" + (f": {rec.get('error')}" if rec.get("error") else "") + ("; redoing the start once" if attempt == 0 else ""))
        if rec["status"] == "failed" or not Path(rec["log"]).exists():
            rec["proof"] = {"inert": ["no engine log"], "foreign": []}
            worst = max(worst, 1)
        else:
            inert, foreign = proof_of(spec, arm, rec["log"])
            rec["proof"] = {"inert": inert, "foreign": foreign}
            if inert or foreign:
                worst = 7
                say(f"{arm}: PROOF PROBLEM inert={inert} foreign={foreign}")
        (out / f"{arm}.cmp.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        if arm == c["ref_arm"] and refc is not None and usable_for_cache(rec, (rec["proof"]["inert"], rec["proof"]["foreign"])):
            src = out / "refsrc"
            src.mkdir(exist_ok=True)
            (src / "default-arm.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
            (src / "request-set.json").write_text((out / "request-set.json").read_text(encoding="utf-8"), encoding="utf-8")
            try:
                refc.main(["put", key, str(src), "--root", a.refcache_root, "--note", f"pf_cmp default arm {arm} stage {out.name}"])
            except SystemExit:
                pass
            store_baseline(out, a.ft_dir, a.refcache_root, spec, rec, key, fp)
        elif arm == c["ref_arm"] and refc is not None:
            say(f"{arm}: NOT stored in the reference cache (slow regime / errors / proof problem)")
    (out / "serve.rc").write_text(f"{worst}\n")
    return worst


# ------------------------------------------------------------------ analysis (pure functions: unit-tested)
def boot_median(xs, boots=BOOT, seed=7):
    """(median, lo, hi): percentile 95% interval of the median, resampling the paired units."""
    if not xs:
        return None, None, None
    rnd = random.Random(seed)
    meds = sorted(S.median(rnd.choices(xs, k=len(xs))) for _ in range(boots))
    return S.median(xs), meds[int(0.025 * boots)], meds[int(0.975 * boots) - 1]


def first_div(a, b, cap=NEW_TOKENS):
    """Index of the first position where the two token lists differ inside the first `cap` positions; cap = no divergence inside the window.
    One list ending earlier than the other (with an equal prefix) is a divergence at the shorter length."""
    n = min(len(a), len(b), cap)
    for i in range(n):
        if a[i] != b[i]:
            return i
    return cap if (len(a) == len(b) or n >= cap) else n


def pos_equal(a, b, cap=NEW_TOKENS):
    """Share of the first positions (up to cap, the longer reply's length) that are equal: positions past the shorter reply count as different."""
    L = min(max(len(a), len(b)), cap)
    if L == 0:
        return 1.0
    return sum(1 for i in range(min(len(a), len(b), cap)) if a[i] == b[i]) / L


def ratios(ref, cand, key):
    """{id: cand/ref} of the metric `key` for the ids both have (rate > 0)."""
    r = {x["id"]: x.get(key) for x in ref if not x.get("error")}
    out = {}
    for x in cand:
        v, w = x.get(key), r.get(x["id"])
        if not x.get("error") and v and w and v > 0 and w > 0:
            out[x["id"]] = v / w
    return out


def weighted_rate(recs, ids):
    """tokens / ms over the ids (prompt_n / prompt_ms): the aggregate speed of the set."""
    n = sum((x.get("prompt_n") or 0) for x in recs if x["id"] in ids and not x.get("error"))
    ms = sum((x.get("prompt_ms") or 0) for x in recs if x["id"] in ids and not x.get("error"))
    return n / (ms / 1000.0) if ms > 0 else None


def compare(spec, ref_recs, cand_recs, tok_of, hist32):
    """The whole per-candidate comparison from two record lists.  tok_of(text) -> list of tokens.  hist32 = HISTORIC default 32K rate (only if the default did not read 32K)."""
    c = spec["cmp"]
    pids = {p["id"] for p in cand_recs if p.get("kind") == "prompt"}
    pf = ratios(ref_recs, cand_recs, "pps")
    dec = ratios(ref_recs, cand_recs, "dps")
    out = {"prompt_ratio": boot_median([v for k, v in pf.items() if k in pids]), "decode_ratio": boot_median([v for k, v in dec.items() if k in pids]),
           "prompt_n": len(pids)}
    ids = [x["id"] for x in cand_recs if x.get("kind") == "prompt" and x["id"] in pf]
    wr_c, wr_r = weighted_rate(cand_recs, set(ids)), weighted_rate(ref_recs, set(ids))
    out["prompt_weighted_ratio"] = (wr_c / wr_r) if wr_c and wr_r else None
    longs = {}
    refby = {x["id"]: x for x in ref_recs}
    for x in cand_recs:
        if x.get("kind") != "long" or x.get("error"):
            continue
        r = refby.get(x["id"])
        row = {"cand_pps": x.get("pps"), "cand_dps": x.get("dps"), "prompt_n": x.get("prompt_n")}
        if r and not r.get("error") and r.get("pps"):
            row.update(ref_pps=r["pps"], ratio=x["pps"] / r["pps"] if x.get("pps") else None, basis="same run" if not r.get("cached") else "cached default",
                       dec_ratio=(x["dps"] / r["dps"]) if x.get("dps") and r.get("dps") else None)
        elif x["id"] == "long32k" and hist32:
            h = S.mean(hist32)
            row.update(ref_pps=h, ratio=x["pps"] / h if x.get("pps") else None, basis="HISTORIC default (pf27orn screen), not measured in this run", dec_ratio=None)
        longs[x["id"]] = row
    out["longs"] = longs
    # text agreement
    agree = []
    for x in cand_recs:
        r = refby.get(x["id"])
        if x.get("error") or not r or r.get("error"):
            continue
        a, b = tok_of(r.get("text") or ""), tok_of(x.get("text") or "")
        agree.append({"id": x["id"], "kind": x.get("kind"), "fd": first_div(a, b), "pos_eq": pos_equal(a, b), "n_ref": len(a), "n_cand": len(b)})
    out["agree"] = agree
    return out


def known_axis(cmpd, refs):
    """Text axis: the long reads' first divergence against the known lossy references (lo-hi); KL axis in verdict()."""
    lo, hi = refs["text"]["lo"], refs["text"]["hi"]
    fds = [x["fd"] for x in cmpd["agree"] if x["kind"] == "long"]
    if not fds:
        return None, "no long read to compare"
    worst = min(fds)
    word = "CLOSER" if worst >= hi else ("SIMILAR" if worst >= lo else "FARTHER")
    return word, f"long-read first divergence {fds} vs the lossy references {lo}-{hi}"


def verdict_for(spec, arm, cmpd, kl):
    """(speed_yes, quality_close, decision word, lines) for one candidate."""
    c = spec["cmp"]
    refs = c["known_refs"]
    lines = []
    longs = cmpd["longs"]
    lr = [(k, v.get("ratio")) for k, v in longs.items()]
    speed_ok = bool(lr) and all(r is not None and r >= 1.10 for _, r in lr)
    dec = cmpd["decode_ratio"][0]
    dec_ok = dec is not None and dec >= 0.97
    speed_yes = speed_ok and dec_ok
    slow = [x for x in [arm] if cmpd.get("slow")]
    text_word, text_why = known_axis(cmpd, refs)
    kl_close, kl_why = None, "no KL row"
    if kl is not None:
        kl_close = kl["mean_kl"] <= refs["kl"]["mean"]
        kl_why = f"KL mean {kl['mean_kl']:.6f} top-1 {kl['top1']:.4f} (step 0 KL {kl['step0_kl']:.6f}) vs the lossy KV-width references mean KL {refs['kl']['lo']}-{refs['kl']['mean']}"
    quality_close = text_word == "CLOSER" and kl_close is True
    label = "EQUIVALENT-WITHIN-ROUNDING" if quality_close else "NOT-SHOWN-EQUIVALENT"
    if slow:
        decision = "NEEDS-MORE (the arm stayed in the slow regime after the redo: speed void)"
    elif not speed_yes:
        decision = "DROP"
    elif quality_close:
        decision = "KEEP-CANDIDATE"
    else:
        decision = "NEEDS-MORE (speed real; quality not closer to the default than the known lossy references: owner decides lossy opt-in or asks for the end-to-end task gate)"
    lines.append(f"  text:    {text_word or 'n/a'}: {text_why}")
    lines.append(f"  KL:      {kl_why}: {'CLOSER or equal' if kl_close else 'NOT closer' if kl_close is not None else 'n/a'}")
    lines.append(f"  quality label: {label}")
    return speed_yes, quality_close, decision, lines, (speed_ok, dec_ok)


def fmt_ratio(t):
    if not t or t[0] is None:
        return "n/a"
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def render(spec, name, arms, kls, tokmode):
    c = spec["cmp"]
    refs = c["known_refs"]
    ref_arm = c["ref_arm"]
    L = [f"== {name}: ONE-RUN COMPARISON (decision-grade) ==",
         f"model {c['model_label']}; default = {ref_arm}; candidates = {[a for a in c['order'] if a != ref_arm]}; {NEW_TOKENS} new tokens, temperature 0, one engine start per arm; token ids = {tokmode}",
         "RULE (fixed before the run, no invented thresholds):",
         "  speed yes   = prefill of EVERY long read >= 1.10 x the default AND the median decode ratio over the prompts >= 0.97 (within -3%).",
         "  quality     = text: the first divergence from the default on every long read >= the BEST known lossy reference value; KL: mean KL <= the known lossy reference mean;",
         "                'EQUIVALENT-WITHIN-ROUNDING' only when both hold; otherwise NOT-SHOWN-EQUIVALENT (the numbers are printed, the owner reads them).",
         "  decision    = KEEP-CANDIDATE (speed yes + quality close) | DROP (speed no) | NEEDS-MORE (speed yes, quality not close, or the arm was void).",
         f"KNOWN LOSSY REFERENCES (same engine, other prompts / contexts, so a comparison of magnitudes only): text {refs['text']['what']}; KL {refs['kl']['what']}",
         f"NULL (default vs default) is NOT run in this stage: {c['null_evidence']}"]
    ref = arms[ref_arm]
    L.append(f"default arm: {'CACHED from ' + str(ref.get('cached_from')) if ref.get('status') == 'cached' else 'run in this stage'}; resident experts N (VRAM placement is part of an arm): "
             + ", ".join(f"{a} {(arms[a].get('resident') or {}).get('n')}" for a in arms))
    final = []
    for arm in [a for a in c["order"] if a != ref_arm]:
        cand = arms.get(arm)
        L.append(f"-- {arm}")
        if cand is None or not cand.get("recs"):
            L.append("  NO DATA (the arm did not run)")
            final.append(f"KEEP-CANDIDATE {arm}: speed n/a, quality n/a (no data)")
            continue
        cmpd = cand["_cmp"]
        cmpd["slow"] = bool(cand.get("slow"))
        wr = cmpd["prompt_weighted_ratio"]
        L.append(f"  prefill, {cmpd['prompt_n']} prompts: median ratio {fmt_ratio(cmpd['prompt_ratio'])} (paired bootstrap 95%), token-weighted aggregate "
                 + (f"{wr:.3f}" if wr else "n/a"))
        for k, v in cmpd["longs"].items():
            L.append(f"  {k}: prefill {v.get('cand_pps')} tok/s vs {v.get('ref_pps')} = x{(v.get('ratio') or 0):.2f} ({v.get('basis')}); decode after the read {v.get('cand_dps')}"
                     + (f" (x{v['dec_ratio']:.3f})" if v.get("dec_ratio") else "") + f"; {v.get('prompt_n')} tokens read")
        L.append(f"  decode, {cmpd['prompt_n']} prompts: median ratio {fmt_ratio(cmpd['decode_ratio'])}")
        ag = cmpd["agree"]
        sp = [x for x in ag if x["kind"] == "prompt"]
        if sp:
            L.append(f"  text vs default, {len(sp)} prompts: identical over {NEW_TOKENS} tokens in {sum(1 for x in sp if x['fd'] >= NEW_TOKENS)}; first divergence median "
                     f"{S.median([x['fd'] for x in sp]):.0f} (min {min(x['fd'] for x in sp)}); equal positions mean {100 * S.mean([x['pos_eq'] for x in sp]):.1f}%")
        for x in ag:
            if x["kind"] == "long":
                L.append(f"  text vs default, {x['id']}: first divergence at token {x['fd']} of {NEW_TOKENS}; equal positions {100 * x['pos_eq']:.1f}%")
        sy, qc, decision, vl, (sok, dok) = verdict_for(spec, arm, cmpd, kls.get(arm))
        L += vl
        L.append(f"  speed: long prefill {'>= +10% on every read' if sok else 'below +10% on some read'}; decode {'within -3%' if dok else 'worse than -3%'}")
        L.append(f"  PROBLEMS: " + (", ".join(([f"{k}" for k in ('inert', 'foreign') if cand.get('proof', {}).get(k)]) + (["slow regime"] if cand.get('slow') else []) + (["request errors"] if any(r.get('error') for r in cand['recs']) else [])) or "none"))
        L.append(f"  DECISION {arm}: {decision}")
        final.append(f"KEEP-CANDIDATE {arm}: speed {'yes' if sy else 'no'}, quality {'close' if qc else 'not close'}")
    L.append("== FINAL ==")
    L += final
    L.append("WHAT THIS RUN CANNOT SHOW: end-to-end task success (the 100-task gate); text agreement over 128 tokens on one request set and one or two long reads is a small sample; "
             "the null is borrowed, not measured here; the 32K default reference may be historic.")
    return "\n".join(L)


def cmd_verdict(a):
    spec = json.load(open(a.spec, encoding="utf-8"))
    c = spec["cmp"]
    out = Path(a.out)
    arms = {}
    for arm in c["order"]:
        p = out / f"{arm}.cmp.json"
        if p.exists():
            arms[arm] = json.load(open(p, encoding="utf-8"))
    tokmode = "the reply text re-encoded with the model's tokenizer (the server returns text, not ids)"
    tok_of = None
    if a.gguf and a.tools_dir and a.q36kv_dir:
        try:
            sys.path.insert(0, a.q36kv_dir)
            import q36kv_gate as G                          # noqa: PLC0415
            _eng, Tokenizer = G.import_engine(a.tools_dir)
            tk = Tokenizer.from_gguf(a.gguf)
            tok_of = lambda t: list(tk.encode(t))           # noqa: E731
        except Exception as e:                              # noqa: BLE001
            say(f"tokenizer unavailable ({type(e).__name__}: {e}): characters are compared instead")
    if tok_of is None:
        tokmode = "CHARACTERS of the reply (the tokenizer was not available): first divergence in characters, capped at 128"
        tok_of = lambda t: list(t)                           # noqa: E731
    kls = {}
    if a.kl and Path(a.kl).exists():
        kd = json.load(open(a.kl, encoding="utf-8"))
        row = (kd.get("lens") or {}).get(str(a.kl_len)) or {}
        for arm, klname in (c.get("kl_arms") or {}).items():
            e = (row.get("arms") or {}).get(klname)
            if e and "mean_kl" in e and not e.get("inert") and not e.get("contaminated_by"):
                kls[arm] = e
    ref = arms.get(c["ref_arm"])
    if ref is None or not ref.get("recs"):
        say("no default arm data: no comparison")
        return 2
    for r in ref["recs"]:
        r["cached"] = ref.get("status") == "cached"
    for arm, rec in arms.items():
        if arm == c["ref_arm"] or not rec.get("recs"):
            continue
        rec["_cmp"] = compare(spec, ref["recs"], rec["recs"], tok_of, c.get("historic_default_long32k_tps"))
    txt = render(spec, a.name, arms, kls, tokmode)
    (out / "verdict.txt").write_text(txt + "\n", encoding="utf-8")
    json.dump({k: {kk: vv for kk, vv in v.items() if kk != "recs"} for k, v in arms.items()}, open(out / "verdict.json", "w"), indent=1, default=str)
    print(txt)
    return 0


# ------------------------------------------------------------------ selftest
def selftest():
    assert first_div([1, 2, 3], [1, 2, 3]) == NEW_TOKENS
    assert first_div([1, 2, 3], [1, 9, 3]) == 1
    assert first_div([1, 2], [1, 2, 3]) == 2
    assert abs(pos_equal([1, 2, 3, 4], [1, 2, 9, 4]) - 0.75) < 1e-9
    m, lo, hi = boot_median([1.0, 1.1, 1.2, 1.3, 1.4])
    assert lo <= m <= hi
    tasks = [{"id": f"t{i}", "prompt": "x" * (480 + 90 * i)} for i in range(150)]
    pk = pick_prompts(tasks, 24)
    assert len(pk) == 24 and pk == pick_prompts(tasks, 24)
    assert len({p["id"] for p in pk}) == 24 and len(pk[0]["prompt"]) < len(pk[-1]["prompt"])
    print("pf_cmp selftest ok")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "serve", "verdict", "selftest"])
    ap.add_argument("--spec")
    ap.add_argument("--repo")
    ap.add_argument("--tasks")
    ap.add_argument("--out")
    ap.add_argument("--name", default="pf_cmp")
    ap.add_argument("--refcache-root")
    ap.add_argument("--ft-dir")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--kl")
    ap.add_argument("--kl-len", type=int, default=4096)
    ap.add_argument("--gguf")
    ap.add_argument("--tools-dir")
    ap.add_argument("--q36kv-dir")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        return selftest()
    if not a.spec or not a.out:
        ap.error("--spec and --out are required")
    if a.cmd in ("plan", "serve") and not (a.repo and a.tasks):
        ap.error("--repo and --tasks are required")
    return {"plan": cmd_plan, "serve": cmd_serve, "verdict": cmd_verdict}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
