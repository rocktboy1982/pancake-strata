#!/usr/bin/env python3
"""q4d_spec.py - spec generator of the Qwen4 deep-dive stages (nan, spec, minp, ple, fp8, prof, hlt).  PC-written 2026-12-05, NOT RUN on the box.

    python3 q4d_spec.py KIND --preset BASE_PRESET.json --out-dir DIR --log ENGINE_LOG
                        [--exe EXE] [--exe-nofp8 EXE2] [--k 3] [--reserve MIB] [--table FILE] [--ple-direct] [--minp 0.3,0.7]

KIND  nan   engine-stability diagnosis (NaN / launch failures in the 5..6-row verify windows and at 31K / 65K prompts)   spec 1810, tier screen
      spec  MTP width K = 2 / 3 / 4 with the verify-window cap fixed at 4 rows (--spec 4 --mtp-max-t K)                   spec 1811, tier confirm
      minp  --spec-min-p 0.3 / 0.5 / 0.7 as per-request overrides in ONE shared start                                       spec 1812, tier screen
      ple   PLE table: default policy (lock) / --ple-io mmap (not locked) / --ple-io ram (+ optional direct)                spec 1813, tier confirm
      fp8   stock build vs the build without STRATA_KV_FP8 (issue 8089)                                                      spec 1814, tier confirm
      prof  prefill GPU time by phase (STRATA_PREFILL_TIMING) + decode GPU stages (STRATA_VERIFY_PROFILE)                  spec 1815, tier screen
      hlt   hipBLASLt table (Qwen4 rows) vs no table                                                                          spec 1816, tier confirm

Writes DIR/<spec>.json, DIR/<spec>.sig.json ({"arm": "regex matched against the engine-started line", ...}, read by q4d_sum.py) and
DIR/q4d-preset.json (the base preset with the log path of this run).  Pure data: no engine, no GPU.  Every arm is stock v0.2.27 + the ONE switch it names.
Verify-window cap: the engine grows a suffix (prompt-lookup) window to --spec + 2 rows when --mtp-max-t is 0 (generate.cpp 5428); the shipped K=3 therefore verifies
5-row windows, and every NaN / launch failure of the q4base run happened in a start that had a 5-row window (UNVERIFIED cause).  --spec 4 --mtp-max-t K keeps
the MTP window at K and the suffix windows at 4 rows (mtp_max_t != 0 skips the growth), so the arms below never form a 5-row window.
"""
import argparse, json, os, re, sys

ROCM_PROOF_NOTE = "ROCm 10.2 (the preset's lib_dirs / env)"
STARTED = r"engine started: .*"          # the server's engine-started line (it names every argument)

KINDS = {"nan": (1810, "q4dnan"), "spec": (1811, "q4dspec"), "minp": (1812, "q4dminp"), "ple": (1813, "q4dple"),
         "fp8": (1814, "q4dfp8"), "prof": (1815, "q4dprof"), "hlt": (1816, "q4dhlt")}


def arm(exe, config=None, args=None, env=None, extra=None):
    a = {"exe": exe}
    if env:
        a["env"] = dict(env)
    if args:
        a["args"] = dict(args)
    if config:
        a["config"] = dict(config)
    if extra:
        a.update(extra)
    return a


def make(kind, o):
    exe = o.exe
    k = o.k
    res = {"--vram-reserve-mib": str(o.reserve)} if o.reserve else {}
    W4 = {"qwen4_mtp_spec": 4}                      # config key -> `--mtp RT --spec 4 --spec-min-p 0.5` (serve/qwen4_kind.py strips --spec / --spec-min-p from args first: do NOT pass them as args)
    def kw(m, extra=None, env=None, e=None, cfg=None):   # an arm with MTP window m rows and the suffix-window cap 4 (no 5-row window)
        args = {"--mtp-max-t": str(m)}
        args.update(res)
        if extra:
            args.update(extra)
        c = dict(W4)
        c.update(cfg or {})
        return arm(e or exe, config=c, args=args, env=env)
    sig, arms, proof, note, cases, extra = {}, {}, {}, "", [], {}
    if kind == "nan":
        cases = ["short", "edit", "longdec32k", "long64k"]
        arms = {"s3stock": arm(exe, config={"qwen4_mtp_spec": 3}),
                "s3res": arm(exe, config={"qwen4_mtp_spec": 3}, args={"--vram-reserve-mib": "1536"}),
                "s3w4": kw(3),
                "s2stock": arm(exe, config={"qwen4_mtp_spec": 2}),
                "s2res": arm(exe, config={"qwen4_mtp_spec": 2}, args={"--vram-reserve-mib": "1536"})}
        sig = {"s3stock": {"--spec": "3", "--mtp-max-t": None, "--vram-reserve-mib": "512"},
               "s3res": {"--spec": "3", "--mtp-max-t": None, "--vram-reserve-mib": "1536"},
               "s3w4": {"--spec": "4", "--mtp-max-t": "3"},
               "s2stock": {"--spec": "2", "--mtp-max-t": None, "--vram-reserve-mib": "512"},
               "s2res": {"--spec": "2", "--mtp-max-t": None, "--vram-reserve-mib": "1536"}}
        note = ("Q4DNAN (PC-written 2026-12-05, NOT RUN): reproduce and localise the q4base failures (non-finite logits in 5-row windows, 'prefill copy_i32: unspecified launch failure' after a 31K prompt). "
                "s3stock = the shipped K=3 (suffix windows up to 5 rows) = positive control; s3res = the same with --vram-reserve-mib 1536 (headroom hypothesis: the driver paused the GPU while Linux moved memory it uses); "
                "s3w4 = K=3 with suffix windows capped at 4 rows (no 5-row window); s2stock / s2res = K=2 (windows up to 4 rows), the arm that died at 31K in q4base (fatal launch failure, no NaN). "
                "Cases short, edit (2.2K), longdec32k, long64k. Judge (q4d_sum.py nan): per start the non-finite count, fatal GPU errors, driver pauses and whether every case generated; an arm is CLEAN with 0 / 0. One start per arm = one sample.")
    elif kind == "spec":
        cases = ["short", "edit"]
        arms = {"k2": kw(2), "k3": kw(3), "k4": kw(4)}
        sig = {n: {"--mtp-max-t": str(m)} for n, m in (("k2", 2), ("k3", 3), ("k4", 4))}
        note = ("Q4DSPEC (PC-written 2026-12-05, NOT RUN): ONE confirm of the MTP width. Arms k2 / k3 / k4 = --spec 4 --mtp-max-t K (MTP window K rows, suffix windows capped at 4 rows, so no arm forms a 5-row window: the NaN class of q4base). "
                "--spec-min-p stays the shipped 0.5. Confirm tier, --reps 6 --block 2: 3 engine starts per arm in the order A B C C B A A B C, 2 passes each (>= 3 starts per arm, A B B A). Cases short + edit (no long cases: the 31K read is the q4dnan question). "
                "q4base had only single noisy values (short 80-132 tok/s for K=3). Judge: q4d_sum.py spec (per-start means, SD, diff vs k3 with the SE of the start means).")
    elif kind == "minp":
        cases = ["short", "edit"]
        mp = [float(x) for x in o.minp.split(",") if x]
        arms = {"base": kw(3)}
        for v in mp:
            arms["minp%d" % round(v * 100)] = dict(kw(3), request_overrides={"spec_min_p": v})
        arms["base-late"] = kw(3)
        extra = {"share_start": True}
        sig = {n: {"--mtp-max-t": "3"} for n in arms}   # one shared start: q4d_sum maps rows by the jsonl, not by the start line
        note = ("Q4DMINP (PC-written 2026-12-05, NOT RUN): --spec-min-p as a PER-REQUEST override (request_overrides.spec_min_p, abtest shared start): ONE engine start holds the base (0.5) and the overrides, so no engine restart per arm. "
                "The args route is INERT on this build: serve/qwen4_kind.py strips --spec-min-p from the args and re-adds 0.5 (so the queued nbft-q4-d1 minp35 / minp70 arms never change the engine). "
                "UNVERIFIED that the server forwards spec_min_p for a Qwen4 GGUF start (the key is in abtest SHARE_TUNE). Screen tier; the expert cache and AcceptCtl state carry over between arms (abtest doc): the base-late arm is the order check.")
    elif kind == "ple":
        cases = ["short", "edit", "long3k"]
        arms = {"dflt": kw(k), "mmap": kw(k, extra={"--ple-io": "mmap"}), "ram": kw(k, extra={"--ple-io": "ram"})}
        sig = {"dflt": {"--ple-io": None}, "mmap": {"--ple-io": "mmap"}, "ram": {"--ple-io": "ram"}}
        if o.ple_direct:
            arms["direct"] = kw(k, extra={"--ple-io": "direct"}, env={"STRATA_PLE_AUTO_RAM": "0"})
            sig["direct"] = {"--ple-io": "direct"}
        note = ("Q4DPLE (PC-written 2026-12-05, NOT RUN): PLE table locked vs not locked. dflt = the engine's residency policy (--ple-io ram chosen by the policy, mlock; the waiter now has an unlimited memlock limit: the log must say 'PLE table locked in RAM' and must NOT say 'lock given back'); "
                "mmap = --ple-io mmap (mapped, never locked: the 'loaded (not locked)' state of q4base); ram = explicit --ple-io ram (lock kept, never given back). direct (only with --ple-direct) reads the table from the HDD at random: pathological on a rotational disk (#605), informational. "
                "MTP K=%d with the 4-row suffix cap (no 5-row window). Confirm tier --reps 6 --block 2 (3 starts per arm). Judge: q4d_sum.py ple: per arm the PLE state lines of its starts (an arm whose proof state is absent is INERT) and decode / prefill means." % k)
    elif kind == "fp8":
        cases = ["short", "edit", "long3k"]
        arms = {"stock": kw(k), "nofp8": kw(k, e=o.exe_nofp8)}
        sig = {"stock": {"exe": exe}, "nofp8": {"exe": o.exe_nofp8}}
        note = ("Q4DFP8 (PC-written 2026-12-05, NOT RUN): v0.2.27 compiles --kv fp8 into every non-default geometry (add_compile_definitions(STRATA_KV_FP8=1) in strata_geometry.cmake). Issue 8089 (RX 7900 XTX, built from source) measured 4K decode 154/141 -> 196 tok/s (one probe) "
                "when the one line is removed and --kv int8 is used (THIRD-PARTY, reported by a user, not reproduced). Same flags, same MTP K=%d / 4-row cap; the ONLY difference is the binary (stock build-q4l-102 vs build-q4l-nofp8-102 made by q4dmkfp8). "
                "Confirm tier --reps 6 --block 2. Exactness: --kv int8 never runs the fp8 branches (the issue's claim, UNVERIFIED): the first-prompt text hash must equal between the arms." % k)
    elif kind == "prof":
        cases = ["short", "edit", "long3k", "long10k", "long64k"]
        e1 = {"STRATA_PREFILL_TIMING": "1"}
        e2 = {"STRATA_DECODE_TIMING": "1", "STRATA_VERIFY_PROFILE": "1"}
        arms = {"pfprof": arm(exe, config={"qwen4_mtp": None, "qwen4_mtp_mode": None}, args=dict(res), env=e1),
                "dprof": kw(k, env=e2)}
        sig = {"pfprof": {"--mtp": None}, "dprof": {"--mtp": "*"}}
        note = ("Q4DPROF (PC-written 2026-12-05, NOT RUN): where the time goes. pfprof (no MTP drafter: more VRAM, no 5-row window) prints 'strata prefill timing: N tokens, GPU timeline ... phases' per prompt (STRATA_PREFILL_TIMING) and "
                "(no hipBLASLt census here: the stock v0.2.27 engine has no STRATA_HIPBLASLT_REPORT; the census of table misses comes with the q4dhlt arm). dprof (MTP K=%d, cap 4) prints 'strata decode GPU stages (ms/window)' (STRATA_DECODE_TIMING + STRATA_VERIFY_PROFILE). "
                "Kill rule (owner): dense-GEMM share of the prefill GPU timeline < 10%% = hipBLASLt rows are dead; q4d_sum.py prof writes q4dprof.verdict with an UPPER BOUND (the phases whose GEMMs can route through hipBLASLt: hc read parts, qsa proj, qsa indexer gemms, gdn out proj, router+shared). "
                "The profile events add a little time: judge shares, not tok/s." % k)
    elif kind == "hlt":
        cases = ["short", "long3k", "long10k"]
        arms = {"base": kw(k, env={"STRATA_HIPBLASLT_VERBOSE": "1"}),
                "tab": kw(k, env={"STRATA_HIPBLASLT_TUNING": o.table or "<Q4_TABLE>", "STRATA_HIPBLASLT_VERBOSE": "1"})}
        sig = {"base": {"_not_log": "hipBLASLt tuning enabled"}, "tab": {"_log": "hipBLASLt tuning enabled"}}
        proof = {"tab": [r"prefill gemm: hipBLASLt tuning enabled \([0-9]+ rows, gfx1100, version 100500\)"]}
        note = ("Q4DHLT (PC-written 2026-12-05, NOT RUN): table on / off. tab = STRATA_HIPBLASLT_TUNING=<the q4dtune table: the stock gfx1100 100500 rows + the 23 Qwen4 (n,k,ldy) rows of the gfx1151 q4_lite set at T 1024 / 2048 / 4096>, base = no table (a stock hand build has none). "
                "base = NO hipBLASLt state at all: the q4base engine log has no 'prefill gemm' line, i.e. the packaged-table lookup (<exe dir>/tuning/) found nothing on this hand build and the bf16 projections run on hipBLASEx (UNVERIFIED reading of gemm.cu create_hipblaslt_state). "
                "tab proves itself with 'prefill gemm: hipBLASLt tuning enabled (N rows, gfx1100, version 100500)'; STRATA_HIPBLASLT_VERBOSE=1 lists the shapes the table still misses ('Lt fallback; no calibration') once each. "
                "Only run when q4dprof wrote VERDICT=GO. Exactness E1 (another solution of the same GEMM: last-bit differences). Confirm tier --reps 6 --block 2.")
    else:
        raise SystemExit("unknown kind")
    spec_id, name = KINDS[kind]
    for n in arms:
        proof.setdefault(n, [r"strata serve: prompt [0-9]+ tokens"])
    spec = {"base": os.path.join(o.out_dir, "q4d-preset.json"), "note": note, "drift_check": False, "lossy": False,
            "prefill": any(c.startswith("long") and not c.startswith("longdec") for c in cases), "reps": 1, "cases": cases, "arms": arms, "proof": proof,
            "stop": ["a start whose engine log shows 'fatal GPU error' or 'non-finite logits' is a FINDING, not a measurement: the arm is UNSTABLE; report counts",
                     "an arm whose proof line is absent is INERT, not a result",
                     "free disk on the nvme below 25 GiB: stop the stage", "total wall above the stage cap: the stage timeout ends it; re-run the missing arms only"]}
    spec.update(extra)
    return spec_id, name, spec, sig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=sorted(KINDS))
    ap.add_argument("--preset", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--exe", default="/home/dan/clone-of-d/pancake-box/leads-test/build-q4l-102/strata")
    ap.add_argument("--exe-nofp8", default="/home/dan/clone-of-d/pancake-box/leads-test/build-q4l-nofp8-102/strata")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--reserve", type=int, default=0, help="--vram-reserve-mib for every arm (0 = the preset's 512)")
    ap.add_argument("--table", default="")
    ap.add_argument("--ple-direct", action="store_true")
    ap.add_argument("--minp", default="0.3,0.7")
    o = ap.parse_args(argv)
    if o.k not in (2, 3, 4):
        print("q4d_spec: --k must be 2, 3 or 4", file=sys.stderr)
        return 2
    os.makedirs(o.out_dir, exist_ok=True)
    pre = json.load(open(o.preset, encoding="utf-8"))
    pre["log"] = o.log
    pre["exe"] = o.exe
    json.dump(pre, open(os.path.join(o.out_dir, "q4d-preset.json"), "w"), indent=1)
    spec_id, name, spec, sig = make(o.kind, o)
    fn = "%d-%s.json" % (spec_id, name)
    p = os.path.join(o.out_dir, fn)
    json.dump(spec, open(p, "w"), indent=1)
    json.dump(sig, open(p[:-5] + ".sig.json", "w"), indent=1)
    print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
