# Regenerates the T2 spec 1172 (hipBLASLt program, hipb-all; PC session 2026-12-03, NOT RUN).  python gen_specs2.py OUTDIR
import json, sys, os
out = sys.argv[1] if len(sys.argv) > 1 else '.'
D = '/home/dan/clone-of-d/pancake-box/leads-test'
T = D + '/tune102v3'
STACK = {"STRATA_VERIFY_ECAP": "0", "STRATA_VERIFY_ECAP_MIN_ROWS": "5", "STRATA_ADAPT_SWAPS_AUTO": "1", "STRATA_PROMPT_TAIL": "1",
         "STRATA_PROMPT_TAIL_W": "64", "STRATA_ADAPT_KMISS": "2,4", "STRATA_DECODE_TIMING": "1", "STRATA_PF_GEMM": "1", "STRATA_HIPBLASLT_VERBOSE": "1",
         "STRATA_HIPBLASLT_REPORT": "1", "STRATA_HIPBLASLT_TABLE_STRICT": "1"}
ARGS = {"--adapt-every": "1", "--adapt-swaps": "32"}
R102 = "/opt/rocm/core-10.2"
E102 = D + "/build-hb-102/strata"       # branch hipb-all on ROCm 10.2, made by stage hlallmake

def arm(table, namekey):
    env = dict(STACK); env["STRATA_ROCM_ROOT"] = R102; env["ROCM_PATH"] = R102
    env["STRATA_HIPBLASLT_TUNING"] = table
    if namekey: env["STRATA_HIPBLASLT_NAMEKEY"] = "1"
    return {"exe": E102, "env": env, "args": dict(ARGS)}

P_STACK = ["STRATA_ADAPT_SWAPS_AUTO: swaps per round chosen online", r"STRATA_PROMPT_TAIL: \d+-token prompt", "STRATA_ADAPT_KMISS=2,4: the tier admits",
           r"STRATA_VERIFY_ECAP=0 \(changes the output\)"]
P_ON = r"prefill gemm: hipBLASLt tuning enabled \(\d+ rows, gfx1100, version 100500\)"
P_CLEAN = "hipBLASLt table: file=[^ ]+ version=[0-9]+ rows=[0-9]+ applied=[0-9]+ rejected=0 "
P_V3 = r"hipBLASLt V3 table \(rows keyed by solution-name hash\): STRATA_HIPBLASLT_NAMEKEY=1: rows are resolved by name"
P_NK = r"hipBLASLt namekey applied_index=\d+ applied_name=\d+ applied_alt=\d+ rejected_missing=\d+"
proof = {"warmup": P_STACK + [P_ON],
         "nk-v1": P_STACK + [P_ON, P_CLEAN], "nk-v1-late": P_STACK + [P_ON, P_CLEAN],
         "nk-v3": P_STACK + [P_ON, P_V3, P_CLEAN, P_NK],
         "nk-v3-mut": P_STACK + [P_ON, P_V3, "STRATA_HIPBLASLT_NAMEKEY: rejected by name dtype=bf16", "hipBLASLt table: file=[^ ]+ version=[0-9]+ rows=[0-9]+ applied=[0-9]+ rejected=[1-9]",
                                 r"hipBLASLt namekey applied_index=\d+ applied_name=\d+ applied_alt=\d+ rejected_missing=[1-9]"]}
arms = {
 "warmup":     arm(T + "/nk-v1/gfx1100-hipblaslt-100500.txt", False),
 "nk-v1":      arm(T + "/nk-v1/gfx1100-hipblaslt-100500.txt", False),
 "nk-v3":      arm(T + "/nk-v3/gfx1100-hipblaslt-100500.txt", True),
 "nk-v3-mut":  arm(T + "/nk-v3-mut/gfx1100-hipblaslt-100500.txt", True),
 "nk-v1-late": arm(T + "/nk-v1/gfx1100-hipblaslt-100500.txt", False),
}
note = ("T2 of the hipBLASLt program (branch hipb-all = origin/dev + T2 name-keyed V3 tables + T3 table health + T4 tuner, built by stage hlallmake as build-hb-102 on ROCm 10.2, NAMEKEY default OFF). "
 "QUESTION: does a V3 table (rows keyed by the SOLUTION-name hash, STRATA_HIPBLASLT_NAMEKEY=1) serve the same solutions as the V1 index table, at the same speed, and are rows whose name is unknown REFUSED instead of applied by a stale index? "
 "Tables: all three come from ONE tuner run (stage hlnk-tune: tune_hipblaslt --format v3 on 10.2, MODE full) via nk_tables.py: nk-v1 = the same rows by index only; nk-v3 = the V3 table with NAMEKEY=1; nk-v3-mut = the V3 table with the solution hash of the two highest-T bf16 rows altered "
 "and their alternates removed (those two rows must say 'rejected by name' and be served by hipBLASEx, never by their index). nk-v1-late repeats nk-v1 to bracket drift. Every arm sets STRATA_PF_GEMM=1, STRATA_HIPBLASLT_VERBOSE=1, STRATA_HIPBLASLT_REPORT=1 (T3 startup/exit table line) and STRATA_HIPBLASLT_TABLE_STRICT=1. "
 "ACCEPTANCE (hipBLASLt T2 report): nk-v3 equals nk-v1 within drift (+-2% cold 64K); nk-v3 'applied_index' = rows resolved and NO 'applied_name'/'applied_alt' on the same build; the mutated arm prints 'rejected by name' lines and rejected_missing >= 1 and its table line shows rejected >= 1. "
 "ESTIMATE of cost (not measured): 5 starts x 1 case, about 4-6 min per start (T-2033 a102p: 34 min for 6 starts x 5 cases) = about 25-30 min. The catalog build time (first getAllAlgos of a V3 arm) is in the engine log: first real measurement of plan unknown U1. "
 "LOSSY-POSSIBLE: a row applied by name or alternate on another build is E1 (same math, last bits may differ); on this build the index path is E0. NOT RUN (PC session 2026-12-03).")
spec = {"base": "configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json", "note": note, "drift_check": True, "lossy": True, "prefill": True,
        "cases": ["long64k"], "reps": 1, "proof": proof,
        "predict": [
          {"arm": "nk-v3", "case": "long64k", "lo": -2.0, "hi": 2.0, "why": "same solutions as nk-v1 on the same build (index path verified by hash): within drift; the catalog build is paid at the start, not in the timed prefill"},
          {"arm": "nk-v3-mut", "case": "long64k", "lo": -8.0, "hi": 1.0, "why": "DERIVED not measured: two rows fall back to hipBLASEx (5.1x slower than the tuned solution on a 6.6% share of the cold read, T-2010/T-2032); the loss depends on how much of the share those two shapes carry"}],
        "stop": [
          "an arm whose proof lines count 0 did not run its switch: INERT, not a result (nk-v3 without the 'rows are resolved by name' line = NAMEKEY was not read or the table is not V3)",
          "nk-v3 prints any 'applied by name' / 'differs from the index-selected solution' line on this build: the index no longer names the tuned solution here: the tuner and the engine are not the same build: stop and read hlnk-tune's header and catalog lines",
          "nk-v3-mut without a 'rejected by name' line, or with its two rows still served (fallbacks=0 in the summary and rejected=0): the name guard is inert: stop",
          "more than two slow-regime redos in a row (cold 32K prefill under 1780 on the stack controls): stop and read the box"]}
spec["arms"] = arms
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "1172-hl-nk-v3-name-key.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(spec, f, indent=1, ensure_ascii=False)
print("wrote", os.path.join(out, "1172-hl-nk-v3-name-key.json"))
