# mkspec_tp.py: writes 1190-tp-table-vs-fallback.json (run on the PC or the box: python3 mkspec_tp.py)
import json
D = '/home/dan/clone-of-d/pancake-box/leads-test'
R = '/opt/rocm/core-10.2'
base = "configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json"
stack = {"STRATA_VERIFY_ECAP": "0", "STRATA_VERIFY_ECAP_MIN_ROWS": "5", "STRATA_ADAPT_SWAPS_AUTO": "1", "STRATA_PROMPT_TAIL": "1", "STRATA_PROMPT_TAIL_W": "64",
         "STRATA_ADAPT_KMISS": "2,4", "STRATA_DECODE_TIMING": "1", "STRATA_PF_GEMM": "1", "STRATA_HIPBLASLT_VERBOSE": "1", "STRATA_ROCM_ROOT": R, "ROCM_PATH": R}
args = {"--adapt-every": "1", "--adapt-swaps": "32"}
exe = D + '/build-tp-102/strata'
def arm(extra=None):
    e = dict(stack); e.update(extra or {}); return {"exe": exe, "env": e, "args": args}
common = ["STRATA_ADAPT_SWAPS_AUTO: swaps per round chosen online", "STRATA_PROMPT_TAIL: \d+-token prompt",
          "STRATA_ADAPT_KMISS=2,4: the tier admits", "STRATA_VERIFY_ECAP=0 \(changes the output\)"]
tab = common + ["prefill gemm: hipBLASLt tuning enabled \(73 rows, gfx1100, version 100500\)"]
d = {"base": base,
     "note": "TP1 (table promotion). QUESTION: does the packaged default route (no STRATA_HIPBLASLT_TUNING; the 73-row table found beside the binary, build-tp-102/tuning) load on ROCm 10.2 (hipBLASLt 1.5.0 = key 100500) "
             "and beat the no-table fallback (STRATA_HIPBLASLT_TABLE=off = hipBLASEx) on the cold 64K prefill, IQ2_XS, production flags (STRATA_PF_GEMM=1: only bf16 shapes reach hipBLASLt)? "
             "Expectation from T-2033 / T-2069: 2573 vs 1950 tok/s (+32%); gate >= +10%. NOT RUN.",
     "drift_check": True, "lossy": True, "prefill": True, "cases": ["long64k", "short", "edit"], "reps": 1,
     "arms": {"warmup": arm(), "tp-packaged": arm(), "tp-fallback": arm({"STRATA_HIPBLASLT_TABLE": "off"}), "tp-packaged-late": arm()},
     "proof": {"warmup": tab, "tp-packaged": tab, "tp-packaged-late": tab, "tp-fallback": common},
     "predict": [{"arm": "tp-fallback", "case": "long64k", "lo": -30.0, "hi": -18.0, "why": "T-2033: no table 1950 vs retuned 2573 (-24%)"}],
     "stop": ["tp-packaged without the 'tuning enabled (73 rows, gfx1100, version 100500)' line = INERT (table not found beside the binary, or the runtime is not 10.2): not a result",
              "a tp-packaged arm with 'hipBLASLt summary ... fallbacks=' > 0 or 'Lt fallback' lines: record, do not rank as a pure table arm",
              "more than two slow-regime redos in a row: stop and read the box"]}
json.dump(d, open('1190-tp-table-vs-fallback.json', 'w'), indent=1)
print('spec written')
