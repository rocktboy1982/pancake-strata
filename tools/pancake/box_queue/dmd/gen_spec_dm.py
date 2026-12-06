# Regenerates spec 1176 (per-shape dual dispatch, branch dm-disp; PC session 2026-12-03, NOT RUN).  python gen_spec_dm.py OUTDIR
# Modelled on gen_spec_t5.py (spec 1175): the d24 harness + env-hl102d.sh (ROCm 10.2 libs: the p24wt harness hardcodes the 10.0 library path and voided two screens), screenp.sh with a low prefill floor.
import json, os, sys
out = sys.argv[1] if len(sys.argv) > 1 else '.'
D = '/home/dan/clone-of-d/pancake-box/leads-test'
T = D + '/tune-dmd'
STACK = {"STRATA_VERIFY_ECAP": "0", "STRATA_VERIFY_ECAP_MIN_ROWS": "5", "STRATA_ADAPT_SWAPS_AUTO": "1", "STRATA_PROMPT_TAIL": "1",
         "STRATA_PROMPT_TAIL_W": "64", "STRATA_ADAPT_KMISS": "2,4", "STRATA_DECODE_TIMING": "1", "STRATA_HIPBLASLT_VERBOSE": "1", "STRATA_HIPBLASLT_REPORT": "1"}
ARGS = {"--adapt-every": "1", "--adapt-swaps": "32"}
R102 = "/opt/rocm/core-10.2"
E = D + "/build-dm-disp/strata"                         # branch dm-disp on ROCm 10.2, made by stage dmdmake
TUNED = D + "/tune102p/gfx1100-hipblaslt-100500.txt"    # the retuned 73-row library table of stage tune102p: the library side of every arm
TABLE = T + "/table/pf-dispatch-gfx1100-100500.txt"     # the harness table (stage dmdh2h102, copied by dm_prep.sh)

def arm(pf_gemm=True, dispatch=None, table=None, bf16=False, margin=None, big_scratch=False):
    env = dict(STACK); env["STRATA_ROCM_ROOT"] = R102; env["ROCM_PATH"] = R102
    env["STRATA_HIPBLASLT_TUNING"] = TUNED
    if pf_gemm: env["STRATA_PF_GEMM"] = "1"
    if dispatch:
        env["STRATA_PF_DISPATCH"] = dispatch
        env["STRATA_PF_DISPATCH_TABLE"] = table
        if bf16: env["STRATA_PF_DISPATCH_BF16"] = "1"
        if margin is not None: env["STRATA_PF_DISPATCH_MARGIN_PCT"] = str(margin)
        if dispatch == "auto":
            env["STRATA_HIPBLASLT_AUTOTUNE_BUDGET_S"] = "120"
            env["STRATA_HIPBLASLT_AUTOTUNE_MAX_MIB"] = "4096"   # the default 768 MiB skips every shape with N >= 10240 at T 8192: the pass names them, but we want them timed
    return {"exe": E, "env": env, "args": dict(ARGS)}

P_STACK = ["STRATA_ADAPT_SWAPS_AUTO: swaps per round chosen online", r"STRATA_PROMPT_TAIL: \d+-token prompt", "STRATA_ADAPT_KMISS=2,4: the tier admits",
           r"STRATA_VERIFY_ECAP=0 \(changes the output\)"]
P_ON = r"prefill gemm: hipBLASLt tuning enabled \(\d+ rows, gfx1100, version 100500\)"
P_TBL = r"prefill gemm: pf dispatch: mode=table file=[^ ]+ arch=gfx1100 version=100500 bf16=%s margin_pct=\d+ rows=[1-9]\d* dense=\d+ library=\d+ "
P_AUTO_ON = r"prefill gemm: pf dispatch: mode=auto file=[^ ]+ arch=gfx1100 version=100500 bf16=%s margin_pct=\d+ rows=(?:%s)"
P_AUTO_DEC = r"prefill gemm: pf dispatch auto: (f16|bf16) N=\d+ K=\d+ ldy=\d+ T=\d+ -> (dense|library) \("
P_AUTO_SUM = r"prefill gemm: pf dispatch auto: planned=\d+ dense=\d+ library=\d+ no_result=\d+ covered_by_file=%s "
proof = {
 "warmup": P_STACK + [P_ON],
 "base": P_STACK + [P_ON],
 "lib-f16": P_STACK + [P_ON],
 "disp-table": P_STACK + [P_ON, P_TBL % "off"],
 "disp-table-bf16": P_STACK + [P_ON, P_TBL % "on"],
 "disp-auto": P_STACK + [P_ON, P_AUTO_ON % ("off", r"0 \(no file read\)|0 refused"), P_AUTO_DEC, P_AUTO_SUM % r"0" + r".*cache_written=1"],
 "disp-auto-cached": P_STACK + [P_ON, P_AUTO_ON % ("off", r"[1-9]\d* dense="), P_AUTO_SUM % r"[1-9]\d*"],
 "disp-auto-bf16": P_STACK + [P_ON, P_AUTO_ON % ("on", r"0 \(no file read\)|0 refused"), P_AUTO_DEC, P_AUTO_SUM % r"0" + r".*cache_written=1"],
 "base-late": P_STACK + [P_ON],
}
arms = {
 "warmup":           arm(),
 "base":             arm(),                                                   # legacy: f16 dense projections on our kernel (STRATA_PF_GEMM=1), bf16 on the tuned hipBLASLt table
 "lib-f16":          arm(pf_gemm=False),                                      # f16 on the library too: the cost of NOT having our dense kernel
 "disp-table":       arm(dispatch="table", table=TABLE),
 "disp-table-bf16":  arm(dispatch="table", table=TABLE, bf16=True),
 "disp-auto":        arm(dispatch="auto", table=T + "/cache-auto/pf-dispatch-gfx1100-100500.txt"),
 "disp-auto-cached": arm(dispatch="auto", table=T + "/cache-auto/pf-dispatch-gfx1100-100500.txt"),
 "disp-auto-bf16":   arm(dispatch="auto", table=T + "/cache-auto-bf16/pf-dispatch-gfx1100-100500.txt", bf16=True),
 "base-late":        arm(),
}
note = ("Per-shape dual dispatch (hybrid program item 8; branch dm-disp = origin/dev 48e50a926 + STRATA_PF_DISPATCH, built by stage dmdmake as build-dm-disp on ROCm 10.2; all switches default OFF, exactness class E1). "
 "QUESTION: does choosing, per prompt-GEMM shape, between the library (tuned hipBLASLt table) and OUR dense WMMA kernel from a MEASURED table beat the fixed legacy order (f16 on our kernel when STRATA_PF_GEMM=1, bf16 on the library) on cold long-prompt prefill? "
 "KNOWN: T-2034 measured our dense kernel 0-6% faster than the library path on some f16 shapes; hlh2h (T-2095 area) measured the best library solution at 62.7 TFLOPS on bf16 8192x10240x2560 and our dense f16 kernel ~74 TFLOPS in earlier probes; the bf16-vs-dense comparison was never measured (the hook was off) and is the first deliverable of stage dmdh2h102. "
 "Arms (all ROCm 10.2, tuned 73-row library table, STRATA_HIPBLASLT_REPORT=1): base = legacy (PF_GEMM=1); lib-f16 = PF_GEMM unset (f16 on the library); disp-table = STRATA_PF_DISPATCH=table with the table of dmdh2h102 (f16 only); disp-table-bf16 = + STRATA_PF_DISPATCH_BF16=1 (the new bf16 kernel: NEVER RUN ON A GPU before dmdunit says it is right); "
 "disp-auto = STRATA_PF_DISPATCH=auto with an EMPTY cache folder (the engine times the seed shapes at start: read the per-shape lines 'pf dispatch auto: <shape> -> dense|library (library X ms, dense Y ms)' and the summary line 'seconds='); "
 "disp-auto-cached = the same file read back (second start must time nothing: covered_by_file > 0, planned small); disp-auto-bf16 = auto + BF16=1 with its own cache folder. "
 "ACCEPTANCE: (1) a dispatch arm is never slower than base by more than the noise (3%): the margin rule (3% default) is the hard guard; (2) disp-table equals disp-auto on the shapes both cover (same choices up to noise: read both lines); "
 "(3) startup cost of the auto pass <= STRATA_HIPBLASLT_AUTOTUNE_BUDGET_S (120) + 10 s (summary seconds=); (4) the second start costs about nothing; (5) E1: quality_gate / task_gate run BEFORE any default (guarded stages are NOT written here). "
 "READ: the engine log first lines (proof regexes): an arm whose pf dispatch line is missing is INERT. The HC down shape (bf16 N 320 K 10240) is pinned by STRATA_HCD_EXACT only when that switch is set (it is not in this stack); it is ineligible for the dense kernel anyway (N < 1024). "
 "The auto pass runs at engine start with the box idle, never on a request and never inside a graph capture. ESTIMATE of cost (not measured): 9 starts x 1 case, about 4-6 min per start (hlauto estimate; the auto pass adds at most 120 s).")
spec = {
 "base": "configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json",
 "note": note,
 "drift_check": True, "lossy": True, "prefill": True,
 "cases": ["long64k"], "reps": 1,
 "proof": proof,
 "predict": [
  {"arm": "lib-f16", "case": "long64k", "lo": -8.0, "hi": 0.0, "why": "DERIVED not measured: T-2034 put our dense kernel 0-6% ahead of the library path on f16 shapes, so f16 on the library should lose at most that share of the f16 GEMM time (a fraction of prefill)"},
  {"arm": "disp-table", "case": "long64k", "lo": -2.0, "hi": 5.0, "why": "DERIVED not measured: the table can only move shapes where our kernel won the harness by more than 3%; on f16 shapes the legacy order already uses our kernel, so the expected change is 0 to a few percent (bf16 shapes stay on the library without the bf16 switch)"},
  {"arm": "disp-table-bf16", "case": "long64k", "lo": -3.0, "hi": 8.0, "why": "UNVERIFIED: depends on the bf16 head-to-head of dmdh2h102 (never measured); the bf16 projections are a large share of the prompt GEMM FLOPs"},
  {"arm": "disp-auto", "case": "long64k", "lo": -3.0, "hi": 5.0, "why": "DERIVED: same choices as disp-table when the pass agrees with the harness; the start costs the auto pass time"},
  {"arm": "disp-auto-cached", "case": "long64k", "lo": -3.0, "hi": 5.0, "why": "same rows as disp-auto read from the file"},
  {"arm": "disp-auto-bf16", "case": "long64k", "lo": -3.0, "hi": 8.0, "why": "UNVERIFIED, as disp-table-bf16"}],
 "stop": [
  "an arm whose proof lines count 0 did not run its switch: INERT, not a result (disp-table without the 'pf dispatch: mode=table ... rows=N' line = the table was refused or the switch was not read: read the line, it names the reason)",
  "a dispatch arm slower than base by more than the drift (3%): the hard guard failed: stop, keep the per-shape lines, do not promote",
  "the auto pass summary seconds= above the budget (120) + 10: the budget is not respected: stop and read the per-shape lines",
  "disp-auto-cached shows covered_by_file=0 or cache_written=1 with planned > 0 for shapes it should have read: the file was not reused: stop",
  "more than two slow-regime redos in a row (cold 32K prefill under 1780 on the stack controls): stop and read the box (disk)"],
 "arms": arms,
}
json.dump(spec, open(os.path.join(out, "1176-dm-pf-dispatch.json"), "w"), indent=1)
print("wrote", os.path.join(out, "1176-dm-pf-dispatch.json"), "arms", list(arms))
