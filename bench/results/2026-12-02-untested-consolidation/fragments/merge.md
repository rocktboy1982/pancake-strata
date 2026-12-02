# Fragment merge: integration of the dev-port-* branches into dev-merged (PC side)

Branch `dev-merged` off origin/dev (0e9fe9909): e3 (e, e2), f2b (f), b2, b3, j (which carries c, f2a, b3 and its own work), g, h, i, d, agentsmd, dev-fix-ctest. Nothing was run on a GPU.

## Excluded (owner rules)

| name | reason |
|---|---|
| STRATA_HIP_LDS_SYNC (group B, 4e57ced97) | our result T-815 is DROP (-18.8%): code (nw_sync_lds in moe_fused_iq.cu) reverted; it never had a register entry (compile-time macro) |
| fragile_recheck.hpp, standin_pool.hpp, fragile_recheck_test (group E) | HotRod stand-in family CLOSED by gate 210 / T-961 |
| STRATA_SER, STRATA_SER_POOL, STRATA_SER_LAYERS (group B3) | arms flat (T-628, T-633, T-901): switches, register entries and the SER block in expert_source.cpp removed; the weight plumbing (GpuPlanSink::skip_w, pool_weights_wanted, wskip_experts) is kept for MISS_BUDGET / SHADOW_MISS_W |

## Deduplicated

STRATA_TUNE / STRATA_CONV_ROUTE (f2a and c/j: one copy), STRATA_Q36_FA / STRATA_Q36_ATT_GROUPED (c and the b2 cherry-pick), idle sleep (e2 / f2a), session streaming order fix (f2b), hip_compat pointer attributes (already on dev), trailing reminder, duplicate CMake tests (group E host tests vs cpu.cmake), head_wide_parity, wtrace record numbering (record 6 = expert norms as written by the engine; the A56 target-probability record is read as record 8).
