# Inventory D: prefill (kept changes only)

Source: `git diff 146df3c46 origin/port/rdna3-decode` (1b7b6b777) over src/prefill, include/strata/prefill,
program/prefill_plan.hpp. Target: v0.2.23 (3cc9d598d). Read-only; nothing built or run.
"Kept" = on in the daily preset (flashnext-iq2_xs-fast-hip.json) or the updated arm (updated-hip.json, specs 220/222),
or a default-on item / bug fix. "compared" = both sides' code read.

## Main finding
The diff is large (39 files, +13k lines) but almost all of it is opt-in work that was never adopted.
Cross-check: origin/updated-strata-v0.2.17 (T-1007, the tested updated arm ported to v0.2.17) changes only
2 lines in engine/src/prefill. That port did not cover the later daily-only EQUAL_TAIL or the default-on cache.

## Kept items that involve our code

| # | Item (switch) | Our files | Upstream v0.2.23 | Verdict | Output | Effort | Compared |
|---|---|---|---|---|---|---|---|
| 1 | hipBLASLt descriptor cache, default on (STRATA_HIPBLASLT_DESC_CACHE; ca2f1eecc, item 80). Cite MOD_PLAN.md:750 default-on, README.md:641. No T-id found; LEADS notes no measured gain | src/prefill/gemm.cu (HipLtDescKey, hipblaslt_descriptors, mutex, atomic counters) | absent: engine/src/prefill/gemm.cu:514 makes descriptors per call | PORT (hand merge; leave out hipblaslt_no_workspace/f16_on/keep_f16 hunks, which are unadopted) | exact | S-M | yes |
| 2 | Prefill hook for STRATA_GR_RDNA_Q8 (both presets; T-1016/T-1024 INCONCLUSIVE, not removed) | prefill.cpp, 2 sites (042a9ef7b) | prefill.cpp:5093 and :9293 test only hc_q8. T-1007 form: accept hc_q8 OR hc_r8, then call hc_bf16_view | PORT, only together with the decode-side hc_r8 loader and hc_bf16_view branch (core/kernels owner). Drop if item 3 resolves to upstream's Q8. Also check :3991 (hc_q8_to_bf16) cannot receive an r8 weight (not traced) | lossy | S | yes (hook) |
| 3 | GR_RDNA, GR_RDNA_A8, GR_INJ_UP, GR_FUSED (presets; kernels in src/kernels, NOT my area, hand-off) | src/kernels/cuda/rdna_gr.cu | engine/src/kernels/cuda/rdna_gr.cu has GR_RDNA, GR_FUSED, int8-activation down_a8 + up<Q8,A8> with inject rows, used when s_down/s_up exist (HC_Q8). No GR_RDNA_Q8/A8/INJ_UP names or hc_r8 | UPSTREAM-HAS-EQUIVALENT (likely, via HC_Q8=1); A/B against our r8 layout (fp16 scales, BF16 copies off card). Keep upstream's #6730/#6760 barrier fix | lossy (T-1029 G2 / T-1032 list A8, INJ_UP, FUSED; our env.def calls INJ_UP/FUSED bitwise: conflict) | owner of kernels | partial (upstream read; ours by symbols only; no bit comparison) |
| 4 | STRATA_PREFILL_EQUAL_TAIL=1 (daily preset only; D13 trial, T-679 -1.7..+1.1%; left out of updated-strata) | prefill_plan.hpp, generate.cpp, chunk_plan.py, prefill_plan_test | equal_cut_rule.hpp + generate.cpp ~11182: equal cut is DEFAULT on one GPU when PREFILL_FUSED && !PREFILL_MMQ (hip.cmake defines FUSED; no MMQ define found in engine cmake) | UPSTREAM-HAS-EQUIVALENT: drop the key. Not identical: upstream minima are 5400 (2 chunks) / 6144 (3+) vs our 8192 and 256-token rounding; a host-aware plan takes balanced_chunk | lossy (chunk geometry) | none | yes |
| 5 | #5273 KVA guard: seq_start read only if stream_all (5735ae7ac, T-573..T-575). Bug fix on an opt-in path, in no preset | prefill.cpp, 3 sites | prefill.cpp ~5080, ~5218, ~5350 still unguarded; seq_start filled only if stream_all | PORT (optional). I did not prove kva_layer can occur without stream_all in v0.2.23 | exact | S | yes (sites) |

## Kept bug fixes already upstream (do nothing)
- MMQ row-id margin (55b8c26bd, 131cca3fc): mmq_ids_margin.hpp used at gemm.cu:1417, prefill.cpp:3075. Compared (call sites).
- Stall report names the compute stream (65da6516f, an upstream cherry-pick): WatchedStream at prefill.cpp:4222. Compared.
- Layer-major group-scratch cap (cfcde96a3, prefill part): prefill.cpp:8246 is the same expression. Compared. The route_prior and kv_stream parts of that commit are kernels (not compared; hand-off).
- gfx1100 hipBLASLt 100401 table (T-096, in presets): same blob in terminal/tools/hip/. Compared. Preset path must use terminal/tools/hip/.
- 95b MMQ=OFF stubs (20733fb77): upstream has its own mmq_absent.cpp etc. Not compared; do not port.

## Preset keys that are upstream switches (config work, no port)
PF_GROUP_SCRATCH, PF_HC_REGION, HC_Q8, PREFILL_CPU_SHARE(+_MAX), HIP_WMMA, SELECT_WMMA, PREFILL_AUTO_MAX, PF_FUSED,
STAGER_RING, GDN_HEAD/CHUNKED/PP/CONVL2/NOY, PF_GEMM, PF_PAD, HC_UPMIX, PF_HCDOWN, PA_FAST, PF_F16, PREFILL_RING,
HIPBLASLT_TUNING. All names exist in the merge base and v0.2.23. I saw no removed line in our prefill.cpp diff naming
the kernel switches; implementations upstream NOT compared (upstream changed them heavily).
Evidence: T-1011 KEEP (PF_GEMM, PF_PAD, PF_GROUP_SCRATCH, GDN_CHUNKED, GDN_NOY, HIPBLASLT_TUNING, GR_RDNA_A8; several
weak/mixed). T-1029 G1 gate PASS (HC_UPMIX, PF_HCDOWN). T-1027 drops GDN_CHUNKED_MIN (in no preset).
T-1032: the final gate REJECTS all arms against stock v0.2.16, cause not attributed.

Traps (values change meaning or override new defaults):
- PF_F16: our base takes only '1'; presets "2" meant OFF. In v0.2.23 '1' or '2' turn F16 on, and '2' also selects the
  128-token native_h11p kernel; it is the gfx11 default. Our adopted "1" (T-820 +15..17%, gate T-828 PASS; lossy) would
  override that default. The q2_0 configs' "2" flips from off to on. A/B unset (=2) vs 1; re-gate. (Compared.)
- gfx11_extra.hpp sets defaults only when unset: GDN_PP=2 upstream vs our 1; GDN_CHUNKED stays opt-in upstream on gfx11
  for a 4K+ prefill KL reason, while our preset forces 1. Upstream also defaults PF_DM16, PF_P1A, PF_P1A_L2.
- HC_Q8=0 in our preset turns off upstream's gfx11 Q8 default (see item 3).

## Upstream 0.2.19-0.2.21 RDNA3 prefill and #6776
0.2.19: a2ca43e53, 7c3f971e1, 34b82b540, bbb22af24 (WMMA/NVFP4 prefill, h11p PF_F16=2, moe_p1a FL=3, gfx11 defaults).
#6776: a2ca43e53 added a float4 path in gr_write_norm_rs that summed squares in another order; rs differed in the last
bit and 10/300 answers changed on gfx1151. Fixed by ed5bff88c (first tag v0.2.21, in v0.2.23), with a bitwise parity
test. Nothing to port. Do NOT copy our older kernels.cu over upstream's. Any prompt speed or quality baseline from
upstream 0.2.19/0.2.20 on RDNA3 carries that defect. (Compared: commit diff.)

## Porting order
1. Config pass on stock v0.2.23: resolve the traps, drop EQUAL_TAIL, fix the table path; benchmark and quality-gate.
2. Item 1 (independent, exact; check STRATA_HIPBLASLT_VERBOSE hit counts).
3. Item 5 (independent, small).
4. Items 3 then 2: first A/B upstream HC_Q8=1 + GR_RDNA(+GR_FUSED); port hc_r8 and the 2-line hook only if ours wins.

## Excluded (not kept; list only)
Closed/dropped/no gain: PF_AHEAD (+_DEPTH/_KV/_MIN/_SLOTS), PF_LEAN_ISSUE, PF_COPY2, PF_GG_DEFER (T-846); PF_SEL_BATCH, KV_PF_RESIDENT (T-614 DROP), KV_STAGE_REQ, PREFILL_POOL_RETRY (T-614, within noise); PF_F16_VAR_BM(16)/MOE_MAX_BM (T-801); PF_COMBINE_WRITE and its T-630 guard (T-800); never adopted/never tested: PF_COPY_BATCH, PF_GU_EXACT(+_MINT/TENSILE), PF_DOWN_STREAMS, PF_DQ_OVERLAP, PF_SPLIT_ACTUAL, PF_MOE_XLDS, PF_SWIGLU_Q8, PREFILL_SWIGLU_QUANT, HC_WN4, HC_GATED16, NW_COLSKIP, MMQ_LINEAR, HIP_LDS_SYNC, PREFILL_STANDIN/ROUTE_BUDGET, STOP_LAYERS (upstream has the name; not compared), PLE_* (items 79/82), STAGER_PROBE, GDN_SNAP_IN_CHUNK, WMMA_GEMM (T-105), SEL_OVERLAP and other diagnostics, FK-28 ADAPT_PROMPT counts, and the parity tests/build fixes serving these.

## Limits
"No preset" was checked against fast-hip, updated-hip, q2_0-fast-hip-adopted and spec 220/222 arm envs. No full
hunk-by-hunk audit of unswitched lines in kernels.cu, moe_*.cu or prefill.cpp; the list of unswitched fixes comes from
commit messages plus the hunk summary.

## DQ_FAST (now in scope by owner decision: port, test first, drop if not OK)

### What it is
STRATA_DQ_FAST=1: two GPU dequant kernels for Q6_K (type 14) and IQ4_XS (type 23) to FP16/BF16. One logical group of
32 threads per 256-value block, each thread 8 values and one 16-byte store (per-group kernel: 32 two-byte stores).
Default off. From android-imdad caa9b00115, our commit 0ee5dd387.

Parts (src/kernels/cuda/dequant_bf16.cu): dequant_q6k_warp_kernel, dequant_iq4xs_warp_kernel, dq_fast(), a dispatch
block in launch() before the wide-kernel block (only sizeof(T)==2, ld%8==0, 16-byte aligned out), #include <cstring>.
One more line in src/core/conversation_disk_env.def (class Speed). No header or API change, no prefill code.
The same commit's PF_LEAN_ISSUE, PF_COPY2 (T-846: worse / no difference) and EXPERT_SLOTS_MAX are separate: leave out.

Reach (source search): dequant_bf16 / dequant_f16 / dequant_f16_ld -> launch(). Production caller is the Gemm class
(engine/src/prefill/gemm.cu), mainly Gemm::native from native_proj (prefill.cpp:3971), also :3094, :5041, :9244;
q36_engine.cu:2400 calls gemm.native too. The PF_PAD path (dequant_f16_ld, ld=K+64) is covered. Expert kernels
(iq_dequant_*, blob_dequant_f16, fused) do not use it. T-846: decode unchanged. On HIP the FP16 weight cache is compiled
out (it sits under #ifndef STRATA_USE_HIP), which fits dense dequant being a repeated prompt cost.
NOT verified: which dense tensors of our packs are Q6_K / IQ4_XS. Confirm before testing, or the A/B may be inert.

### Upstream overlap (compared: both dequant_bf16.cu versions)
- No DQ_FAST. STRATA_PF_DQ_FUSED is a SYCL-only, different thing.
- Upstream's file = merge base + dequant_q8_0_packed_kernel (Q8_0 only; no type overlap).
- dequant_wide_kernel (STRATA_DEQUANT_WIDE; types 12, 13, 14, 23; one thread per 8 values) already existed in the base.
  Default on only for compute capability 6.1, 8.6, 8.0, so off on gfx11 by the code's test. This is the nearest
  overlap. T-528 lists it as 8-14% slower (mixed fork hardware, no archive), not measured by us on this card as far
  as I found. A free extra arm.
- DEQUANT_SIDE and upstream's gemm side-dequant change which stream runs dequant, not the kernel.

### Port: files
1. engine/src/kernels/cuda/dequant_bf16.cu: insert the kernels after dequant_wide_on() (~line 308) and the dispatch
   before `if (wide_type(type) && ...` (~line 426, after the new Q8 packed block); add <cstring>. h2f, put, H16,
   kv_iq4nl exist. Add a one-time stderr line when the path first runs (new; ours has none).
2. engine/include/strata/kernels/dequant_bf16.hpp + same .cu: add dequant_set_fast(int), like dequant_set_wide (new).
3. engine/src/kernels/dequant_wide_parity.cpp (or a new dequant_fast_parity.cpp) + engine/cmake/strata_gpu_engine.cmake.
4. terminal/data/settings-register.json via tools/settings_register.py; set a status for the new name
   (its header says the test refuses an empty one). docs/SETTINGS.md with --docs.
5. No conversation_disk_env.def found in v0.2.23. If exactness fails, check how upstream keys saved conversations.
SYCL/Metal copies: not needed. The .cu is shared with CUDA, so a CUDA build gets the switch too.
Dependencies: none on other pancake engine changes. The test harness (tools/pancake/abtest.py, quality_gate.py, specs)
is not in upstream (no such file names in the tree) and must come with the harness port.
Effort: S for the kernel (about 90 lines); S for parity and registration. Total S.

### Exact or lossy
Exact by source (compared with upstream group32 for types 14 and 23): same bytes, scale index, operand order, put()
conversion and output positions. No wave intrinsics, so wave size does not affect correctness.
NOT proven on a GPU: I found no parity test of it. Existing dequant_wide_parity toggles only the wide switch and is
registered under if(STRATA_ENABLE_CUDA) only, in both trees. With STRATA_DQ_FAST=1 in the environment, its reference
for 14/23 FP16/BF16 would ALSO take DQ_FAST (checked first): a vacuous pass. Hence item 2.
T-606 / T-846 report DIFFERENT text (so specs mark it lossy). T-990 saw base-vs-base text differ, so that proves
neither way. T-607 (FP16 exact path, spec 84) reports identical text in all arms, including fp16-dq-fast.

### Evidence
- T-606 screen (spec 83): +10% long1k / +6% long3k against the same preset in other specs, n=1; order effect.
- T-607 (spec 84): fp16-dq-fast -24.3% long1k / +5.8% long3k vs fp16-ref, n=1.
- T-846 confirm (spec 103, n=6): long1k 891.5 vs 796.3 = +12.0% +-0.9; long3k 1401.1 vs 1302.6 = +7.6% +-0.5;
  short +0.2%, edit -1.6% (no difference).
- T-960 gate (spec 209, set-v2): event rule PASS (p 1.0); near-tie FAIL, top-1 98.363%, 154 differences, 145 near-ties.
  floor-unfused (T-960 calls it non-lossy) 98.417%, f16-1 98.353% failed the same way. Left to the owner.
All of this used the old tree. T-960 ran at 01a2dd3f7, whose preset has PF_F16=1. T-606/T-607 predate that adoption
(preset 2 = F16 off). T-846 ran after the adoption commit (d2cd64d57), but I did not check which preset the box had.
The cases are 1K/3K, where T-820 saw no PF_F16 effect at 3K. The gain does NOT carry over: v0.2.23's prompt path and F16 default differ. Re-measure.

### Isolated test (stop at the first failure)
0. Reach: on stock v0.2.23 list dense tensor types per pack (loader / GGUF listing). No 14 or 23: inert, drop.
1. HIP parity, no model. Reference: set_fast(0) + set_wide(0). Test: set_fast(1). Types 14, 23; FP16 and BF16; whole
   tensor, row0 > 0, ld = cols and cols+64, prompt shapes (N x K with K%256==0), sane blocks and random bytes
   (NaN/Inf scales), guard bytes around out; FP32 and misaligned ld unchanged. Require bitwise equality and the
   activation line. --bench: ms per call against per-group and wide. Any mismatch, or no kernel speed gain: drop.
   Extra: dequant_bf16_test SHARD... with the variable set and unset (hand-run, real shards; first 4 rows, BF16/FP32
   only, so it does not replace step 1).
2. A/B spec: copy of 103 with the base = the agreed v0.2.23 preset (settle PF_F16 first). Arms base, dq-fast
   (STRATA_DQ_FAST=1), optionally dq-wide (STRATA_DEQUANT_WIDE=1), same binary, variable unset in base.
   Cases long1k, long3k, short, edit, plus long32k. Screen, then --tier confirm --block 3 --warmup 1 --outlier robust
   --reclaim-max 3 --reps 5 or more, base-late drift check, pancake.service stopped, night run.
   Proposed bar (owner to confirm): keep on a gain >= 2% in long1k or long3k beyond the interval, no case <= -3%.
3. Gate: copy of spec 209; quality_gate.py ... --near-tie, set-v2, base scored twice. Require event PASS; read near-tie
   against a floor arm. Because step 1 should prove exactness, also compare forced-token logits with expert placement
   fixed (--no-gpu-experts, or a ported EXPERT_SLOTS_MAX test cap; upstream has no such name). With parity passing,
   a gate difference of base-vs-base size is noise.
Drop rule: parity mismatch, inert path, no confirmed gain, or gate event FAIL -> remove the kernels.

### Porting order
After the config pass (step 1 above), independent of items 1-5: reach check, kernel + parity, speed, gate.

Compared: upstream and our dequant_bf16.cu (dispatch, types 14/23), caller search, parity guard, ledger rows
T-528, T-606, T-607, T-846, T-960, specs 103/209. Not compared: Gemm paths for how often each shape dequants,
SYCL/Metal, dequant_bf16_test body beyond its header, the model packs.

