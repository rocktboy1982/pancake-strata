# Inventory B: GPU and CPU kernels, kept set only, port to upstream v0.2.23

Date 2026-11-27. Read-only, object-level git only. Repo `/home/dan/clone-of-d/src/Strata`.
Refs: ours `origin/port/rdna3-decode` (1b7b6b777), merge-base `146df3c46`, target `v0.2.23` (3cc9d598d),
earlier hand ports `origin/updated-strata` (v0.2.16, after `c0030eaf8`) and `origin/updated-strata-v0.2.17` (after `62d124e6e`, T-1007).
Scope: the owner's 2026-11-27 rule (`/home/dan/clone-of-d/src/port-v0223/owner-decisions.md`): only what we KEPT, plus the fixes
and plumbing that needs. I started from the switch list of `configs/pancake/flashnext-iq2_xs-fast-hip.json` (port),
`configs/pancake/flashnext-iq2_xs-updated-hip.json` (port and updated-strata; updated-strata 36c907c6e removed `--adapt-every`,
`--lookup-max-t`, `STRATA_PIN_BY_NEED`, T-1020), specs 220 / 222, the Q2_0 `*-adopted.json` presets, the ADOPTED / KEEP rows of
`TEST_LEDGER.md`, MOD_PLAN.md section 3, and the owner's DQ_FAST order. Then I traced each one to `src/kernels`, `include/strata/kernels`
and `include/strata/hip_compat`.

"compared" = I read our code and the v0.2.23 code. Upstream paths are under `engine/` in v0.2.23.

## 0. Headline

1. About 95% of the 254-file / 35k-line kernel diff is opt-in work that was dropped, closed, left inconclusive or never tested.
   It is out of scope (exclude list, section 6).
2. The kept kernel set is small and has already been isolated twice: in `origin/updated-strata` (7 kernel commits:
   413205345, 75ff09713, 25428a7f2, acea89dc9, ba0b522c3, 6d502569e, dddda761b) and in `origin/updated-strata-v0.2.17`
   (2cdc0f018, ed5129de2, 301b49fe3, b286e49b6, 7da571955, 07220776c; FUSE_PHASES left out because of upstream STRATA_POOL_DEP).
   Use the v0.2.17 branch as the template. v0.2.17 to v0.2.23 did not change `native_bf16.cu`, `native_router.cu`, `native_moe.cu`,
   their headers, `sampler.cu`, `elementwise.cu`, `route_prior.cu` or `hip_compat/intrinsics.hpp`, so those hunks cherry-pick cleanly.
3. Upstream v0.2.19 (d31256b79, Niko1221, "ported from MIT Strata-rdna3") now ships its own `rdna_gr.cu` and `rdna_mmvq.cu`.
   They come from the same origin as ours, and the A8 / inject / fused path is the same code line for line. On a discrete gfx1100
   they are ON BY DEFAULT through `gfx11_extra.hpp` (`STRATA_HIP_FAST_DEC=1`), together with HC_Q8 (`native_dense.cpp hc_q8_env`).
   So our GR family and our RDNA_Q6K become preset mappings with no code to port. The preset's `STRATA_HC_Q8=0` would turn off
   upstream's equivalent of our GR_RDNA_Q8 / A8.
4. Caveat for every lossy item below: T-1032 (2026-11-27) REJECTs the whole `updated`, `updated-exact` and `updated-turbo` arms
   against stock v0.2.16. The cause is not attributed. Nothing in this set is quality-verified as a bundle.

## 1. Kept kernel families (port order follows the waves in section 4)

| # | family / switch(es) | evidence (kept because) | our files (port) | v0.2.23 path | verdict | exactness | effort | deps | compared |
|---|---|---|---|---|---|---|---|---|---|
| K1 | **DQ_FAST** `STRATA_DQ_FAST` (Q6_K / IQ4_XS to FP16/BF16, one warp per 256-value block, 16-byte stores) | owner decision 2 (port, test FIRST, drop if not OK); T-846 confirm prompt +12.0% long1k, +7.6% long3k, decode flat; T-960 event gate PASS, near-tie FAIL like the exact arms | `src/kernels/cuda/dequant_bf16.cu` (+90, commit 0ee5dd387; the PF_LEAN/COPY2 parts of that commit are NOT kept) | `engine/src/kernels/cuda/dequant_bf16.cu`: no equivalent (its `STRATA_DEQUANT_WIDE` is default-on only on sm_61/80/86; a new Q8_0-packed dequant does not cover 14/23) | PORT | claimed bitwise vs group32 (same expression, same order); no parity test exists on our side | S | none; add a DQ_FAST case to upstream `engine/src/kernels/dequant_wide_parity.cpp` | yes |
| K2 | **Bug fixes** in upstream kernels: sampler greedy rule (NaN / tiny temperature, `kSamplerMinTemperature` 1e-4, all four sites) | T-573 ADOPTED; also ported to updated-strata-rdna3 | `src/kernels/cuda/sampler.cu`, `include/strata/kernels/sampler.hpp`, `src/kernels/sampler_parity.cpp` fixture 1b (commit 5735ae7ac) | same files, still `temperature <= 0.0f` at lines 869/965/1273/1376 | PORT | correctness fix | S | none | yes |
| K3 | gdn_gate_kernel covers every token (was the first token only) | T-576 ADOPTED (latent) | `src/kernels/cuda/elementwise.cu` (+ elementwise_parity 3-token check), commit bcfe5ba08 | unchanged, still `if (i >= h_v)` | PORT | correctness fix | S | none | yes |
| K4 | iq_embed_rows grid.y overflow (n_tok > 65535) | default-on fix (LEADS A3), commit 775ab26f4 | `src/kernels/cuda/iq_kernels.cu` (embed launch only) | `iq_kernels.cu` line ~5728, still one launch | PORT | correctness fix | S | none | yes |
| K5 | bounded KV-stream miss list (kllmagn e3056ec81b); the daily preset streams KV (`--kv-resident 32768`, 131072 context) | default-on fork fix, commit cfcde96a3 (credited in README section 9) | `src/kernels/cuda/kv_stream.cu` (2 hunks) | `kv_stream.cu` line 110 still `miss_block[atomicAdd(...)] = b` (file +104 upstream: re-anchor) | PORT-WITH-REWORK (context) | correctness fix | S | none | yes |
| K6 | route_prior NaN / -inf guard (upstream PR #5655) + route_prior_k OOB write | fork fix cfcde96a3 + 8ccc60726; used by the Q2_0 `turbo-hip-adopted` preset (ROUTE_PRIOR=0.5) only | `src/kernels/cuda/route_prior.cu`, `src/kernels/route_prior_test.cpp` | `route_prior.cu`: upstream added only `be < 512`, with no NaN ranking and no equal-weight fallback | PORT (low priority) | correctness fix | S | none | yes |
| K7 | **BF16 router GEMV exact 7- and 8-column instances** | T-557 ADOPTED (code default, bitwise, micro-bench -59/-61%, no engine A/B) | `src/kernels/cuda/native_bf16.cu` (commit 9a4cd7568; drop its `take_pub(N, x)` argument, which belongs to a dropped opt-in) | `native_bf16.cu` unchanged since v0.2.17 ("7 and 8 rows stay with the default case") | PORT | bitwise | S | same file as K8: one owner | yes |
| K8 | **COMBINE_CPU** (fused CPU-row combine + shared gate; the aux row in the router GEMV launch) | T-009 ADOPTED, MOD_PLAN section 3, preset | `native_bf16.cu` (aux multi kernel), `native_moe.cu` (`combine_cpu_k10_vec4`, `native_moe_combine_multi_cpu`), `include/strata/kernels/native_moe.hpp`; template = v0.2.17 commit 7da571955 | no equivalent. Upstream has `copy_rows_from_mapped_after` (wait + row copy folded; hit-add and combine stay separate kernels) | PORT (clean cherry-pick of the kernel hunks) | bitwise vs copy + hit_add + combine (by construction) | S | core hook in `verify.cpp` (inventory owner of core); on gfx11 upstream's default `STRATA_MMVF_ROWS=1` makes our `!rows` aux branch inert (harmless) | yes (kernels); core path read by grep only |
| K9 | **WAIT_FUSE** (plan wait + copy in one launch with a per-wave system acquire; the CPU-share wait inside the K8 combine) | T-009, T-077 (off arm closed), preset | `src/kernels/cuda/verify_kernels.cu` (`wait_flag_copy_i32`), `include/strata/kernels/verify_kernels.hpp`; the flag part sits in the `native_moe.cu` K8 kernel; template v0.2.17 07220776c | `wait_copy_i32_from_mapped` exists but has no per-wave `__threadfence_system()`; `verify_kernels.cu` +266 upstream | PORT-WITH-REWORK (re-anchor; add upstream's Windows WDDM 1.2 s spin cap so Windows HIP matches `wait_flag_ge_kernel`) | exact (sync only) | S | K8; core hook | yes |
| K10 | **ROUTE_PUBLISH** (router top-10 + `doorbell_publish_res` in one launch) | T-009 ADOPTED, preset; T-317: must stay OFF under deferral (core rule d5b58f669) | `native_router.cu` (`route_row`, `route_publish_res`, `native_router_top10_publish_res`), `native_router.hpp`; template v0.2.17 b286e49b6 | no fused kernel upstream (only `route_topk` + `elementwise.cu doorbell_publish_res`) | PORT (clean) | identical output (T-009 21.60 -> 21.51 ms/window) | S | core hook + its deferral guard | yes |
| K11 | **RDNA_MMVQ_WAVE=3** (wave32, one wave per row that emulates the four-warp sums in registers; small_mmvq gfx1100 shape screen) | T-009, T-072 (mode 1 dropped, 3 kept), preset | `native_mmvq.cu` HIP `#elif` block + small_mmvq screen (v0.2.17 301b49fe3). DROP the `native_mmvq()` switch hook for types 12/13/14/23: upstream calls `rdna_*` inside each format function | v0.2.23 wave kernel is gfx906 (wave64) only; `native_mmvq.cu` +334 upstream | PORT-WITH-REWORK: check the call order against new gfx11 defaults `STRATA_Q8_PACKED`, `Q6_PACKED`, `SMALL_UNR=3`, `rdna_q80_wmma_mmvq` | claimed bitwise vs the generic CUDA layout; not re-verified against v0.2.23's new gfx11 default layouts | S-M | none in kernels | yes |
| K12 | **gfx11 DPP xor shuffles** (`__shfl_xor` through DPP row_xmask / permlanex16; `STRATA_NO_DPP_SHFL` compiles it out) | default-on part of the Strata-rdna3 kernel bundle, T-009 (commit 89da64b93). NOT in updated-strata, so the measured +38% arm (T-1030) ran without it | `include/strata/hip_compat/intrinsics.hpp` | `engine/include/strata/hip_compat/intrinsics.hpp` line 121 plain `__shfl_xor`; no equivalent | PORT (clean) + A/B (it touches every gfx11 kernel that shuffles) | claimed bitwise (same butterfly partner) | S | none | yes |
| K13 | **RDNA_Q6K** (multi-column Q4_K/Q5_K/Q6_K/IQ4_XS decode GEMV) | T-009, T-078/079, T-081 + D6/T-699 (9..16 columns code default), T-1011 KEEP (+9/+22/+25/+14%) | `src/kernels/cuda/rdna_mmvq.cu`, `rdna_stub.cpp`, `native_mmvq.hpp` decls | `engine/src/kernels/cuda/rdna_mmvq.cu`: same kernels (rdna_q6k_kernel / rdna_kq_kernel arithmetic identical at 1..8 columns), plus IQ3_S, a dual-matrix `*2` launch, Unsloth dp4a, and a Q8_0 int8-WMMA verify GEMM at 8..16 columns (on with RDNA_Q6K unless `STRATA_RDNA_Q80_WMMA=0`); 9..16 columns run as two launches (8 + rest), ours as one; non-HIP stubs inside the .cu | UPSTREAM-HAS-EQUIVALENT (superset). Our single-launch 9..16 instances: do not port unless an A/B shows value (windows above 8 rows are now rare: `--lookup-max-t 12` left the default, T-1020) | reordered sums vs native (column-count invariant); upstream Q80 WMMA = other rounding (lossy-class until a parity run) | none (preset) | keep `STRATA_RDNA_Q6K=1` or rely on `HIP_FAST_DEC`; A/B `STRATA_RDNA_Q80_WMMA=0` | yes |
| K14 | **GR family**: `GR_RDNA`, `GR_RDNA_Q8` (lossy), `GR_RDNA_A8` (lossy), `GR_INJ_UP`, `GR_FUSED` | T-009, T-378; T-1011 KEEP A8; T-1027 GR_RDNA INCONCLUSIVE; MOD_PLAN section 3 lossy list (Q8, A8); T-1029 G2 lists INJ_UP / FUSED with the lossy group | `rdna_gr.cu`, `fused_gr.cu` hook, `fused_gr.hpp` (`r8_down/up`, decls), core `native_dense.cpp` hc_r8 + `prefill.cpp` hc_bf16_view (other owners) | `engine/src/kernels/cuda/rdna_gr.cu` + `fused_gr.cu` line 4295 hook: down / down_a8 / up / fused, with q8_1 QFUSE tail; int8 weights come from upstream HC_Q8 (`s_down/s_up`, fp32 scale per 32, GGUF Q8_0 or quantized at load, BF16 copies replaced by scratches like ours). Default on for discrete gfx11 (HIP_FAST_DEC + HC_Q8). Fused launch only with `GR_FUSED=1`, CU-safe grid plan, capture-safe init (#6730 fix d6e238978) | UPSTREAM-HAS-EQUIVALENT for the preset combination (Q8+A8+INJ_UP+FUSED = upstream HC_Q8 + GR_RDNA + GR_FUSED). Not upstream: our non-A8 Q8 kernel and the non-INJ_UP variant (neither is in a preset). Do NOT port the r8 copies (they would need a re-audit of every w_down/w_up reader in a `fused_gr.cu` that grew by 1717 lines, the T-602 class of bug) | A8 path: same code; weight scale fp16 (ours) vs fp32-from-Q8_0 (upstream): bitwise equality not proven; lossy vs BF16 | none (preset) | preset: `GR_RDNA=1`, `GR_FUSED=1`, remove `HC_Q8=0` (or set 1), drop `GR_RDNA_Q8/_A8/GR_INJ_UP`; T-012 ("upstream HC_Q8 on HIP" dropped) measured the generic read, not this pairing | yes |
| K15 | **POOL_FUSE_PHASES** (CPU pool gate/up + down in one phase, mode 7) | T-224 ADOPTED (preset) | `src/kernels/cpu/pool.cpp`, `include/strata/kernels/cpu/pool.hpp` (updated-strata dddda761b) | `engine/src/kernels/cpu/pool.cpp`: `STRATA_POOL_DEP` (DepExpert, mode 7, ON by default, bit-exact), but skipped for native Q2_0 kernels (`!q2_native_kernels(...)`) | UPSTREAM-HAS-EQUIVALENT for IQ2_XS (drop the key, as T-1007 did). Q2_0 presets lose it (gap, opt-in file only) | bit-exact both | none | Q2_0 gap: PORT-WITH-REWORK only if the Q2_0 presets stay | yes |
| K16 | Parity tests for K11 / K13 / K14 on upstream's API | plumbing (T-1007 never ran them on HIP) | `src/kernels/rdna_mmvq_parity.cpp`, `rdna_gr_parity.cpp` | upstream has no rdna parity test | PORT-WITH-REWORK: re-target `rdna_kq_mmvq` / `rdna_q6k_mmvq` (1..16 columns vs native, per column) and HC_Q8 `s_down` (drop the r8 variants) | test | S | sole owner of `engine/cmake/strata_gpu_engine.cmake` | yes |
| K17 | CUDA-only head kernels: `head_fmt.cu`, `q5k_head.cu`, `head_proxy.cuh` + headers | T-546 / T-547 ADOPTED (RTX 3060). Built only in CUDA builds (`STRATA_HIP_HEAD_FMT` OFF): inert on the 7900 XT | `src/kernels/cuda/head_fmt.cu`, `q5k_head.cu`, `head_proxy.cuh`, `include/strata/kernels/head_fmt.hpp`, `q5k_head.hpp`; hooks in core `verify.cpp`, `mtp.cpp` | none upstream (grep) | PORT, optional CUDA wave | GEMV bitwise; 2-bit draft pick exact on peaked heads only (drafter side) | M | core hooks, CMake CUDA block | absence only, by grep |

Core-side items the kernels need, owned elsewhere: the `verify.cpp` hooks for K8-K10 (from v0.2.17 7da571955 / 07220776c / b286e49b6),
ECAP (`STRATA_VERIFY_ECAP=0` + `_MIN_ROWS=9`, lossy, `include/strata/core/verify_ecap.hpp`, v0.2.17 4e28deea6). Check whether ECAP
can still act: its 9-row gate opens only in windows of 9+ rows, and T-1020 took `--lookup-max-t 12` out of the default.

## 2. Upstream 0.2.19 / 0.2.20 RDNA3 kernels: where they overlap, replace or conflict

- **d31256b79 (v0.2.19) rdna_gr + rdna_mmvq**: these REPLACE K13 and K14 (section 1). Upstream fixes it carries that ours lacks:
  #6730 / #6760 (barrier allocated outside capture; ours allocated at load, so it was not affected); 0435d6950 header order.
  Overlap with K11: the upstream format functions call `rdna_kq_mmvq` before `STRATA_WAVE_MMVQ`. Our wave kernel then serves
  only the shapes and types rdna does not take, the same order as on our branch.
- **7c3f971e1 (v0.2.19) "IQ2_XS single-launch bitwise-exact LDS decode, em0=8"**: this is `native_gu_fused_kernel<17>`
  (`DotG<17>` with the 512-entry iq2xs grid in LDS; gate/up + SwiGLU + q8_1 in one launch) for GPU-resident expert groups.
  `gfx1151_exp8()` now also says yes on discrete RDNA3: their figure is RX 7900 XT IQ2_XS +2.6% decode, 128/128 identical.
  Off switches: `STRATA_GFX11_EXP8=0` / `STRATA_GFX11_DEFAULTS=0`. It does not touch any kernel we keep. It OVERLAPS the
  preset key `STRATA_EXPDEC=1` (upstream code, also an upstream gfx11 default). `fused_gu` (em0 == 8) is checked before
  `expdec_gu`, so EXPDEC now serves only the strided verify-window calls (em0 forced 0). It is the same idea as our
  `STRATA_EXPDEC_SWIGLU` (T-018 / T-042 OPEN-NO-DECISION, not kept). Action: A/B `STRATA_GFX11_EXP8=0` vs default (night).
- **Wave32 WMMA prefill**: bbb22af24 `native_h11p_kernel` (128-token FP16 WMMA pair), 7c3f971e1 NVFP4 WMMA prefill,
  5ea521afe Unsloth WMMA / DP4A + `wmma_gemm.cu`. All of it is in `engine/src/prefill`, inventory D's area, and no kept
  kernel of ours conflicts with it. KEY CONFLICT for the preset: in v0.2.23 `STRATA_PF_F16=2` means "F16 kernels + h11p" and is
  the discrete gfx11 default, while our preset's `PF_F16=1` (D5 / T-820, adopted when 2 meant "off") would skip h11p.
  Retest; do not carry `=1` blindly.
- **gfx11_extra.hpp defaults (v0.2.19+)** also turn on keys that we closed as no-difference on our tree: `ATTN_LANECELL` (T-901),
  `GDN_SPLIT` (T-845). They are upstream's defaults: leave them, but they change the base under every A/B.

## 3. Preset consequences (for the config owner; no kernel code)

Keep: `RDNA_MMVQ_WAVE=3`, `COMBINE_CPU`, `WAIT_FUSE`, `ROUTE_PUBLISH`, `GR_RDNA=1`, `GR_FUSED=1`, `RDNA_Q6K=1`, `EXPDEC_DOWN`.
Drop or change: `HC_Q8=0` (it blocks upstream's int8 GR read: unset it or set 1, lossy), `GR_RDNA_Q8`, `GR_RDNA_A8`, `GR_INJ_UP`
(no reader in v0.2.23), `POOL_FUSE_PHASES` (use `POOL_DEP`, default on). Add `DQ_FAST=1` only after its gate (owner decision 2).
Retest `PF_F16`, `EXPDEC` vs mode 8, and `RDNA_Q80_WMMA`.

## 4. Porting waves (file ownership does not overlap inside a wave)

**Wave 1 (parallel, kernels only; every new path default off, no caller needed):**
- W1-a fixes + DQ_FAST (DQ_FAST is the owner's "test FIRST" item): `engine/src/kernels/cuda/dequant_bf16.cu`, `sampler.cu`,
  `include/strata/kernels/sampler.hpp`, `elementwise.cu`, `kv_stream.cu`, `route_prior.cu`, `iq_kernels.cu` (embed hunk only)
  and their existing tests (`dequant_wide_parity.cpp`, `sampler_parity.cpp`, `elementwise_parity.cpp`, `kv_stream_parity.cpp`,
  `route_prior_parity.cu`). Effort S (about 1 day).
- W1-b decode fusions: `native_bf16.cu` (K7 + K8 aux), `native_moe.cu` + `native_moe.hpp`, `native_router.cu` + `native_router.hpp`,
  `verify_kernels.cu` + `verify_kernels.hpp`. Cherry-pick the kernel hunks of v0.2.17 7da571955, b286e49b6, 07220776c. Effort S.
- W1-c gfx11 GEMV: `native_mmvq.cu` (K11), `include/strata/hip_compat/intrinsics.hpp` (K12). Effort S-M.
- Done in parallel by the core owner (outside this inventory): the `verify.cpp` hooks for W1-b (+ ECAP) and the deferral guard for ROUTE_PUBLISH.

**Wave 2 (after wave 1):**
- W2-a tests + build: `engine/cmake/strata_gpu_engine.cmake` (sole owner), `rdna_mmvq_parity.cpp`, `rdna_gr_parity.cpp` (K16),
  ctest registration of the wave-1 tests. Effort S.
- W2-b presets (config owner): section 3 edits.
- W2-c optional CUDA wave: K17 (CMake CUDA block + `head_fmt.cu`, `q5k_head.cu`, `head_proxy.cuh`, headers; the core hooks go
  to the core owner). Effort M.

**Wave 3 (box, night queue; owner rule: benchmarks only at night):** DQ_FAST gate first (>= +3% on its case, no case < -3%,
quality_gate PASS vs plain v0.2.23); then A/B pairs on v0.2.23: K12 DPP (build with and without `STRATA_NO_DPP_SHFL`), K11 WAVE=3
on/off, HC_Q8 1 vs 0 under GR_RDNA (K14 mapping), `RDNA_Q80_WMMA=0` vs default, `GFX11_EXP8=0` vs default, `PF_F16=1` vs 2.

## 5. Already hand-ported (for reuse, not redo)

- `origin/updated-strata` (v0.2.16): K8, K9, K10, K11, K13 (as 4..16 columns), K14 (full, with r8), K15; ECAP; no K1-K7, K12, K16
  (parity files were ported there), K17.
- `origin/updated-strata-v0.2.17` (T-1007): the same minus K15. Offline syntax checks only (ROCm 6.2 device-only on rdna_gr / rdna_mmvq /
  fused_gr / native_*; nvcc sm_75 for four files). It was never built, linked or run on HIP.
- `origin/updated-strata-rdna3`: K2 and K3 were ported there too (MOD_PLAN "RDNA3 selective port"); K7 was explicitly not ported
  (micro-bench only).

## 6. Excluded (opt-in, dropped, closed, inconclusive or never tested; one line)

BFLA, XATTN, RKV, TEAL/LQER/DOWN_T (ffn_sparse), ATTN_WMMA (qsa_decode_attn_wmma), QSA_WAVE32, ATTN_VWIN/QMAJOR/LANECELL_W12/MERGE_BOUND/PRE75_NC,
QSA_PAGE_SEL/PARTIAL_TOPK/SPLIT_GRID, SELECT_SPLIT2, TOPK_REGKEYS/SCAN, HIP_WMMA_Q4, PA_RPF/TRIM/SCHED_FENCE, ATTN_LAZY_RESCALE,
LDS_ONLY_BARRIER, RDNA matrix-core WMMA_* and KQ_MAXCOLS/KQ_ALL knobs, GR_RDNA_RW/ONLY/UPPRE/INJ_CHECK, GR_FUSE, GRUP_WIDE/PF,
HC_PERSIST_Q8, MMVQ_IL_PLAIN/ILP_ROWS/R/SET/WAVE_ROWS, SLOTS_WARP, MMVF_ROWS1/AUX, ROUTER_FUSE, ROUTE_FAST, EXPDEC_V2/NT/SWIGLU,
EXP9_*, IQ_SIGN_FAST, IQ_LUT_DUP, HIP_GLOBAL_WEIGHTS, DOWN_SWIGLU, FUSE_SWIGLU_DOWN, FUSE_PLAN/COMBINE/SHGATE/QGEMV, WAIT_COPY256,
WAIT_COMBINE, WAIT_FUSE_ROWS, COMBINE_POLL1, CPU_PRESUM/PRESUM_VRAM, FETCH_BLOCKS, GDN_SPLIT/NORM128/COMMIT_SPLIT/SPECLA, MTP_SELECT_WIDE,
MULTI_BLOCK_ARGMAX, SAMPLER_X8, SCAN_UNROLL, NORM_ROPE, ROWS_LOADS_FIRST, HEAD_WIDE/ROUTE_PLAN/HEAD_SAMPLE, HEAD_SHORTLIST(_GATHER),
HEAD_ARGMAX_FUSED, ROUTE_PRIOR_DELTA/ERANK/RANGE/DEPTH, OEA, DEVICE_ACCEPT, DRAFT/SPEC_ENTROPY, DISCO_ENTROPY, MTP_IN_VERIFY,
subfit_*, persist_dev, int4_* (rotated INT4), kv_ring_model, KV_PF_RESIDENT, CPU: Q2_FAST/LEGACY/PREFETCH, POOL_MICRO_*, IQ2S_PAIR,
ROWS_ACC2, CPU_IQ_OWN1, CPU_R4, (Q36_)SWIGLU_SKIM, POOL_DAG/DEFER_ACTQ/GUIDED/LAZY_PARK/MWAITX/PREREAD/ROW_SPLIT/TAIL4/TOUCH_NEXT,
CPU_POOL_COST, CPU_ACT_SPARSE(_UNION), ACT_DUMP_*, SLICE_MISS; `PleTable::gather_sliced` (no engine caller); the bench tools
(claude_bench, claude_cpubench, expdec_bench changes); the reverted megakernel prototype. Strata-poly kernels
(`include/strata/poly/kernels.hpp`, T-541/T-542) belong to inventory E (the poly engine is absent upstream).
