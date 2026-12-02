# Fragment I: llama.cpp MMQ kernels for STRATA_PF_SWIGLU_Q8 and STRATA_MMQ_LINEAR

Branch `dev-port-i` off `origin/dev`. Owner order: "bring the llama kernels from the latest llama in order to unblock, leave out if not important".
Decision: LEFT OUT. No code, no import, no clone of llama.cpp master. Both switches stay BLOCKED (fragments c, f2a).

## Evidence

1. v0.2.23 does not use MMQ on gfx1100 (or anywhere). Commit 3e26b4e15 (v0.2.16, 2026-11-16, "own-stack step 10") removed the MMQ build path on purpose:
   128 files, 107 insertions, 34,510 deletions: options STRATA_MMQ / STRATA_PREFILL_MMQ / STRATA_MMQ_TAB / STRATA_MMQ_TQ_OVERLAY / STRATA_MMQ_KQUANTS,
   moe_mmq.cu, moe_mmq_tab.*, libstrata_kq, nine MMQ tests, third_party/strata-ggml ggml-cuda (62 files). Its message: "No release build compiled MMQ any
   more (x86 since 0.2.14, the DGX Spark since f-spark-nommq)". Every CUDA and HIP build now takes strata_cuda_pf_own / strata_hip_pf_own (Strata's own
   prompt kernels: fused experts, moe_helpers.cu, the FP16 path), with engine/src/prefill/mmq_absent.cpp answering the MMQ half of moe_mmq.hpp.
   HIP gate in that commit: gfx1200/1201 build with and without -DSTRATA_PREFILL_MMQ=ON -DSTRATA_MMQ=OFF gave byte-identical binaries ("the flag compiled nothing").
   engine/CMakeLists.txt line 106: "MMQ comparison builds come from the v0.2.15 tag." Upstream deliberately dropped it ("the engine build does not
   fetch or use llama.cpp", 4b647b0bf); the CMake STRATA_GGML_DIR / pinned-llama fetch is gone with it.
2. Ledger shows no MMQ gain on gfx1100 for the two switches or for the neighbours:
   - T-630 (spec 97, 2026-11-16, screen, n=1 rep 0): MMQ_LINEAR long1k 353 vs base 624 prompt tok/s (-43%), long3k 982 vs 1110 (-12%), short decode 86.8 vs 112.6;
     the run ABORTED at arm 4 (PF_COMBINE_WRITE HTTP 503) before swiglu-q8 ran. So: MMQ_LINEAR one rep, negative signal, no verdict; PF_SWIGLU_Q8 never measured.
   - T-609 (spec 80): llama.cpp #31751 RDNA3 MMQ J=32 rolled loop: +0.9 / +0.2 / -0.7 / -4.3 %: DROP.
   - T-571: llama.cpp 0fb8f1577 few-row MMQ: cannot build for gfx1100 (NVIDIA int8 MMA + cp.async): DROPPED.
   - The positive "MMQ" rows on gfx1100 (STRATA_DENSE_MMQ, T-615 +7.2%, T-906 +5.7%) are Strata's own dense q36 path in gemm.cu, not llama's MoE MMQ product, and still exist in v0.2.23.
3. Cost of importing: the llama MMQ is mmq.cuh + mmq-config-*/load-tiles/vec-dot headers + 24 template-instance .cu files + mmid.cu + mmq.cu, built through ggml's
   host glue (ggml_cuda_host.cu, the libstrata_mmq target, moe_mmq.cu 34k-line family removed above). moe_mmq.cu itself no longer exists on dev, so the two old
   hunks (1259de198, 824abfd30) have nothing to apply to: the whole moe_mmq.cu, its tab, its tests and the strata_mmq CMake macros would have to be restored
   first. That is reversing step 10 for two switches with no measured gain. Licence (MIT, ggml-org/llama.cpp) is not the blocker; size, a re-vendored llama fork and
   maintenance against upstream are.
4. Note: engine/third_party/strata-llama/ggml/src/ggml-cuda/{mmq.cu,mmq.cuh,mmid.cu,mmq-config-*,template-instances/mmq-instance-*} are still in the tree
   (pinned older llama.cpp copy, kept for the vision oracles, not built into the engine). So "the latest llama" is not even needed to start; if the owner
   later reverses the decision, the first step is restoring moe_mmq.cu and the macros from tag v0.2.15 against that vendored copy, then re-applying the two commits.

## Items

| item | commit | status | stage |
|---|---|---|---|
| STRATA_PF_SWIGLU_Q8, STRATA_PREFILL_SWIGLU_QUANT | 1259de198 | LEFT OUT (BLOCKED: needs mmq::swiglu_quant in moe_mmq.cu, removed in 0.2.16; never measured, T-630) | s_untested_i_swiglu_q8 (only after a Strata-own fused swiglu+q8_1 prompt kernel exists; see f2a) |
| STRATA_MMQ_LINEAR | 824abfd30 | LEFT OUT (BLOCKED: no strata_mmq library; T-630 rep 0 n=1 was -43% / -12% prompt, no verdict) | s_untested_i_mmq_linear (only if the owner reverses own-stack step 10) |
