# Inventory E: src/poly, src/qwen35, src/platform, other folders, build system

Repo `/home/dan/clone-of-d/src/Strata`. Diff `146df3c46..origin/port/rdna3-decode` (1b7b6b777) against `v0.2.23` (4560d0379).
Read-only, object-level git; nothing built or run. Local `port/rdna3-decode` differs from origin; origin was used.

Scope (owner): only KEPT changes for Qwen3.8-Flash-Next IQ2_XS: daily preset (`configs/pancake/flashnext-iq2_xs-fast-hip.json`,
the one `pancake.service` -> `run-pancake.sh iq2_xs fast` selects), `...-updated-hip.json`, specs 220/222, or KEEP/ADD/ADOPTED
and not reverted, plus bug fixes and build plumbing they need.

"Compared" = both sides read for the point stated. "Not compared" = our side only, or path/blob/grep check only.

## 1. Result

Only a small part of this area is kept: the DPP shuffle header hunk, the PSI memory guard, one O_DIRECT fallback fix,
and CMake registrations that follow other areas' verdicts. `src/poly` and `src/qwen35`: EXCLUDE.

| Item | Verdict | Effort |
|---|---|---|
| `src/poly`, `include/strata/poly` and their CMake section | EXCLUDE | 0 |
| `src/qwen35` | EXCLUDE | 0 |
| DPP xor shuffles, `include/strata/hip_compat/intrinsics.hpp` | PORT | S |
| PSI memory guard (`mem_pressure.{hpp,cpp}` + test) | PORT (flag for owner) | S here; call sites belong to core/program |
| O_DIRECT refusal fallback (`direct_io.hpp`, `direct_file.cpp`) | PORT-WITH-REWORK | S |
| `platform_memory_test` skip 77 | UPSTREAM-HAS-IT | 0 |
| CMake for kept features of other areas | PORT-WITH-REWORK, conditional | S-M |

## 2. src/poly: what it is, and why it is excluded

- It is the `strata-poly` engine, a second standalone executable (GLM glm5-next, Qwen3.5/3.6, Gemma4, DeepSeek V4), copied
  from FastStrata df91582 (parent PolyStrata) in 53d9b0925, then 5 more commits (1c182934a, c42029206, ca873dd47 F17,
  958ffa89d, a9213c63d).
- Upstream v0.2.23: no `strata-poly` / `strata::poly` / `FastStrata` match outside `engine/third_party`, and no poly source path.
  Not vendored elsewhere. Upstream's `engine/src/qwen35` (strata-q36) and `core/conversation_*` are different code
  (checked by path and grep; contents not compared).
- Not used by our model: all Flash-Next configs run `build-hip/strata` or `build-cuda/strata`. `strata-poly` appears only in
  the Qwen3.6 / 3.8-35B configs and is CUDA-only (`run-pancake.sh:47`). No file outside `src/poly` includes a poly header
  (include grep); the `strata` target links no poly source.
- Poly rows marked ADOPTED (T-541 GDN columns, T-542 tiled GEMM; `stage_ahead` 1024 -> 128, T-850 / T-900) apply to that
  engine only, so they are outside the scope. T-786 / T-787: poly flag and kernel arms gave no gain.
- Goes with it: `hip_compat/cuda.h` (new), `cublasGetStream`, `CUBLAS_GEMM_DEFAULT_TENSOR_OP`, `cudaMemcpy2D` (also used by
  dsv41 and `gdn_harness.cu`), `cudaGraphInstantiateWithFlags` (upstream has a `cudaGraphInstantiate` overload wrapper),
  gguf type I32 (26).
- For the kernels owner: `native_mmvq_slots`, `native_mmvq_list`, `iq_mmvq_slots` (added by the poly port in shared kernel
  files) have no caller in `src`/`include`/`tests` outside their own definitions and `src/poly`.
- If poly is ever wanted again, keep it on the old branch; it needs those shared additions and llama.cpp ggml-cuda MMQ,
  which upstream no longer builds.

## 3. src/qwen35: EXCLUDE

- `q36_engine.cu` (+725), `q36_kernels.cuh`, `q36_prompt_swaps{.hpp,_test.cpp}`: Qwen3.6 only (STRATA_Q36_*, BFLA, XATTN,
  F11 window attention, FA / GQA / grouped attention, all opt-in). No `STRATA_Q36` / `BFLA` / `XATTN` key in
  fast-hip, updated-hip, spec 220 or 222.
- daefd63a4 (MMQ row-id table margin) is a q36 bug fix; not our model. Upstream has its own `mmq_ids_margin` work
  (not compared).
- Upstream links `strata_qwen35` into `strata` (`engine/cmake/strata_gpu_engine.cmake:571-582`). Take upstream's files
  unchanged (+1715 lines in q36_engine.cu since the base). Any ported kernel/prefill API change must keep them compiling.

## 4. Platform, hip_compat, artifact, other

| Feature | Files | Upstream | Verdict and evidence | Compared |
|---|---|---|---|---|
| DPP / permlanex16 form of `__shfl_xor_sync` on gfx11 (compile-time default; `STRATA_NO_DPP_SHFL` removes it) plus `hip_fp16.h` include | `hip_compat/intrinsics.hpp` (+43/-1), from 89da64b93 (Strata-rdna3) | same path under `engine/`; blob identical to base (49558dcc) | PORT; applies unchanged. In every daily HIP build. README-PANCAKE credits the commit inside the RDNA bundle (T-009 ADOPTED, T-378); NO T-id measures this hunk alone. `updated-strata` did not take this file; its `rdna_gr.cu` has its own DPP code and its `native_router.cu` calls `__shfl_xor_sync`. Our `native_router.cu` calls `shfl_xor_fast`, so it needs this hunk if ported. Run `tests/hip/intrinsics.cpp` and kernel parity after. | yes (header blobs) |
| `cudaGetErrorName` in gfx1100 compat | `hip_compat/cuda_runtime.h` | only in `platform/hip_compat/strata_hip.h:81`, not in `hip_compat/cuda_runtime.h` (the gfx1100 include dir, `hip_backend.cmake:105`) | PORT only if the `src/prefill/kernels.cu` launch-error diagnostic is kept (1 line; upstream changed this header, hand edit) | yes |
| PSI memory guard (MOD_PLAN 86): pauses arena loader, skips parking under pressure | `platform/mem_pressure.hpp`, `src/platform/mem_pressure.cpp`, `tests/platform/mem_pressure_test.cpp`; callers `pinned.cu:1322,1371`, `expert_source.cpp:7069,7159,7302`, `generate.cpp:13755,17887` | none; upstream `cgroup_mem.hpp` is a cgroup memory ceiling (header comment only read) | PORT. Default ON, so active in the daily preset; MOD_PLAN lists `PSI_GUARD` as default-on. No performance A/B T-id (T-595: unit tests only). `STRATA_PSI_SHED` inside it is default off, T-595 "CODED": not kept; copying the file whole leaves it inert, do not port its generate.cpp call. Owner may choose to drop the guard. | partial (header of cgroup_mem) |
| O_DIRECT refused -> keep buffered fd (da87b4cbe) | `platform/direct_io.hpp` (new, 53 lines), `src/platform/direct_file.cpp` Linux `open` | `engine/src/platform/direct_file.cpp` still opens with `O_RDONLY \| O_DIRECT` (the base line, unchanged); it added `sector_align`. `conversation_file.cpp` has an inline version of the same pattern | PORT-WITH-REWORK (bug fix; small hand edit). `direct_io.hpp` is also needed if core keeps our `expert_source.cpp` / `conversation_file.cpp` calls. No T-id found. | yes |
| STRATA_IO_URING | `direct_file.cpp` (~150 lines) | none | EXCLUDE: not in kept configs; spec 92 screen T-617, no adopt mark | not compared beyond the file diff |
| STRATA_STAGER_PROBE | `memory.hpp` `drive_probe_depth`, test cases | none | EXCLUDE: not in kept configs, no KEEP row found | yes (upstream memory.hpp = base blob) |
| `platform_memory_test` SKIP 77 | `memory_test.cpp`, CMake property | upstream returns 77 and sets SKIP_RETURN_CODE (`strata_gpu_engine.cmake:1298-1301`) | UPSTREAM-HAS-IT | yes |
| A53 IOMMU start-up note | `platform/iommu_note.hpp`, `generate.cpp:3944`, `row_miss_test.cpp` | none found by grep | EXCLUDE (optional, S): log line only; T-283 / T-516 are PASS tests, not an adoption | grep only |
| gguf IQ1_S (19) | `artifact/gguf_reader.hpp` | present | UPSTREAM-HAS-IT | yes |
| gguf I32 (26) | same | absent | EXCLUDE (poly DSV4 only) | yes |
| F4/A27 shadow pack | `artifact/shadow_pack.hpp`, `src/artifact/shadow_pack*.cpp` | none | CLOSED: T-251, T-252 DROPPED (T-413 open on bytes only) | not compared |
| Metal / SYCL stubs and source lists | `metal/`, `sycl/` | `engine/metal`, `engine/sycl` | EXCLUDE: not our backend; they only follow our added symbols. Revisit only if those builds must link ported core code | not compared |

## 5. Build system

### 5.1 Important change: llama.cpp MMQ is gone upstream
`engine/CMakeLists.txt:106-107`: MMQ left the tree in 0.2.16; CUDA and HIP build `strata_pf_own` (+ `mmq_absent.cpp`).
Our daily `build-hip/CMakeCache.txt` has `STRATA_PREFILL_MMQ=ON`, `STRATA_MMQ_KQUANTS=ON`, `STRATA_MMQ_TQ_OVERLAY=ON`.
Do not re-add these. `moe_mmq.cu`, `moe_ws.cu` are absent upstream; `moe_mmq_stub.cpp` / `moe_ws_stub.cpp` /
`moe_fused_stub.cpp` are not needed as written. Prefill owner must re-target any MMQ-dependent change.
(`moe_fused.cu`, `moe_fused_iq.cu`, `moe_f16_kq.cu`, `wmma_gemm.cu` exist upstream.)

Layout: `engine/CMakeLists.txt` includes `cmake/backends/{cpu,quant,cuda,hip}.cmake` and `cmake/strata_gpu_engine.cmake`
(engine libraries, `strata`, GPU tests). Our monolithic CMake diff (+1154/-9) cannot be applied as a patch; hand-place lines.

### 5.2 Prior port to reuse
`origin/updated-strata` (and `-v0.2.17`) is the earlier hand port into this layout. Against tag v0.2.16 its whole build change
is 42 lines: `verify_ecap_test` (+5, `engine/CMakeLists.txt`) and the RDNA block (+37, `strata_gpu_engine.cmake`). It has no
platform, hip_compat, qwen35 or poly change. It ports FEWER switches than the daily preset, so it is a lower bound.
A trial `git merge-tree` onto v0.2.23 gives add/add conflicts on `rdna_gr.cu` and `rdna_mmvq.cu` (both now upstream).

### 5.3 Our CMake options: all EXCLUDE
| Option | Daily cache | Evidence |
|---|---|---|
| STRATA_MMQ_RDNA3_J32_ROLLED + `cmake/strata_ggml_rdna3_j32.cmake` | OFF | CLOSED T-609 DROP (T-579 static only); MMQ removed upstream |
| STRATA_HIP_HEAD_FMT (head_fmt.cu, head parity tests) | OFF | CLOSED T-812 head-argmax-fused DROP (build-only PROMOTE judged noise) |
| STRATA_HIP_FAST_MATH | OFF | T-813 build only; T-815 PROMOTE void (order effect); targets strata_mmq |
| STRATA_HOST_NATIVE | OFF | no adopting T-id found |
| STRATA_BUILD_SUBFIT_FIT, STRATA_BUILD_PROBES, STRATA_ROPE_FORM_DIAG | OFF | tools / diagnostics, opt-in |
| `cmake/qsa_wave32_parity.cmake` | n/a | STRATA_QSA_WAVE32 in no kept config; screen T-626, no adopt mark seen |

### 5.4 Registrations to add in engine/ (each follows the owning area's verdict)
1. `strata_core`: add `src/platform/mem_pressure.cpp` (in strata_gpu_engine.cmake or wherever strata_core is declared);
   test `mem_pressure_test` (`tests/platform/mem_pressure_test.cpp` + the .cpp, Threads; label cpu, TIMEOUT 60).
2. RDNA: `rdna_gr.cu`, `rdna_mmvq.cu` are ALREADY listed (`strata_gpu_engine.cmake:99-100`); do not add them twice.
   Parity sources `rdna_gr_parity.cpp`, `rdna_mmvq_parity.cpp` are not upstream. Take only the test part of updated-strata's
   block. Our newer block has 7 gr variants and sets `STRATA_RDNA_KQ_MAXCOLS=32` for mmvq (avoids 193 false FAILs, per our
   CMake comment); include only what the chosen kernel version supports. `rdna_stub.cpp` is needed only if the ported
   version drops these two files from non-HIP builds (upstream lists them unconditionally).
3. `verify_ecap_test` (`src/core/verify_ecap_test.cpp`, cxx_std_17) if core ports ECAP.
4. Grammar: the daily preset passes `--grammar on`, and upstream has no `engine/src/program/grammar`. If the program owner
   keeps it: library `strata_grammar` (grammar.cpp, schema.cpp, guard.cpp; link strata_warnings), link it into `strata`,
   tests grammar_test, grammar_schema_test, grammar_guard_test (cpu). updated-hip.json drops `--grammar`; T-315 / T-318
   are the ledger rows. Not compared with upstream beyond the missing path.
5. Opt-in source groups: do NOT add unless an owner shows a kept use. No matching key in fast-hip, updated-hip,
   q2_0 adopted configs or specs 220/222 was found for: suffix_index, disco, token recycle / SSD-lite / Hydra
   (recycle_drafts), conversation disk tier, Q5K head, head shortlist (these checked in the 4 Flash-Next configs + specs);
   TEAL, RKV, XATTN, SUBFIT, BFLA, HEAD_WIDE, ROUTE_PLAN, ATTN_WMMA, HEAD_ARGMAX, PF_GU_EXACT, DEVICE_ACCEPT (checked in
   fast-hip, updated-hip, 220, 222). Files: ffn_sparse, rkv, xattn, bfla, subfit_*, head_wide, head_shortlist, route_plan,
   qsa_decode_attn_wmma, q5k_head, head_fmt, gu_exact, disco, suffix_index, recycle_drafts, conversation_disk_tier.
   This is a key-name check, not a code trace: a file may also hold default-on code, so owners must confirm. A wholesale
   copy of our generate.cpp / verify.cpp would force all of them in; hand-port instead.
6. Tests of other areas: register with the feature. Most new CPU tests are header-only one-liners.
7. Test plumbing:
   - `strata_add_pack_test` and the q2_avx1 non-native fix: UPSTREAM-HAS-IT (present by name in engine CMake; bodies not compared).
   - MOD_PLAN 93 (`add_test` wrapper, `strata_tests` target, cpu/gpu/model labels with GPUs hidden for cpu):
     not upstream (no LABELS in the checked engine CMake files). Optional PORT-WITH-REWORK, M: the wrapper must come before
     the includes and the hand-written cpu list must be redone for upstream test names. Needed only if `ctest -L cpu`
     is the port's gate. T-321 / T-350 are INFO / baseline PASS.
   - HIP `LD_LIBRARY_PATH` for ctest: upstream strata_gpu_engine.cmake already uses ENVIRONMENT_MODIFICATION
     (coverage not compared).
8. Path note for the config owner: `STRATA_HIPBLASLT_TUNING` moves to `terminal/tools/hip/gfx1100-hipblaslt-100401.txt`
   (exists in v0.2.23).

## 6. Order of work and open points
1. Apply the intrinsics.hpp hunk first (kernel ports may depend on it).
2. mem_pressure + direct_io before core/program hand ports that call them.
3. CMake lines go in the same commit as each feature.
Open: (a) DPP hunk has no own measurement; (b) PSI guard is kept only as default-on behaviour, with no A/B;
(c) which opt-in source files also carry default-on code (owners of kernels / core / program / prefill / spec).
