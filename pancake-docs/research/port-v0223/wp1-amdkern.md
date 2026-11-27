# WP1 amdkern: gfx11 GEMV wave kernel, DPP shuffles, RDNA parity tests (port to upstream v0.2.23)

Date 2026-11-27. Worktree `/home/dan/port-v0223-wt/amdkern`, branch `wp1/amdkern` (on the v0.2.23 snapshot `2ef633765`).
Code only: nothing was compiled, built or run (no hipcc / ctest in this session). Not pushed.

## Commits

| commit | what |
|---|---|
| `57e77c247` | STRATA_RDNA_MMVQ_WAVE=3 (default off) in `engine/src/kernels/cuda/native_mmvq.cu`, setter in `native_mmvq.hpp`, register entry, `docs/SETTINGS.md` regenerated, test `rdna_wave_parity` + ctest |
| `5798fc147` | gfx11 DPP xor shuffles in `engine/include/strata/hip_compat/intrinsics.hpp` behind CMake option `STRATA_HIP_DPP_SHFL` (OFF), `engine/cmake/hip_backend.cmake`, test `engine/tests/hip/dpp_shfl_parity.cpp` + ctest |
| `950b514bf` | `engine/src/kernels/rdna_mmvq_parity.cpp`, `engine/src/kernels/rdna_gr_parity.cpp` re-targeted to upstream's RDNA kernels + ctest |

All ctest lines are in one block of `engine/cmake/strata_gpu_engine.cmake` (after the HIP test block, `if(STRATA_ENABLE_HIP AND STRATA_BUILD_TESTS)`).
`python3 tools/settings_register.py --check` and `pytest tools/test_settings_register.py` pass. Commit trailer: `Co-Authored-By: Claude Opus 5.5`
(the session model; the brief asked for Sonnet 5.5).

## 1. STRATA_RDNA_MMVQ_WAVE=3 (K11)

- Code: new `#elif defined(__HIPCC__)` branch of upstream's `STRATA_WAVE_MMVQ` macro (upstream's branch is `#if STRATA_HIP_GFX906` only).
  The kernel is the fork's exact mode 3 (25428a7f2): one wave per row plays the four warps of the generic exact layout in registers,
  warp partials added in warp 0's order, then `warp_sum`. Small-format shape screen kept in `small_mmvq` (`n_in <= 1024 || (n_in <= 2560 && n_out >= 1024)`).
  Only value `3` turns it on; read at first use (upstream's B6 pattern) instead of at load; prints one `strata: STRATA_RDNA_MMVQ_WAVE=3` line when on.
  `native_mmvq_set_rdna_wave(int)` / `native_mmvq_rdna_wave()` added for the test (no-op / 0 in CUDA and gfx906 builds).
- Name: upstream parses `STRATA_MMVQ_WAVE` (gfx906 wave64 layout, `=0` turns it off; `native_mmvq.cu:2505`, `mmvq_multi_parity`). No collision,
  no other `RDNA_MMVQ*` name upstream: **no rename**.
- Duplicate dispatch: the fork's `native_mmvq()` switch hook for types 12/13/14/23 is not ported. Upstream calls `rdna_*` inside each format function
  before `STRATA_WAVE_MMVQ`, so each call is dispatched once.
- Which kernel wins (per call, in this order): `q6_packed_mmvq` / `q8_packed_mmvq` registry hits (gfx11 defaults `STRATA_Q6_PACKED`, `STRATA_Q8_PACKED`)
  -> upstream `rdna_mmvq.cu` when `STRATA_RDNA_Q6K=1` or gfx11 default `STRATA_HIP_FAST_DEC=1`: Q6_K and IQ4_XS at 1..16 columns, Q4_K / Q5_K at 4..16
  (1..3 with `STRATA_RDNA_KQ_ALL`), IQ3_S, Q8_0 WMMA at 8..16 -> the wave kernel -> generic. So with upstream's gfx11 defaults the wave kernel serves only
  Q4_K / Q5_K at 1..3 columns, Q3_K, Q2_0, and Q4_0 / Q5_0 / Q8_0 / IQ4_NL inside the shape screen (Q8_0 at 1..7 columns, not packed). Callers that use
  `native_mmvq_pair` (LFUSE, gfx11 default; Q8_0 2..8 columns) skip it (both are the exact layout). `STRATA_TSUM` (gfx11 default) and `STRATA_B6_MMVQ_ROWS`
  sit inside `launch_multi`, after the wave check: the wave wins over them (all claimed bitwise the same). The wave ignores `multi_exact` (as gfx906's).
- em0 = 8 IQ2_XS path: no overlap. IQ2_XS (type 17) goes `native_mmvq -> iq_mmvq`, never to `STRATA_WAVE_MMVQ`; the em0 = 8 gate/up is
  `iq_kernels.cu native_gu_fused_kernel<17>` (grouped experts), a separate path.
- Consequence (static analysis, unconfirmed): on v0.2.23 defaults WAVE=3 may be inert for the Flash-Next IQ2_XS pack if its dense matrices are Q6_K /
  IQ4_XS / packed Q8_0. Which dense types the pack has was not checked. The night A/B decides.
- Default off: unset = upstream behaviour (one extra host branch per call, `g_rdna_wave == 3`). The binary is not byte-identical (new kernel instantiations).

## 2. gfx11 DPP xor shuffles (K12)

- Was default on in pancake (89da64b93, Junjie Li / Strata-rdna3), absent upstream. Now opt-in: `cmake -DSTRATA_HIP_DPP_SHFL=ON` defines
  `STRATA_HIP_DPP_SHFL=1` on `strata_hip_runtime` (every HIP source). OFF: `shfl_xor_sync` keeps upstream's body; only unused inline templates
  (`shfl_xor_dpp`, `shfl_xor_fast`) are added, so no code changes. `STRATA_DPP_SHFL` and `shfl_xor_fast` (pancake names, e.g. the port branch's
  `native_router.cu rf_xor`) still exist and are DPP only when the option is on.
- Exactness: bitwise. It is a register move, not arithmetic: each lane receives the 32-bit word of `lane ^ mask`, the same lane `__shfl_xor`
  reads. This holds when all 32 lanes are active and the mask is wave-uniform. That is the full-mask CUDA contract, and the shim already traps on other masks.
  Masks other than 1/2/4/8/16, widths above 32 and value sizes other than 4/8 bytes keep `__shfl_xor`. This is claimed from the ISA and not yet run:
  `hip_dpp_shfl_parity` checks it.
- It changes every gfx11 kernel that uses `__shfl_xor_sync`, so measure it as a build A/B (K12, wave 3), not as an env arm.

## 3. Tests (all GPU, synthetic, exit 77 off wave32 / where not built; registered only with `STRATA_ENABLE_HIP AND STRATA_BUILD_TESTS`)

| ctest | env / args | checks |
|---|---|---|
| `rdna_wave_parity` | `STRATA_RDNA_Q6K=0;STRATA_TSUM=0` | WAVE=3 vs generic exact layout, bitwise: Q4_0 Q5_0 Q8_0 IQ4_NL Q2_0 Q3_K Q4_K Q5_K Q6_K IQ4_XS, 3 shapes, T 1..16. It also proves which kernel ran: past 4 columns `multi_exact=false` changes the generic layout but not the wave kernel. The control must have power for every format, and the screen must keep the generic layout outside it |
| `rdna_wave_parity_tsum` | `...;STRATA_TSUM=1` | the same against the TSUM reduction (gfx11 default) |
| `rdna_wave_parity_rdna` | `STRATA_RDNA_Q6K=1;STRATA_TSUM=1` | the RDNA kernels win where they take the call (wave on = off there); the wave serves the rest |
| `hip_dpp_shfl_parity` | - | `shfl_xor_dpp` vs `__shfl_xor` bitwise: 19 mask/width pairs x float/int/double/uint64 (NaN payloads, inf, -0, subnormals), the partner-lane oracle, the warp_sum/max trees, and `__shfl_xor_sync`; runs in a default build too |
| `rdna_mmvq_parity` | `STRATA_RDNA_Q6K=1` | upstream rdna_mmvq.cu vs a float64 host reference (`strata::quant::dequant_row`), bound 1e-4: Q4_K Q5_K Q6_K IQ4_XS + **IQ3_S, Q8_0 WMMA (8..16), two-matrix `*_mmvq2`** (new over the pancake test). Also: two runs bitwise, and native_mmvq bitwise the direct call (dispatch) |
| `rdna_mmvq_parity_native` | `--native`, `STRATA_RDNA_Q6K=0` | control: generic kernels against the same reference; the RDNA calls must decline; generic column-count invariance is required (the HIP build does not register upstream's `mmvq_multi_parity`) |
| `rdna_gr_parity` | `STRATA_GR_RDNA=0` | upstream rdna_gr.cu vs default read, BF16 rows, T 1..8, 1e-4 |
| `rdna_gr_parity_q8` | `--q8 --tol 3e-2` | int8 + fp32 scales (`s_down/s_up`, the HC_REQ8 layout; replaces our dropped r8 copies). A8 activations make it lossy |
| `rdna_gr_parity_q8_fused` | `+STRATA_GR_FUSED=1` | the same with the one-launch fused form requested |

The rdna_mmvq reference changed from "native generic" to float64 because upstream reads `STRATA_RDNA_Q6K` once and checks it inside every `rdna_*`
call, so one process cannot run both sides. The `_native` control closes the loop: both sides are within 1e-4 of float64, so they are within 2e-4 of each other.
Dropped: the GR_RDNA_A8 / GR_INJ_UP / ONLY / RW variant tests (those switches do not exist upstream), and `STRATA_RDNA_KQ_MAXCOLS`.

## Renames

- `STRATA_NO_DPP_SHFL` (compile-time opt-out, default on) -> `STRATA_HIP_DPP_SHFL` (CMake option / compile definition, default OFF).
  It is not an env setting, so there is no register entry. Presets, `build_updated.sh` and the ledger need this line (other owners).
- `STRATA_RDNA_MMVQ_WAVE`: unchanged (values 1 / 2 of the fork are not ported: off).

## Unverified (nothing compiled or run)

1. HIP compile of all new code, in particular: device lambdas and `__builtin_memcpy` in `dpp_shfl_parity.cpp`; the `.cpp` tests via the shim force-include;
   linking `strata_quant` into `rdna_mmvq_parity` (it exists when `STRATA_BUILD_TESTS` is on).
2. Bitwise wave = generic on gfx1100 under clang's default fp-contract. The fork claimed it and never verified it on v0.2.23 layouts; `rdna_wave_parity` decides.
3. The bounds 1e-4 (rdna_mmvq, incl. the Q8_0 WMMA path) and 3e-2 (GR int8) come from the pancake tests and never ran on hardware (pancake TEST_LEDGER.md T-990).
4. That the wave-proof control has power at the chosen shapes (2560- and 4096-wide rows). This is reasoned from the blocks-per-iteration counts, not run.
5. Whether the fused GR form really runs in `rdna_gr_parity_q8_fused`. The card's grid plan decides that, and it is not visible to the test.
6. The DPP claim for partially active waves (outside the contract) rests on ISA docs only.

## Tests to run (box; build first)

```sh
cmake -S /path/to/amdkern/engine -B build-hip -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSTRATA_BUILD_TESTS=ON
cmake --build build-hip --target strata rdna_wave_parity rdna_mmvq_parity rdna_gr_parity hip_dpp_shfl_parity hip_intrinsics native_mmvq_multi -j2
ctest --test-dir build-hip -R '^(rdna_|hip_dpp_shfl_parity|hip_intrinsics|native_mmvq_multi)' --output-on-failure
# DPP on: a second build dir with -DSTRATA_HIP_DPP_SHFL=ON, the same ctest line, then the full GPU suite there
# (it touches every kernel that shuffles): ctest --test-dir build-hip-dpp --output-on-failure --timeout 300
python3 tools/settings_register.py --check && python3 -m pytest -q tools/test_settings_register.py
```

A skip (77) or "Not Run" is not a pass. Night A/B (wave 3): `STRATA_RDNA_MMVQ_WAVE=3` on/off on v0.2.23 defaults; DPP build on/off.

## Left for other owners

README-PANCAKE credits (Strata-rdna3 / Junjie Li 89da64b93 for the DPP hunk and the wave kernel lineage); preset (`STRATA_RDNA_MMVQ_WAVE=3`
keeps its name; the DPP is a build flag now); ledger and MOD_PLAN rows for the rename; a full `tools/settings_register.py` regeneration after all
WPs merge (my entry was added by hand; other entries' read line numbers in `native_mmvq.cu` shifted by about 100 lines and were not refreshed).
