# WP1 decode path: port of ECAP, ROUTE_PUBLISH, COMBINE_CPU, WAIT_FUSE and the T-557 router instances onto upstream v0.2.23 (2026-11-27)

Worktree `/home/dan/port-v0223-wt/decode`, branch `wp1/decode`, base `2ef633765` (snapshot of v0.2.23). Code only: nothing was
built, compiled or run, so everything below is unconfirmed static analysis until the box builds it. Not pushed. No file owned by
another agent was edited (native_mmvq, hip_compat/intrinsics.hpp, dequant_bf16.cu, the fix files, terminal/ untouched).

## Commits (one per item, oldest first)

| # | commit | item | T-ids / credits | files |
|---|---|---|---|---|
| 1 | `76d2a8be9` | `STRATA_ROUTE_PUBLISH` (exact) | T-009, T-317; Junjie Li / nicejunjie Strata-rdna3 `50ec2ade3`; template `b286e49b6` | native_router.cu/.hpp, verify.cpp, register, docs/SETTINGS.md |
| 2 | `1caa7490c` | `STRATA_COMBINE_CPU` (exact) | T-009, T-378; nicejunjie `2745ea818`; template `7da571955` | native_moe.cu/.hpp, native_bf16.cu, verify.cpp, register, docs |
| 3 | `ca44817c0` | `STRATA_WAIT_FUSE` (exact, sync) | T-009, T-077, T-378; nicejunjie `297243a5e`; template `07220776c` | verify_kernels.cu/.hpp, native_moe.cu/.hpp, verify.cpp, register, docs |
| 4 | `acd34e5a0` | `STRATA_VERIFY_ECAP` + `_MIN_ROWS` (LOSSY) | T-588, T-589, T-591, T-270, T-310; jmnargi Strata-V100 `24894e676b` / `7c5041c358` / `376355453f` (upstream PR 3545), fork `2d44d31ec` + `9a4cd7568`; template `4e28deea6` | new core/verify_ecap.hpp, new core/verify_ecap_test.cpp, engine/CMakeLists.txt, expert_source.hpp/.cpp, verify.hpp/.cpp, generate.cpp, register, docs |
| 5 | `0181e54cc` | T-573 follow-up (coordinator request): host predicates use `sampler_temperature_greedy` | T-573; changes listed in `/home/dan/clone-of-d/src/port-v0223/wp1-fixes.md` | verify.cpp (5 sites), generate.cpp (2 sites) |
| 6 | `d6c85b840` | `STRATA_MMVF_EXACT78`: BF16 router 7/8-row exact instances (exact) | T-557; fork `9a4cd7568` (native_bf16 part) | native_bf16.cu, register, docs |

Template `ed5129de2` (GR_RDNA family) was NOT ported: upstream v0.2.23 has its own `rdna_gr.cu` (on by default on gfx1100), and
GR_RDNA_Q8 is a wave-2 rework item; its one verify.cpp line (`a.r8_down / r8_up`) needs `hc_r8`, which upstream lacks.

Commit 5 DEPENDS ON `wp1/fixes` `18577cfc8`: `strata::kernels::sampler_temperature_greedy` exists only there. Merge wp1/fixes
before (or with) wp1/decode, or the build breaks from `0181e54cc` on. The seven sites in wp1-fixes.md were checked against this
tree (same code, verify.cpp line numbers shifted by commits 1-4). In-memory `git merge-tree` of wp1/decode with wp1/fixes,
wp1/amdkern, wp1/dqfast and wp1/server (heads of 2026-11-27 night): no textual conflict (it left loose objects, no ref).

## Renames and new names

No upstream name changed meaning. Our four names keep their old spelling (no collision in v0.2.23; upstream's
`STRATA_FUSE_WAIT` is a different, untouched switch). One NEW name: `STRATA_MMVF_EXACT78` (T-557 was a code default on the
fork; here it is a default-off switch because no engine A/B exists). Old ledger rows for T-557 mean "STRATA_MMVF_EXACT78=1".

## How each item meets the v0.2.23 paths (compared = read our code and the upstream code)

| upstream path / gate | ROUTE_PUBLISH | COMBINE_CPU | WAIT_FUSE | ECAP | EXACT78 |
|---|---|---|---|---|---|
| `STRATA_VERIFY_DEVICE_HITS` (dev_hits) | refused + log line | refused + log line | not taken + log line (no plan wait there) | works as the tail skip (read: GPU plan = resident only, never capped; other rows from host zeros) | n/a |
| `STRATA_LFUSE` (gfx11 default) | n/a | exclusive by construction (LFUSE needs all-resident, cfuse the host plan); share the gate-row request | n/a | n/a | n/a |
| `STRATA_MMVF_ROWS=1` (gfx11 default) | n/a | gate row rides in upstream's rows kernel; our multi aux block only for ROWS=0 | n/a | n/a | inert for 64+-row matrices (router): A/B needs ROWS=0 |
| `STRATA_ROUTE_TAIL_RENORM` | allowed (it rewrites weights only; this publish has none) | n/a | n/a | refused at init + log line | n/a |
| `STRATA_PCIE_BALANCE` (m_bal_) | n/a | refused + log line (stamped wait) | plan wait stays stamped; log line | n/a | n/a |
| `STRATA_POOL_DEP` | n/a | n/a | n/a | capped entries never become jobs (kind -2), as tail skip | n/a |
| `STRATA_FUSE_WAIT` / `FUSE_HITS` (gfx12 defaults) | n/a | cfuse supersedes both | ours wins where both set | n/a | n/a |
| `HIP_FAST_DEC`, `ATTN_MERGE_V2`, `MEGAKERNEL`, `L2_PF`, `ROUTE_WIN` | no interaction found (GR / attention / GDN mixer / prefetch hint / non-512x10 routers) | same | same | same | same |
| Metal build (compiles engine/src/core/verify.cpp) | call compiled out | call compiled out | call compiled out | host code only | .cu only |
| new pool call sites (run_slot_rows, batch_serve, pipelined) | n/a | n/a | n/a | `sink_.ecap` set and cleared around run()'s own synchronous pool call; the other three write -1 | n/a |

Grammar guard: the grammar engine is a later wave. The serve loop's ECAP call reads `const bool ecap_grammar_hold = false;`
(`engine/src/program/generate.cpp`, next to `ver.set_ecap_window`). The grammar port must set it from its guard
(`gguard && gguard->enforcing()`), so a tool call or JSON reply in progress is never capped, as in the fork's T-591 gate.
Until then nothing is exempted and T-591 does not cover this build.

Deviations from the v0.2.17 templates (beyond re-anchoring): the gates above; Metal guards; `bf16_f32_mmvf_multi_kernel` got an
`AUX` template flag so every plain multi launch keeps the v0.2.23 kernel (aux arguments passed and ignored); the gated fused
combine uses `__fmul_rn` on CUDA (upstream #5100 lesson; the template had only the clang pragma); both new spins take
upstream's Windows HIP WDDM 1.2 s cap; ECAP's sink is cleared after the pool call; register entries via the repo's own scanner
(`tools/settings_register.py --check` exits 0; `--docs` regenerated docs/SETTINGS.md, which reproduces byte-for-byte on base).

## Unverified (nothing compiled)

- No compiler has seen any of this: HIP gfx1100, CUDA and Metal builds all unchecked; `verify_ecap_test` not built or run.
- Bitwise claims (COMBINE_CPU vs copy + hit_add + combine, EXACT78 vs `<N, 8, false>`, ROUTE_PUBLISH vs two launches) are by
  construction only; no parity ctest exists for ROUTE_PUBLISH, COMBINE_CPU or WAIT_FUSE.
- DEVICE_HITS + ECAP compatibility is read from code, not run.
- Default path identity is argued (every gate false when unset; the AUX=false kernel takes 4 extra ignored arguments), not run.
- Attribution line: the commits end with `Co-Authored-By: Claude Opus 5.5`, not "Sonnet 5.5" as the brief asked: the session's
  attribution rule names the writing model. Amend if the owner wants the other line.

## Risks

1. Commit 5 needs wp1/fixes merged first (missing symbol otherwise).
2. WAIT_FUSE: a system-scope spin in every block of the combine; a wrong port hangs the window or reads stale CPU rows.
3. ECAP is lossy and, without the grammar wave, caps tool-call windows too; T-1032 quality is still open. In today's default
   preset (`--spec 4`, no `--lookup-max-t`) `_MIN_ROWS=9` never opens, so ECAP acts only where 9+-row windows run.
4. COMBINE_CPU=1 with STRATA_MMVF_ROWS=0 also moves upstream LFUSE's gate row into the multi aux launch in all-resident windows
   (bitwise by construction, untested). COMBINE_CPU in batch windows is allowed (as in the template), untested.
5. EXACT78 and COMBINE_CPU's multi aux block are inert on gfx1100 with upstream's default MMVF_ROWS=1; old T-557 / T-009 gains
   do not transfer to the new gfx11 baseline (LFUSE, MMVF_ROWS, TSUM, HIP_FAST_DEC defaults). Re-measure all five.
6. Register `reads[].line` values are correct for this branch only; other branches' edits to verify.cpp will shift them
   (rerun the scanner after the merge; the tests check names, not lines).

## Tests to run (none run here)

Build (CMake root `engine/`, build dir off the root disk):

```sh
cmake -S /home/dan/port-v0223-wt/decode/engine -B <build-dir> -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DSTRATA_BUILD_TESTS=ON -DSTRATA_BUILD_CONVERSATION_TESTS=ON
cmake --build <build-dir> --target strata verify_ecap_test -j2
ctest --test-dir <build-dir> --output-on-failure -R '^(verify_ecap_test|verify_parity|verify_batch_parity|spec_verify_parity|router_top10_parity|native_moe_gated_test|native_multi_parity|mmvf_rows_parity)$'
```

Also: a CUDA compile (or type-check) of native_bf16.cu, native_moe.cu, native_router.cu, verify_kernels.cu, verify.cpp; a Metal
configure+compile of verify.cpp if a Mac is available; `python3 /home/dan/port-v0223-wt/decode/tools/test_settings_register.py`.

Box (night queue, one item at a time, against plain v0.2.23 with its gfx11 defaults, A B B A):
1. Default identity: this branch with every switch unset vs plain v0.2.23: bitwise ctests pass, no new log line appears.
2. A bitwise check of EXACT78 at 7 and 8 rows (needs `STRATA_MMVF_ROWS=0`), then its A/B with ROWS=0 in both arms.
3. Per-flag A/B: `ROUTE_PUBLISH=1`; `COMBINE_CPU=1`; `COMBINE_CPU=1 WAIT_FUSE=1`; `WAIT_FUSE=1` alone; watch for verify timeouts.
4. `STRATA_VERIFY_DEVICE_HITS=1` with each switch: the refusal lines appear and decode stays correct (ECAP: zero rows path).
5. ECAP: `STRATA_VERIFY_ECAP=0 STRATA_VERIFY_ECAP_MIN_ROWS=9` with `--lookup-max-t 12` (else inert); the serve line
   `STRATA_VERIFY_ECAP: N draft-only CPU experts skipped`; `quality_gate.py` vs plain v0.2.23; `task_gate.py` (tool calls) only
   after the grammar wave sets `ecap_grammar_hold`.
