# Inventory A: tested set `c0030eaf8..origin/updated-strata` (33 commits) onto upstream `v0.2.23`

Repo: `/home/dan/clone-of-d/src/Strata`. Read-only, object-level git only. No build, test or GPU run.
Heads: base `c0030eaf8` (v0.2.16 snapshot), ours `origin/updated-strata` = `36c907c6e`, target `v0.2.23` = `4560d0379`,
ledger and plan from `origin/port/rdna3-decode` = `1b7b6b777` (`TEST_LEDGER.md`, `MOD_PLAN.md`).
Scope (owner change): port only KEPT changes plus the plumbing they need. Everything else is EXCLUDE.

## 0. Read this first

1. **v0.2.23 changes the baseline.** On discrete gfx1100, `engine/src/core/arch_defaults.cpp` `apply_arch_defaults` now applies
   `engine/include/strata/core/gfx11_extra.hpp`: an "exact" set (LFUSE, QFUSE, HEAD_MIX_MULTI, GDN_PP=2, Q6_PACKED, Q8_PACKED,
   EXPDEC, ...) and a WMMA set that includes `STRATA_HIP_FAST_DEC=1` and `STRATA_PF_F16=2`. `HIP_FAST_DEC=1` turns on upstream's
   RDNA_Q6K and GR_RDNA. User settings win; unset keys now get upstream defaults. Gains measured against plain v0.2.16 do not carry over.
2. **Upstream took the RDNA kernels** (new `engine/src/kernels/cuda/rdna_gr.cu`, `rdna_mmvq.cu`; commits d31256b79, 5ea521afe,
   0435d6950, d6e238978). Drop our versions.
3. **A clean auto-merge is not safe.** (a) `native_mmvq.cu` auto-merges into a second Q6K / KQ dispatch (our `case 12/13/14/23`
   `if (rdna_q6k_enabled() && ...) break;` lines, next to upstream's calls inside the per-format functions). (b) CMake auto-merges
   so that CUDA builds would compile both `rdna_stub.cpp` and upstream's `rdna_gr.cu` / `rdna_mmvq.cu` (duplicate symbols expected).
   (c) our `cfuse_on`, `g_wait_fuse` and `rpub` gates in `verify.cpp` do not know upstream's new `dev_hits`
   (`STRATA_VERIFY_DEVICE_HITS`; `resident_hits_plan` runs before the publish). Add `!dev_hits`. gfx11 defaults do not set it.
4. **Quality (T-1032):** `updated`, `updated-exact` and `updated-turbo` all REJECT on both rules against stock v0.2.16
   (mismatch 4.30-4.58% vs stock 1.32/1.41%). Cause NOT attributed. `updated-exact` still carried PROMPT_ATTN_IMMA,
   HIPBLASLT_TUNING, GR_RDNA_A8, GR_INJ_UP, GR_FUSED. T-1030 speed gains are not quality-verified.

## 1. Kept status of the switches introduced by these commits

All 13 are set in `configs/pancake/flashnext-iq2_xs-updated-hip.json` (both branches) and in the `updated` arm of specs 220 / 222
on `origin/port/rdna3-decode`. "Kept" here comes from that preset rule (a); the right column says how strong the evidence is.

| Switch | Lossy? | Keep evidence | Strength / caveat | v0.2.23 |
|---|---|---|---|---|
| STRATA_RDNA_Q6K | claimed exact (bounded, not bitwise) | preset; MOD_PLAN s.3; T-009, T-081 ADOPTED, T-990, T-1011 KEEP | two-run KEEP; T-1021 marks it untrusted | upstream, same name |
| STRATA_GR_RDNA | claimed exact (bounded) | preset; MOD_PLAN s.3; T-009, T-378, T-990 | T-1016 / T-1027 INCONCLUSIVE | upstream, same name |
| STRATA_GR_RDNA_Q8 | **LOSSY** | preset; MOD_PLAN s.3 | T-1016 INCONCLUSIVE; in T-1029 G2 (INCONCLUSIVE) | no such name; see STRATA_HC_REQ8 |
| STRATA_GR_RDNA_A8 | **LOSSY** | preset; MOD_PLAN s.3; T-1011 KEEP (+1.9/+1.8/+2.0%) | weak (below +2% on two cases) | implied by upstream int8 path |
| STRATA_GR_INJ_UP | **LOSSY** | preset; MOD_PLAN s.3 | T-1016 INCONCLUSIVE | implied by upstream int8 path |
| STRATA_GR_FUSED | **LOSSY** | preset; MOD_PLAN s.3 | T-1014 PROMISING-LOW; edit -11.3%, prompt -15.8% in that one run | upstream, same name (int8 path only) |
| STRATA_RDNA_MMVQ_WAVE=3 | claimed exact | preset; MOD_PLAN s.3; T-990 | T-1014 PROMISING-LOW (+0.1/-1.0/-1.6/+0.7%) | NOT upstream (wave kernel is gfx906 only) |
| STRATA_ROUTE_PUBLISH | claimed exact | preset; T-009 ADOPTED | about 0.4% (21.60 to 21.51 ms); no single-flag screen; T-317 unsafe with deferral | NOT upstream |
| STRATA_COMBINE_CPU | claimed exact | preset; MOD_PLAN s.3; T-009 | bundle number only | NOT upstream |
| STRATA_WAIT_FUSE | claimed exact | preset; MOD_PLAN s.3; T-009 (T-077 dropped the "off" arm) | T-077 off = no difference | NOT upstream (upstream's FUSE_WAIT is a different kernel) |
| STRATA_POOL_FUSE_PHASES | exact | preset; MOD_PLAN s.3; T-224 ADOPTED | edit +2.5% +-1.7 | replaced by STRATA_POOL_DEP (default on) |
| STRATA_VERIFY_ECAP=0 | **LOSSY** | preset; T-588, T-589 PASS, T-591 PASS, MOD_PLAN D1, T-990 owner KEPT | gates ran on the fork with grammar guard | NOT upstream |
| STRATA_VERIFY_ECAP_MIN_ROWS=9 | **LOSSY** (same) | same | same | NOT upstream |

HIPBLASLT_TUNING (upstream switch, our preset entry; T-096, T-1011 KEEP, T-1001 restored) is listed lossy in the T-1024 G2 group.
The table `terminal/tools/hip/gfx1100-hipblaslt-100401.txt` is the identical blob in v0.2.16, v0.2.23 and ours.

T-1027 (not among the 33 commits, preset-only): `STRATA_MTP_TOP2=1` KEEP is **not in the preset** on either branch (add it, owner
check: the v0.2.23 comment in `engine/src/core/mtp.cpp:704` calls it "a diagnostic for tree drafts");
`STRATA_HEAD_MIX_MULTI` KEEP is already in the preset and is an upstream gfx11 default; `STRATA_GDN_CHUNKED_MIN` DROP (not in the preset).

## 2. Per commit (chronological)

Verdicts: PC = PORT-CLEAN, PWC = PORT-WITH-CONFLICTS, UP = UPSTREAM-HAS-IT, OBS = OBSOLETE, EX = EXCLUDE.
Conflicts come from one three-way `git merge-tree --merge-base=c0030eaf8 v0.2.23 origin/updated-strata` of the whole range
(not per commit). It wrote merge result tree `688677231d` into the object store; no ref or work file changed.

| # | Commit | Verdict | Note |
|---|---|---|---|
| 1 | 413205345 RDNA_Q6K | **UP** | compared: dispatch and gating (kernel inner loops NOT compared) |
| 2 | 6e94f536a host tuning scripts | EX | tool, no keep verdict; `tools/pancake/host_tune*.sh`, `os_tune.sh`, `pcie_link.py` |
| 3 | bb2af853c tuned flags at start | EX | delivery mechanism; no kept switch needs it (preset sets them). Owner question, s.5 |
| 4 | 04f599bc5 flag_diag | EX | diagnostic tool |
| 5 | 16ff988d3 tuned flags trim | EX | with #3; STRATA_TUNED_FLAGS likewise |
| 6 | 3c476d2d4 build_updated.sh | **PC** | build plumbing; new file |
| 7 | 10480acdb expert-profile-pancake.bin | **PC** | exact (placement); T-194 +6.7% (on a 3060), MOD_PLAN s.3 |
| 8 | b7c5f1f80 bench script, specs, 2 presets | EX | harness; the preset is carried by #33 |
| 9 | e086b71ed README-PANCAKE | EX | docs; rewrite after the port |
| 10 | adfa47126 flag_diag text | EX | tool |
| 11 | 72cf99497 README | EX | docs |
| 12 | 75ff09713 GR_RDNA family | **UP** | compared partly, see 3.2; needs box proof for the int8 path |
| 13 | 25428a7f2 RDNA_MMVQ_WAVE=3 | **PWC** | compared |
| 14 | acea89dc9 ROUTE_PUBLISH | **PWC** | compared |
| 15 | ba0b522c3 COMBINE_CPU | **PWC** | compared |
| 16 | 6d502569e WAIT_FUSE | **PWC** | compared |
| 17 | dddda761b POOL_FUSE_PHASES | **UP** | compared: upstream code against our commit description (our mode-7 body not re-read) |
| 18 | 60d213029 VERIFY_ECAP + MIN_ROWS | **PWC** | compared; lossy |
| 19 | c5ab8ea26 preset and specs | EX | specs = harness; preset keys carried by #33 |
| 20 | 80bbca852 flag_diag candidates | EX | tool |
| 21 | 5b57f28da tuned flags | EX | with #3 |
| 22 | 0ccc52738 bench script | EX | harness |
| 23 | 00c9d631a README | EX | docs |
| 24 | eec893267 bench short plan, bench-sched.sh | EX | harness |
| 25 | a7be37812 bench script | EX | harness |
| 26 | d9eeedcb9 flag_diag, diag_group.py | EX | tool fix for an excluded tool |
| 27 | d0482196e bench-exact.sh | EX | harness |
| 28 | c8a012fa9 tuned-flags cleanup, in-tree paths | EX | its preset path fix (`<REPO>/terminal/tools/hip/...`) goes into #33 |
| 29 | 00c464544 status page /status, /pancake | EX (owner decision) | owner-ordered (T-989), no keep verdict by test; would be PWC (`server.py`, 1 hunk) |
| 30 | 9c2469181 tuned flags, flag_diag exactness | EX | with #3 / #4 |
| 31 | 05bf298c4 tuned flags hipBLASLt, README | EX | the preset already sets the table |
| 32 | 6dd8b1e1f README | EX | docs |
| 33 | 36c907c6e preset cleanup + turbo draft | **PWC** (content rewrite, not textual) | default preset kept; turbo draft EXCLUDE (T-1029: 0 flags joined) |

**Counts: PORT-CLEAN 2, PORT-WITH-CONFLICTS 6, UPSTREAM-HAS-IT 3, OBSOLETE 0, EXCLUDE 22.**

Excluded switches / settings: STRATA_TUNED_FLAGS / `--no-tuned-flags`; `--lookup-max-t`, `--adapt-every`, STRATA_PIN_BY_NEED
(removed by T-1020; the preset and specs 220 / 222 **on port/rdna3-decode still contain all three**, so use the
`origin/updated-strata` preset); turbo extras STRATA_NO_MULTI_GR, STRATA_ATTN_MERGE_V2 from the draft turbo preset (ATTN_MERGE_V2
is an upstream gfx11 default anyway).

## 3. Per kept group: files, upstream state, what to do

Paths are under `/home/dan/clone-of-d/src/Strata/`.

### 3.1 RDNA_Q6K (#1) - UPSTREAM-HAS-IT
- Ours: `engine/src/kernels/cuda/rdna_mmvq.cu`, `rdna_stub.cpp`, `engine/src/kernels/rdna_mmvq_parity.cpp`, hooks in
  `native_mmvq.cu` / `.hpp`, cmake, register.
- Upstream: same switch; Q6_K, Q4_K, Q5_K, IQ4_XS (also IQ3_S, T=8..16 Q8_0 WMMA, DP4A for types 8 / 18). Q4/Q5 below 4 columns
  stay native unless STRATA_RDNA_KQ_ALL (same limit as ours). 9..16 columns run as slices of 8; ours used one kernel. Speed of that
  difference NOT measured. Q80 WMMA path is also enabled by STRATA_RDNA_Q6K=1 (STRATA_RDNA_Q80_WMMA=0 turns it off).
- Do: take no engine hunk. Delete our duplicate dispatch and declarations. Optionally port only `rdna_mmvq_parity.cpp` and its
  `add_executable` / `add_test` block (upstream registers no rdna ctest). It needs declarations of `rdna_q6k_mmvq` / `rdna_kq_mmvq`
  (upstream declares them locally in `native_mmvq.cu`). Not compile-checked.
- Merge: add/add conflict `rdna_mmvq.cu` (11 hunks): take upstream.

### 3.2 GR_RDNA family (#12) - UPSTREAM-HAS-IT
- Ours: `rdna_gr.cu`, `rdna_gr_parity.cpp`, `core/native_dense.cpp` (`hc_r8` int8 + fp16 scale from the GGUF Q8_0 / BF16 rows),
  `weights.hpp`, `fused_gr.hpp` / `.cu`, `verify.cpp`, `prefill.cpp`, `generate.cpp` (skips BF16 copies).
- Upstream (whole `rdna_gr.cu` read): GR_RDNA read, split-K down, partial-folding up, grid-barrier fused launch (STRATA_GR_FUSED=1,
  WDDM-bounded, CU-count gate), barrier allocation fix #6730 / #6760. The int8 path runs when `FusedGrArgs.s_down / s_up` are set:
  it always uses int8 activations (= our A8) and computes inject rows in their own block (`inject_slice`, = our INJ_UP).
- Those scales come from **STRATA_HC_REQ8=1** (`core/weights.cpp` `load_hc_q8`; the switch already existed in v0.2.16).
- **Differences (UNVERIFIED on box):** `load_hc_q8` reads the **pack**. It silently skips HC tensors that are already resident,
  and errors for a non-resident down / up tensor that is not BF16 (2 or 4 bytes per element). With the native Flash-Next IQ2_XS
  setup either case is possible (not checked); a skip would leave `s_down` empty, so the int8 path would not run. Check the
  `STRATA_HC_REQ8:` log line and that the int8 kernels are really used. It requantizes with fp32 scales (ours: GGUF
  Q8_0 bytes as stored, fp16 scales). It is refused on a layer split. `STRATA_HC_Q8=1` (GGUF Q8_0 bytes) takes `launch_q8`
  **before** the RDNA branch, so it bypasses rdna_gr; keep STRATA_HC_Q8=0.
- Compared: upstream kernel file, loader and hook; ours loader, hooks, cmake, commit text. Our kernel body not diffed line by line.
- Do: drop all engine hunks (`hc_r8`, `r8_down / r8_up`, `rdna_r8_*`, `hc_wd` prefill condition, generate.cpp skip block).
  Preset: GR_RDNA=1, GR_FUSED=1, replace GR_RDNA_Q8 with STRATA_HC_REQ8=1 only after the box check; delete GR_RDNA_A8, GR_INJ_UP.
  `rdna_gr_parity.cpp` uses `r8_down`: rewrite to `s_down / s_up` or leave out (its variant env switches do not exist upstream).
  Merge: add/add conflict `rdna_gr.cu` (26 hunks): take upstream. A port of our own int8 layout is the fallback if REQ8 fails.

### 3.3 RDNA_MMVQ_WAVE=3 (#13) - PWC
- `native_mmvq.cu`, register, SETTINGS.md. Upstream has STRATA_MMVQ_WAVE=0 and a wave kernel under `STRATA_HIP_GFX906` only.
- `.cu` auto-merges (the new `#elif defined(STRATA_USE_HIP)` branch); conflicts only in register / docs.
- Not compared: interaction with upstream defaults Q6_PACKED / Q8_PACKED and the earlier HIP_FAST_DEC returns, which may leave
  this kernel with fewer shapes. Measure on v0.2.23 before relying on it (old evidence is weak).

### 3.4 ROUTE_PUBLISH (#14) - PWC
- `native_router.cu` / `.hpp` (unchanged upstream), `verify.cpp`, register. No upstream `top10_publish_res`.
- Add `!dev_hits` to `rpub`. Upstream's optional `route_tail_renorm` sits between top-10 and publish and changes weights only.
  VERIFY_DEFER_CPU is not in v0.2.23 `engine/src`.

### 3.5 COMBINE_CPU (#15) - PWC
- `native_bf16.cu` (unchanged upstream), `native_moe.cu` (upstream +6 lines, auto-merged, not read), `native_moe.hpp`, `verify.cpp`.
- Add `!dev_hits` to `cfuse_on`. LFUSE is now a gfx11 default (not set on discrete gfx1100 per spec 222's note for v0.2.16);
  `cfuse_on` requires `!ar_on()` and `lfuse_on` requires `ar_on()`, and both share the `w_sgi` gate row: test mixed windows.

### 3.6 WAIT_FUSE (#16) - PWC
- `verify_kernels.cu` / `.hpp`, `native_moe.*`, `verify.cpp`. One conflict in `verify_kernels.cu`: upstream `l2_prefetch_ranges`
  against our `wait_flag_copy_i32`: keep both (same resolution as T-1007). Also check the kernel definition and the upstream
  `l2pf` block that now sits before the CPU-row wait: with cfuse + wait_fuse that wait moves into the combine.
  Keep after #15. Add `!dev_hits`.

### 3.7 POOL_FUSE_PHASES (#17) - UPSTREAM-HAS-IT
- Upstream `pool.cpp` `dep_task` (mode 7): gate/up tasks first, each down task waits only for its own expert, quantize once;
  `STRATA_POOL_DEP` on by default (`=0` off); not used with NUMA split, static slices or Q2 kernels. Absent in v0.2.16.
- Do: take no hunk (`pool.cpp` 2 conflict hunks: take upstream; **also revert the auto-merged `pool.hpp` lines**). Drop the preset key
  and register entry (same as T-1007).

### 3.8 VERIFY_ECAP (#18) - PWC, lossy
- `core/verify_ecap.hpp` + `verify_ecap_test.cpp` (new), `expert_source.{hpp,cpp}`, `verify.{hpp,cpp}`, `generate.cpp`,
  `engine/CMakeLists.txt`, register. No upstream equivalent.
- Conflicts: `verify.cpp` include (keep `pending_cuda_error.hpp` and `verify_ecap.hpp`); `expert_source.hpp` `GpuPlanSink`
  (keep `hit_out_dev`, `device_hits_only` and `ecap`, `ecap_first`). The skip in `expert_source.cpp` auto-merges.
- Not tested with `device_hits_only`. `--grammar` has no match in v0.2.23 `generate.cpp`; no grammar-guard exemption exists in our
  port, so tool-call replies are capped. T-591 does not cover this: rerun the task gate.

### 3.9 Expert profile, build script, preset (#7, #6, #33)
- `data/expert-profile-pancake.bin`: new path, same size (196,632 bytes) as v0.2.23 `terminal/data/expert-profile.bin`;
  loader format NOT compared. Check the engine log accepts it.
- `tools/pancake/build_updated.sh`: new file. Every named STRATA_* CMake option still occurs in v0.2.23; option semantics not compared.
- `configs/pancake/flashnext-iq2_xs-updated-hip.json`: start from `origin/updated-strata`. Drop STRATA_POOL_FUSE_PHASES,
  GR_RDNA_A8, GR_INJ_UP; handle GR_RDNA_Q8 as in 3.2; keep the in-tree `terminal/tools/hip` path. Decide STRATA_MTP_TOP2.
  Other upstream keys in the preset are outside this inventory (not checked). Decide explicitly on every new gfx11 default
  (notably PF_F16: preset 1, upstream default 2; GDN_PP: preset 1, default 2). Add `configs/pancake/flashnext-iq2_xs-plain-upstream.json`
  only if the benchmarks will run from the port branch.

### 3.10 Register and docs
`terminal/data/settings-register.json` was rewritten upstream (+26890 / -13391; 16 conflict hunks). Take upstream, then add only
RDNA_MMVQ_WAVE, ROUTE_PUBLISH, COMBINE_CPU, WAIT_FUSE, VERIFY_ECAP, VERIFY_ECAP_MIN_ROWS (RDNA_Q6K, GR_RDNA, GR_FUSED already exist).
Regenerate `docs/SETTINGS.md` with `tools/settings_register.py --docs` (5 conflict hunks).

All 9 conflicted files: `docs/SETTINGS.md`, `engine/include/strata/core/expert_source.hpp`, `engine/src/core/verify.cpp`,
`engine/src/kernels/cpu/pool.cpp`, `engine/src/kernels/cuda/{rdna_gr.cu,rdna_mmvq.cu,verify_kernels.cu}`,
`terminal/data/settings-register.json`, `terminal/serve/server.py` (status page only; leave upstream if #29 stays out).

## 4. How the 0.2.17 port did it (T-1007, `origin/updated-strata-v0.2.17` = `dc4312973`)
Cherry-picked one group per commit. Clean: expert profile, build script, ROUTE_PUBLISH, COMBINE_CPU. Q6K / GR / WAVE: only the
generated SETTINGS.md. WAIT_FUSE: kept both functions in `verify_kernels.cu`. ECAP: kept both sides of the include and `GpuPlanSink`.
POOL_FUSE_PHASES skipped (POOL_DEP). Status page, tuned flags, tools, harness, specs not ported. T-1007 records an offline port with
no box and no GPU, and MOD_PLAN says "pushed, not built on the box yet". v0.2.17 had no RDNA files in that port's conflicts, so its
Q6K / GR resolutions do **not** apply to v0.2.23.

## 5. Proposed commit order (branch from tag v0.2.23; hand-port, do not cherry-pick UP or EX commits)
1. build_updated.sh (#6).
2. Expert profile (#7).
3. Q6K parity test only (from #1), optional; then run it on upstream's kernel.
4. GR parity test rewritten to `s_down / s_up` (from #12), optional but it is the only GR check we have.
5. RDNA_MMVQ_WAVE=3 (#13).
6. ROUTE_PUBLISH (#14) + `!dev_hits`.
7. COMBINE_CPU (#15) + `!dev_hits`.
8. WAIT_FUSE (#16) + `!dev_hits`.
9. VERIFY_ECAP (#18) with `verify_ecap_test`.
10. Preset (#33 as rewritten). Each engine commit carries its own register entry and regenerated docs.

Owner decisions: (a) tuned-flags mechanism (#3 and followers): on v0.2.23 its remaining content is largely default or in the preset
(`--pcie-frac 0`, WAVE=3, hipBLASLt table); port only if the plain start must apply them. (b) status page (#29). (c) STRATA_MTP_TOP2.
(d) whether to keep weak or lossy preset-only switches (GR_FUSED, GR_INJ_UP, WAVE=3) given T-1032.

## 6. Build and tests (NOT run here; run in the porting session)
- Build: HIP gfx1100 with `tools/pancake/build_updated.sh` (it builds only target `strata`; configure with STRATA_BUILD_TESTS and
  build the test targets separately). Also compile a CUDA build or CUDA type-check for `verify.cpp`, `native_moe.cu`,
  `native_bf16.cu`, `native_router.cu`, `verify_kernels.cu`.
- Python: `python3 tools/settings_register.py --docs` (then no further diff), `tools/test_settings_register.py`.
- ctest, ours: `verify_ecap_test` (needs STRATA_BUILD_CONVERSATION_TESTS), `rdna_mmvq_parity`, `rdna_gr_parity*` (after rewrite).
  A skip (77) or "Not Run" is not a pass (T-990, T-1000). The box never ran the rdna parity ctests up to T-990.
- ctest, upstream names found in the v0.2.23 cmake (whether each registers in a HIP build is NOT verified): `pool_determinism`,
  `pool_determinism_dep_off`, `pool_tasks_test`, `verify_parity`, `verify_batch_parity`, `spec_verify_parity`, `gr_parity`,
  `router_top10_parity`, `native_moe_gated_test`, `native_mmvq_multi`, `mmvq_multi_parity`.
- No parity test exists for ROUTE_PUBLISH, COMBINE_CPU or WAIT_FUSE (neither ours nor an upstream one found by name):
  on/off A/B per switch plus the token-forcing gate. Text identity is not an exactness judge on this model (T-990).
- Parity tools on `origin/port/rdna3-decode`: `tools/pancake/quality_gate.py` (T-828 settings, set-v2, `--near-tie`;
  `STRATA_FOLLOW` is still read in v0.2.23 `generate.cpp`), stock scored twice; `tools/pancake/task_gate.py` with
  `bench/tasks/default.json` for ECAP; `abtest.py` for speed. Baseline must be plain v0.2.23 with its gfx11 defaults,
  with a second reference `STRATA_GFX11_DEFAULTS=0` to attribute differences. Gate one change group at a time (T-1032 is unattributed).

## 7. Top risks
1. T-1032 REJECT, unattributed; no "exact" arm is verified.
2. New gfx11 defaults: old gains and preset interactions are invalid until re-measured; `updated-exact` needs redefining.
3. Silent auto-merge defects (duplicate Q6K dispatch, duplicate stub symbols, leftover `pool.hpp` / `hc_r8` hunks, missing `dev_hits` gates).
4. STRATA_HC_REQ8 may not load the IQ2_XS pack, or may differ in numerics from our GR_RDNA_Q8.
5. `verify.cpp` grew by about 700 lines upstream (device hits, megakernel, head bitplane, L2 prefetch); our four verify
   changes need semantic review, not only conflict resolution. ECAP is untested with these paths.

Not compared: kernel inner loops of Q6K; our `rdna_gr.cu` body; expert-profile loader; CMake option semantics; upstream
`native_moe.cu` +6 lines; `server.py` / web changes beyond conflict hunks; upstream switches in the preset outside these 33 commits.
