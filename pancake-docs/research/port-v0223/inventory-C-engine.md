# Inventory C: engine hot path, KEPT changes only, port onto upstream v0.2.23

Date 2026-11-27. Read-only inventory (no build, no GPU, no checkout). Repo `/home/dan/clone-of-d/src/Strata`.

| ref | commit | note |
|---|---|---|
| `origin/port/rdna3-decode` | `1b7b6b777` | our work line, old layout `src/`, `include/` |
| merge base | `146df3c46` | = upstream v0.2.12 |
| `v0.2.23` | tag `3cc9d598d`, commit `4560d0379` | target, layout `engine/src`, `engine/include` |
| `origin/updated-strata` | `36c907c6e` | v0.2.16 snapshot `c0030eaf8` + hand ports (the "updated" arm of specs 220 / 222) |
| `origin/updated-strata-v0.2.17` | `dc4312973` | v0.2.17 snapshot `62d124e6e` + the same ports (T-1007); **best base for this port** |

Area: diffs under `src/core`, `src/program`, `src/spec`, `src/ngram`, `src/plan`, `src/split` and their
`include/strata/{core,program,spec,ngram,plan,split}` headers, plus `src/core/conversation_disk_env.def`. Kernels, prefill
and poly are other inventories (cross-area dependencies are named).

Scope (owner order relayed by the coordinator): port ONLY what we KEPT: switched on in the daily preset
`configs/pancake/flashnext-iq2_xs-fast-hip.json` (port branch) or the kept updated-arm configs
(`configs/pancake/flashnext-iq2_xs-updated-hip.json` and the turbo draft on `origin/updated-strata`, specs 220 / 222),
minus anything later removed (T-1020: `--lookup-max-t`, `--adapt-every`, `STRATA_PIN_BY_NEED` out of the default), or marked
ADOPTED / KEEP in `TEST_LEDGER.md` / `MOD_PLAN.md` and not reverted; plus the fixes and plumbing they need.

Method: object-level git only (`show`, `diff`, `grep`, `ls-tree`, `log`, `rev-parse`, `merge-base`). Patch fit was checked
with `git apply --cached --check` (and `--3way` for five small commits) against v0.2.23 read into a throwaway index file in
the session scratchpad (`GIT_INDEX_FILE`); the repo index, working tree and refs were not touched (the 3-way checks left a
few loose blob objects in `.git/objects`). "compared" below = I read our code AND the v0.2.23 code for that item.

## 0. Headlines

1. **Layout is a pure prefix move in this area.** Every base file maps 1:1: `src/X` -> `engine/src/X`,
   `include/strata/X` -> `engine/include/strata/X`. Upstream split or moved none of the base files of
   core / program / spec / ngram / plan / split. The only path collisions of our NEW files are
   `include/strata/core/gpu_pause_time.hpp` and `include/strata/core/stream_watch.hpp`: upstream adopted them (22 / 7 line
   diffs) -> upstream has them. Upstream also keeps SYCL copies (`engine/sycl/src/core/verify.cpp`, `.../generate.cpp`,
   `.../expert_source.cpp`, `.../mtp.cpp`); the HIP port does not need to touch them.
2. **The kept set is small.** Our area diff is 244 files, +39,054 / -514 lines; the kept part is about 12 items, roughly
   3.5k lines, of which 2.9k is the grammar engine (mostly new files). In `src/core/conversation_disk_env.def`, 476 of the
   1,326 `STRATA_*` names are ours; 22 belong to kept items, about 447 are excluded.
3. **A tested port already exists.** `origin/updated-strata-v0.2.17` commits `b286e49b6` (ROUTE_PUBLISH), `7da571955`
   (COMBINE_CPU), `07220776c` (WAIT_FUSE), `4e28deea6` (VERIFY_ECAP + MIN_ROWS), `ed5129de2` (GR_RDNA family plumbing).
   Their core / program hunks (`engine/include/strata/core/{expert_source,verify,verify_ecap,weights}.hpp`,
   `engine/src/core/{expert_source,native_dense,verify,verify_ecap_test}.cpp`, `engine/src/program/generate.cpp`) apply to
   v0.2.23 with line offsets only (largest +294 lines in verify.cpp), except ONE textual conflict: `GpuPlanSink` in
   `engine/include/strata/core/expert_source.hpp` (upstream added `hit_out_dev`, `device_hits_only`; add the two `ecap` fields).
4. **Kept items that are NOT in that port** (take them from the port branch): GPU router lookahead on by default
   (T-189 / T-192), `ADAPT_PERSIST` (MOD_PLAN section 3), the verify-window PCIe skip at `--pcie-frac 0`, grammar-constrained
   decoding (`--grammar on`, T-315) with its ECAP coupling, `PREFILL_EQUAL_TAIL` (D13 trial), `PIN_PARK_TOKENS` and
   `PSI_GUARD` (default-on, unmeasured), and three fixes (PLE reader close, arena THP threshold, ConversationCache::put).
   None of these was in the "updated" arm, so the T-991 / T-1030 speed numbers do not include them.
5. **ECAP is inert in today's default preset.** `STRATA_VERIFY_ECAP_MIN_ROWS=9` acts only in windows of 9+ rows. T-1020 took
   `--lookup-max-t 12` out of the default; without it the lookup windows are "every size up to `--spec`"
   (`lookup_size_mask`, port `src/program/generate.cpp:1439`, v0.2.23 `engine/src/program/generate.cpp:1510`), and v0.2.23's
   `default_lookup_max_t` (`engine/include/strata/core/lookup_default.hpp:23`) returns 0 on the 16-row HIP build. With
   `--spec 4` no window reaches 9 rows, so ECAP acts only in the turbo draft (which keeps `--lookup-max-t 12`). Inferred from
   code, not measured; box check: the serve line `STRATA_VERIFY_ECAP: N draft-only CPU experts skipped` in a default-preset log.
6. **Upstream moved the gfx1100 baseline.** `engine/include/strata/core/gfx11_extra.hpp` now sets on discrete RDNA3 by
   default (exact set) `EXPDEC`, `QFUSE`, `HEAD_MIX_MULTI`, `ATTN_MERGE_V2` (a turbo-draft flag), `LFUSE`, `EXPERT_V2`,
   `GDN_SPLIT`, `Q8_PACKED`, ... and (matrix-core set) `HIP_WMMA`, `PA_FAST`, `SELECT_WMMA`, `PF_GEMM`, `HC_UPMIX`,
   `PF_FUSED`, `PF_F16=2`, `HIP_FAST_DEC` (which turns on upstream's own `GR_RDNA` and `RDNA_Q6K`), a 32768-token chunk
   ceiling and the CPU prefill share. An explicit preset value still wins. Our kept decode paths (COMBINE_CPU, WAIT_FUSE,
   ROUTE_PUBLISH, ECAP) were never measured next to these defaults: re-measure after the port. New upstream verify switches
   (`MEGAKERNEL`, `VERIFY_DEVICE_HITS`, `ROUTE_WIN`, `ROUTE_TAIL_RENORM`, `L2_PF`, ...) are all opt-in on HIP.
7. **Quality is open.** T-1032 (2026-11-27): `updated`, `updated-exact` and `updated-turbo` all REJECT against stock v0.2.16
   on both rules; attribution open. Data conflict: the `.def` classes `STRATA_GR_INJ_UP` / `STRATA_GR_FUSED` as Speed
   (bitwise), while T-1029 / T-1032 count them in the lossy G2 group. The port must keep every lossy switch default-off.

## 1. Kept items in this area

Paths: "port" = `origin/port/rdna3-decode:<path>`, "v0.2.23" = `v0.2.23:engine/<path>`. Effort S < 1 day, M 1-3 days,
L > 3 days (port + host tests, no measurement).

### Decode window / verify

| # | item | switch / arg (preset) | evidence | exact? | our files (port) | v0.2.23 location | upstream equivalent | verdict | compared | cache / state risk | effort | depends on |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K1 | ECAP: cap the CPU experts only draft rows need | `STRATA_VERIFY_ECAP=0`, `STRATA_VERIFY_ECAP_MIN_ROWS=9` (fast-hip, updated arm) | T-588 speed, T-589 token-forcing PASS, T-591 tool-call PASS, D1 | LOSSY | `include/strata/core/verify_ecap.hpp` (157 lines; its scalar path equals the 76-line v0.2.17 header, the rest is ECAP v2 `_ROWS` / `_MINP` / `_MAX_ROWS`, never adopted), `src/core/verify.{hpp,cpp}` (init parse, `run()` MIN_ROWS gate, `sink_.ecap` per token group, batch path off), `src/core/expert_source.{hpp,cpp}` (`GpuPlanSink::ecap/ecap_first`, `ExpertDispatch::ecap_entries/ecap_experts`, drop block after the tail skip, kind -2 rows), `src/program/generate.cpp` (`set_ecap_window` in the serve and generate loops, cumulative log), `src/core/verify_ecap_test.cpp` | same paths under `engine/` | none (no `ecap` in v0.2.23) | PORT from `4e28deea6` | yes (port branch, v0.2.17 port, v0.2.23 dispatch at `engine/src/core/expert_source.cpp:5563-5600` and verify contexts, apply check) | accepted draft rows commit K/V and GDN state computed without the dropped experts, and parks carry it; default off keeps the exact path. Add guards for two new upstream paths: `STRATA_VERIFY_DEVICE_HITS` (`device_hits_only`: the host only marks `kind[]`) and `STRATA_ROUTE_TAIL_RENORM` (would renormalise the kind -2 rows; ECAP was tested without renormalisation) | S | K7 coupling; `--lookup-max-t` >= 9 to act (headline 5) |
| K2 | ROUTE_PUBLISH: router top-10 + doorbell publish in one launch | `STRATA_ROUTE_PUBLISH=1` | T-009, T-378 ADOPTED | exact (parity) | `src/core/verify.cpp` router step (`rpub`, `doorbell_publish_res` skipped) | `engine/src/core/verify.cpp` record_window router section | none (`native_router_top10_publish_res` absent) | PORT from `b286e49b6` | yes | low; stays off under `ROUTE_PRIOR`, device plan, remote helpers, always-publish, `DOORBELL_STORE` | S (core side) | kernels: `native_router.cu/.hpp` |
| K3 | COMBINE_CPU: fused CPU-row combine with the shared gate in the router launch | `STRATA_COMBINE_CPU=1` | T-009, T-378 | exact | `src/core/verify.cpp` (`cfuse_on`, `w_sgi`, combine call) | same | none (`native_moe_combine_multi_cpu` absent) | PORT from `7da571955` | yes | low; mutually exclusive with upstream `LFUSE` (needs `ar_on()`; cfuse needs `!ar_on()`), and `LFUSE` is now a gfx11 default: re-check `w_sgi` / `sg_gated_` logic | S-M | kernels: `native_moe.cu`, `native_bf16.cu` |
| K4 | WAIT_FUSE: plan wait + copy in one launch, CPU-share wait inside the combine | `STRATA_WAIT_FUSE=1` | T-009 (the "fuse-wait slow mode" closed in T-077 is a different path) | exact | `src/core/verify.cpp` (`wait_flag_copy_i32` branch, combine waits) | same | none | PORT from `07220776c` | yes | medium: a system-scope acquire spin; a wrong port hangs or reads stale CPU rows | S | K3; kernels `verify_kernels.cu` |
| K5 | GR_RDNA_Q8: int8 + fp16-scale HC down / up copies, BF16 copies off the card | `STRATA_GR_RDNA_Q8=1` (+ kernel-side `GR_RDNA=1`, `GR_RDNA_A8=1`, `GR_INJ_UP=1`, `GR_FUSED=1`) | T-009, T-378; lossy list MOD_PLAN section 3 | LOSSY (Q8, A8) | `src/core/native_dense.cpp` (`gr_rdna_q8_env`, `weight_bytes_for` pricing, `load` builds the copies, `hc_bf16_view` dequant), `include/strata/core/weights.hpp` (`WeightRef::hc_r8`), `src/core/verify.cpp` (`a.r8_down/r8_up`), `src/program/generate.cpp` (skip the BF16 `blk.N.hc_{attn,ffn}_{down,up}.weight`); the port branch's `src/core/layer.cpp` dequant is not needed: v0.2.23 `block_layer_pre` reads through `hc_bf16_view` (`engine/src/core/layer.cpp:1562-1590`) | same + kernels `engine/src/kernels/cuda/rdna_gr.cu` | partial: v0.2.23 `rdna_gr.cu` has `GR_RDNA`, `GR_FUSED`, `HIP_FAST_DEC`, but no Q8 / A8 / INJ_UP, no `hc_r8`, no `rdna_r8_to_bf16` / `rdna_r8_scratch_init` | PORT-WITH-REWORK (core hunks of `ed5129de2` apply; the kernel API must be added to upstream's `rdna_gr.cu`) | core side yes; kernel side no | lossy weights; any HC reader that bypasses `hc_bf16_view` would read a null BF16 pointer: list them in v0.2.23 (prefill, MTP, megakernel) | M | kernels agent (`rdna_gr.cu`, `fused_gr.hpp` GrArgs r8 fields); prefill agent (4-line `prefill.cpp` hunk) |
| K6 | GPU router lookahead on by default | `STRATA_LOOKAHEAD_GPU` (unset = on, `=0` CPU thread) | T-189 exact, T-192 ADOPTED (+10%, RTX 3060, mmap tier; not re-measured on the 7900 XT); MOD_PLAN section 3 | exact (same picks) | `src/core/verify.{hpp,cpp}` (`set_lookahead_out`, `la_logits_` / `la_w_`, next-layer router after the publish), `src/core/expert_source.{hpp,cpp}` (`RouterLookahead::set_gpu_table`), `src/program/generate.cpp` (mapped table, default on) | `RouterLookahead` at `engine/include/strata/core/expert_source.hpp:332` | none | PORT from `7ba03d6fe` + `72fb84a3b` (3-way conflicts in `expert_source.hpp`, `verify.cpp`, `generate.cpp`) | yes | low (prefetch input only); mapped host table lifetime | M | none; not in the updated arm |
| K8 | verify-window PCIe skip at `--pcie-frac 0` | `STRATA_PCIE_OFF` (unset = on with `--pcie-frac 0`, one GPU, no split / peer) | `--pcie-frac 0` in every kept preset (T-197, T-268); code `89da64b93` ("restore", from Strata-rdna3) | exact | `src/core/verify.{hpp,cpp}` (`pcie_off_`: no flag-B wait, no empty PCIe grouped launch), `src/program/generate.cpp` | v0.2.23 has `set_no_pcie_share` (`engine/include/strata/core/verify.hpp:438`) but uses it only in `device_hits_active()`; record_window still launches the PCIe groups (`engine/src/core/verify.cpp:2895`) | partial | PORT-WITH-REWORK: reuse `no_pcie_share_`; never skip when the PCIe groups can be non-empty (v0.2.23 puts `STRATA_ADAPT_FETCH` admissions in `start2` = the PCIe grouped path; also PcieAuto and the PCIe balance model) | yes | HIGH if the condition is wrong: missing expert rows or a hang | S-M | none; not in the updated arm |

### Expert tier / serve loop / conversation cache

| # | item | switch | evidence | exact? | our files | v0.2.23 | upstream equivalent | verdict | compared | risk | effort | deps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K9 | persistent adaptive-tier worker (one `JobThread` instead of a `std::thread` per window) | `STRATA_ADAPT_PERSIST` (unset = on) | MOD_PLAN section 3 "default on" (item 75); no T-id found | exact | `src/program/generate.cpp` serve loop | v0.2.23 still spawns `std::thread adapt_thr` | none | PORT from `8780d9e2b` (conflict) | yes | medium: the posted lambda captures loop locals by reference; every exit path must `adapt_join()` | S | none |
| K11 | long pinned branch parks | `STRATA_PIN_PARK_TOKENS` (default 2048) | MOD_PLAN 90 + section 7 "Default-on" list; no A/B | exact (cache policy) | `src/program/generate.cpp` `pin_sibling` rule | `engine/src/program/generate.cpp:19685` (rule without the length cap) | no | PORT from `9ca057669` (3-way clean), optional | yes | more RAM parked; no bit change | S | none |
| K12 | PSI memory-pressure guard (arena reader pause, park skip) | `STRATA_PSI_GUARD` (unset = on) + `_PAUSE_PCT`, `_RESUME_PCT`, `_MAX_PAUSE_MS`, `_PARK_PCT` | "Default-on" list only; no T-id | exact | `include/strata/platform/mem_pressure.hpp`, `src/platform/mem_pressure.cpp` (platform area), hooks in `src/program/generate.cpp`, `src/core/expert_source.cpp` (4 lines), `src/core/pinned.cu` (3 lines) | none (no PSI code in v0.2.23) | no | PORT, optional, last wave | grep only | none on bits; pauses loads | M | platform owner |

### Server-visible features in the engine

| # | item | switch / arg | evidence | exact? | our files | v0.2.23 | upstream equivalent | verdict | compared | risk | effort | deps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K7 | grammar-constrained decoding inside speculative decoding (basalt port; GBNF engine and schema builder credited to llama.cpp, MIT) | `--grammar on` (fast-hip), request key `grammar=<JSON>` | T-315 ADOPTED; MOD_PLAN section 3 "server"; not in the updated arm (v0.2.16 lacks it) | exact unless a grammar is active | new `src/program/grammar/{grammar.cpp,guard.cpp,schema.cpp,json_value.hpp}`, `include/strata/program/grammar/{grammar,guard,schema}.hpp`, `tests/program/grammar{,_guard,_schema}_test.cpp`; `Verifier::resample_row` (`verify.hpp` +6, `verify.cpp` +22); `src/program/generate.cpp` (+71: option, request key, per-window guard) and the ECAP coupling `set_ecap_window(... && !(gguard && gguard->enforcing()))` | new files under `engine/src/program/grammar`, `engine/include/strata/program/grammar` | none (no grammar in the v0.2.23 engine or `terminal/serve/server.py`) | PORT (`3d3eef53e` + the guard line of `2d44d31ec`) | partly: new files and tests apply cleanly to v0.2.23; the `verify.cpp` and `generate.cpp` hunks do not apply (rework) | `resample_row` redraws one row and ends the window: the commit length must match what the cache parks | L | server agent (`grammar.py`, `server.py` request plumbing); build (CMake sources and tests); K1 coupling: the T-591 tool-call gate ran with ECAP off while the grammar enforces |
| K10 | even out a staged short last prompt chunk | `STRATA_PREFILL_EQUAL_TAIL=1` (+ `_MIN`, `_MAX`) | D13 TRIAL (owner: kept although under the 2% bar, for >= 100K prompts); in fast-hip, NOT in the updated arm | lossy class (chunk geometry, rounding) | `include/strata/program/prefill_plan.hpp` (`equal_tail_*`), `src/program/generate.cpp` | `engine/include/strata/program/prefill_plan.hpp` exists with other content (#2824 host-priced chunk model); upstream `equal_cut` already makes equal chunks including sub-floor tails by default in builds without MMQ (`engine/src/program/generate.cpp:11183-11197`) | partial | PORT-WITH-REWORK, last wave (merge into upstream `equal_cut` / `prefill_plan`) | yes | rounding change (KeyIfSet class) | M | prefill agent (`equal_cut`) |

### Fixes on kept paths

| # | fix | why it matters to the kept preset | v0.2.23 state | verdict | compared | effort |
|---|---|---|---|---|---|---|
| F1 | `PleReader::close()` resets `max_inflight` (`62a58f709`, basalt `edd09ff3f`): a failed re-open cannot hang | the PLE reader serves `--ple-gguf` in every kept preset | missing (`engine/src/ngram/ple_reader.cpp:392`) | PORT (applies cleanly) | yes | S |
| F2 | arena THP only when free 2 MiB blocks hold the whole arena + 2 GiB (`a595222ca`; systemd-oomd killed the engine while loading the 33 GiB arena) | the box's arena load | still `free_huge_bytes() < bytes / 2` (`engine/src/core/pinned.cu:535`) | PORT (3-way clean) | yes | S |
| F3 | `ConversationCache::put` publishes as one transaction (bug 5.9 of `dc71ea26f`; idea of upstream PR #5530) | `--conversation-cache-mib 2048` is kept (T-183) | plain `put` still pushes `entries_` then `serials_` (`engine/include/strata/core/conversation_cache.hpp:638-639`); only `put_exchanged` is transactional | PORT | yes | S |
| F4 | #4677 stop bound on every backend (`7529df364`) | serve | `serve_stop_bound_on` default on everywhere | UPSTREAM-HAS-EQUIVALENT | yes | - |
| F5 | `--mtp-q4` IQ4_XS head overrun (`d251be8f5`) | not on the preset (`--mtp-q4` dropped, T-143) | fixed another way (#5841, `engine/src/core/mtp.cpp:945`) | UPSTREAM-HAS-EQUIVALENT | yes | - |
| F6 | #5327 arena shortfall served by the file cache (`925d007a8`, `657c1f1a4`) | load on a full host | `arena_shortfall_served_by_file_cache` (`engine/include/strata/core/ple_residency.hpp:76-95`) | UPSTREAM-HAS-EQUIVALENT | yes | - |
| F7 | stall report headers `gpu_pause_time.hpp`, `stream_watch.hpp` (`f70e3dcd2`, `65da6516f`) | diagnostics | same paths upstream, small diffs | UPSTREAM-HAS-EQUIVALENT | yes | - |
| F8 | bugs 5.6 / 5.7 (pipelined read reserve, stage baselines) | pipelined / multi-stage path only, not the one-GPU preset | - | EXCLUDE | no | - |

### Upstream already has it, or it is not engine code

- `STRATA_POOL_FUSE_PHASES` (T-224; `src/kernels/cpu/pool.cpp`, kernels area): UPSTREAM-HAS-EQUIVALENT, `STRATA_POOL_DEP`
  on by default since v0.2.17 ("a native layer call as ONE batch (mode 7)", `engine/src/kernels/cpu/pool.cpp:922`), as the
  v0.2.17 port concluded. Compared only on the comments and the switch read.
- `STRATA_MTP_MULTI_COPY` default path (D7, T-680): the switch exists at the merge base: upstream.
- Every CLI argument of the kept presets except `--grammar` is upstream (`--expert-profile`, `--expert-cache`,
  `--prefill`, `--spec`, `--spec-min-p`, `--kv`, `--kv-resident`, `--max-context`, `--mtp-draft-vocab`, `--adapt-swaps`,
  `--adapt-every`, `--pool-affinity`, `--pcie-frac`, `--conversation-cache-mib`, `--conversation-cache-min-tokens`,
  `--lookup-max-t`): configuration only. The 16-row windows and `--lookup-max-t` are upstream (`9d3c8c366`, `03627326d`).
- Preset env switches present at the merge base are upstream (configuration only): `ROUTE_TAIL_SKIP`, `EXPDEC`,
  `EXPDEC_DOWN`, `EXCHANGE_ROTATE`, `ATTN_DAILY`, `PROMPT_ATTN_IMMA`, `KV_PREFETCH`, `PF_GROUP_SCRATCH`, `PF_HC_REGION`,
  `HC_Q8`, `PREFILL_CPU_SHARE(_MAX)`, `HIP_WMMA`, `SELECT_WMMA`, `SH_STREAM`, `PREFILL_AUTO_MAX`, `QFUSE`, `VERIFY_QDEDUP`,
  `PF_FUSED`, `STAGER_RING`, `GDN_*`, `PF_GEMM`, `PF_PAD`, `HC_UPMIX`, `PF_HCDOWN`, `FUSE_CONVAB`, `HEAD_MIX_MULTI`,
  `PA_FAST`, `PF_F16`, `PREFILL_RING`, `KV_HOST_DMA`, `ADAPT_OVERLAP`, `QSA_ROWS`, `HIPBLASLT_TUNING`, `NO_MULTI_GR`,
  `ATTN_MERGE_V2`, `ROUTE_PRIOR`, `PIN_BY_NEED`. The flag-screen KEEP flags (T-1011, T-1027: `MTP_TOP2`, `HEAD_MIX_MULTI`,
  `EMB_REUSE_ACCOUNT`, `ATTN_V3`, ...) also exist in v0.2.16 and v0.2.23.
- Kernel-only kept switches (other inventory): `RDNA_MMVQ_WAVE=3`, `RDNA_Q6K`, `GR_RDNA`, `GR_RDNA_A8`, `GR_INJ_UP`,
  `GR_FUSED`, the 9-16 column RDNA kernels (D6, T-081), head kernels (T-546, T-547), BF16 router 7 / 8 columns (T-557),
  sampler and `gdn_gate_kernel` fixes (T-573, T-576), hipBLASLt table (T-096).
- Not engine: `STRATA_AGENT_COUNTERS` (T-513, server log), `STRATA_ENGINE_NICE` (upstream `terminal/serve/server.py`),
  `data/expert-profile-pancake.bin` (T-194), `data/draft_vocab_en.bin`.

## 2. Exclude list (short; dropped, closed, inconclusive-and-off or never adopted)

Counts are our `STRATA_*` names in `src/core/conversation_disk_env.def` by family.

- Conversation cache / park / disk tier / session / checkpoints (39 names): the disk tier `--conversation-disk-dir`
  (OFF in the preset; disk-on arm OPEN, T-948) with `conversation_disk_tier.*` and the `.def`; `PARK_TRUNCATE` (T-587 no
  difference); `PARK_REWIND_MAX` (upstream v0.2.23 now has a default `rewind_skip`), `PARK_TTL_S`, `PARK_ASYNC`,
  `CKPT_ASYNC` / `CKPT_STRIDE` / `CKPT_MOVE_PARK`, `SESSION_STREAMED` / `_TWO_PASS` / `_KEEP_ROOT` (spec 145 inconclusive,
  T-926), `CONV_BUDGET`, `CONV_DISK_ONLY`, `CONV_DUAL_PARK`, `PSI_SHED`, and the six default-off fork fixes of
  `include/strata/program/fork_bugfix_rules.hpp` (LEADS Part H).
- Expert tier / adaptive cache / VMM / arena (77): `ADAPT_*` policies (T-221, T-237, T-395, T-451, T-452; specs 212-217
  T-951..T-959 not run), `ADAPT_KMISS`, `PROMO_CHUNK` (T-427), `TIER_*`, `VMM_ZERO_BACK` (failed on gfx1100, T-950),
  `HIP_VRAM_ELASTIC`, `REFILL_ASYNC`, `ARENA_WARM` (T-196), `EXPERT_ENTROPY_TIER` (closed, T-901), the O_DIRECT GGUF loader
  (startup only, closed by code read in MOD_PLAN section 7), `CALIBRATE`.
- Drafting / spec / MTP / lookup (67; all of `src/spec`): DISCO (T-455), `SUFFIX_INDEX` (closed, T-962), bandit (T-266),
  `MTP_EAGER` (T-136, T-145, T-159), `DRAFT_*`, `SPEC_*`, token recycling / SSD-lite / Hydra / SpecReason (T-626),
  trained lookahead predictors (T-394, T-401), ECAP v2 `_ROWS` / `_MINP` / `_MAX_ROWS` and `WINDOW_POLICY` (never adopted).
- Routing stand-ins / lossy routing (75): stand-in and route-budget family REJECT (T-961), `ROUTE_PRIOR` turbo retired
  (T-245, T-294 / T-295, T-387), `ROUTE_PRIOR_AUTO` / `_RANGE` / `_DELTA` / `_DEPTH` / `_ERANK`, `OEA`, `BUDDY`, `MOBILE`,
  `SLICE_MISS`, `SHADOW_MISS`, `MISS_*`, `SER`, `TEAL` / `CPU_ACT_SPARSE`, `SUBFIT` (T-632), `FRAGILE_RECHECK`,
  `HEAD_SHORTLIST`, `VERIFY_DEFER_CPU` (D3 stays OFF, T-802; still set, with `ROUTE_PRIOR=0.5`, in
  `configs/pancake/flashnext-q2_0-turbo-hip-adopted.json`, a Q2_0 opt-in preset: confirm the exclusion).
- CPU pool (28): pre-sums (T-241..T-244), pool pre-read (T-239), `ACTQ_SKIP` (T-255), micro bundle, `CPU_R4`, `POOL_DAG`.
- Other (190, mostly kernel / prefill / q36 / diagnostics): `ROUTE_FAST` (T-068), `ROUTER_FUSE`, `KV_RING_ADAPT` (T-291),
  `switch_report` / `ENV_DUMP` / window-trace / think-probe diagnostics, the linear dispatch loops and getenv hoists in
  `expert_source.cpp` (exact clean-ups, unmeasured: optional, not ported by default).
- Removed from the default by T-1020 (both upstream switches anyway): `STRATA_PIN_BY_NEED`, `--adapt-every 1`.

## 3. `src/core/conversation_disk_env.def`: every switch classified

The table feeds only the disk tier's key (`src/core/conversation_disk_tier.cpp`), so the file itself is EXCLUDED with the
disk tier. Contents: 1,326 names: Key 26, KeyIfSet 188, Unsure 107, InConfig 2, Speed 700, Inert 303. Origin: 850 exist at
the merge base (upstream), 476 are ours. 815 of the 1,326 exist in v0.2.23; 42 upstream names of the base are gone from
v0.2.23; v0.2.23 holds about 2,287 distinct `STRATA_*` tokens (engine, terminal, app, tools), so a regenerated table would
need hundreds of new rows.

| class for the port | names |
|---|---|
| KEPT, ours (22) | `VERIFY_ECAP`, `VERIFY_ECAP_MIN_ROWS` (KeyIfSet); `COMBINE_CPU`, `WAIT_FUSE`, `ROUTE_PUBLISH` (Speed); `GR_RDNA_Q8`, `GR_RDNA_A8` (Key); `GR_INJ_UP`, `GR_FUSED` (Speed, conflicts with T-1029); `GR_RDNA` (KeyIfSet); `RDNA_Q6K`, `RDNA_MMVQ_WAVE` (Speed, kernels); `POOL_FUSE_PHASES` (Speed, upstream has `POOL_DEP`); `PREFILL_EQUAL_TAIL`, `_MIN`, `_MAX` (KeyIfSet); `LOOKAHEAD_GPU`, `PCIE_OFF`, `ADAPT_PERSIST`, `PIN_PARK_TOKENS` (Speed); `PSI_GUARD`, `PSI_PAUSE_PCT`, `PSI_RESUME_PCT`, `PSI_MAX_PAUSE_MS`, `PSI_PARK_PCT` (Inert) |
| ours, now upstream (7) | `ARENA_FILE_CACHE`, `EXPERTS_SEQ_READAHEAD`, `GR_FUSED`, `GR_RDNA`, `RDNA_KQ_ALL`, `RDNA_Q6K`, `STOP_LAYERS` |
| upstream (850) | configuration only; nothing to port |
| ours, excluded (about 447) | with their features, section 2 |

Cache-safety without the disk tier: the RAM conversation cache lives in one process with one environment, so a lossy
switch cannot leak into an exact run. Client SAVE / RESTORE files use upstream's session identity (model + config
fingerprint, no environment switches), so a file saved under ECAP or `GR_RDNA_Q8` restores into an exact engine without a
warning, the same as upstream today with its own lossy switches. If the disk tier is ever ported, regenerate the table
against v0.2.23 (its test fails on any unclassified name).

## 4. Porting waves and file ownership

Files that force serial work (one owner each, fixed order):
- `engine/src/program/generate.cpp` (25,627 lines): K1, K5, K6, K7, K8, K9, K10, K11, K12 all hook here.
- `engine/src/core/verify.cpp` (6,187) + `engine/include/strata/core/verify.hpp` (813): K1-K8.
- `engine/src/core/expert_source.cpp` (7,396) + `engine/include/strata/core/expert_source.hpp` (1,470): K1, K6, K12.

| wave | owner | files (exclusive) | items | notes |
|---|---|---|---|---|
| 1 (parallel) | A | `engine/src/ngram/ple_reader.cpp`, `engine/src/core/pinned.cu`, `engine/include/strata/core/conversation_cache.hpp` | F1, F2, F3 | all S |
| 1 | B | new `engine/include/strata/core/verify_ecap.hpp`, new `engine/src/core/verify_ecap_test.cpp` | K1 pure rule | from `4e28deea6` |
| 1 | C | `engine/include/strata/core/weights.hpp`, `engine/src/core/native_dense.cpp` | K5 core side | waits for the kernels agent's `rdna_r8_to_bf16` / `rdna_r8_scratch_init` |
| 1 | D | new `engine/src/program/grammar/*`, `engine/include/strata/program/grammar/*`, `engine/tests/program/grammar*_test.cpp` | K7 pure part | applies cleanly |
| 2 (serial) | E | `verify.hpp`, `verify.cpp` | K2 -> K3 -> K4 -> K5 args -> K1 -> K8 (rework) -> K6 -> K7 `resample_row` | v0.2.17 commits first (offsets only), then port-branch pieces |
| 2 (lockstep with E) | F | `expert_source.hpp` (first: `GpuPlanSink` fields that verify.cpp uses), `expert_source.cpp` | K1 dispatch block, K6 `set_gpu_table` | the only textual conflict of the v0.2.17 set is here |
| 3 (serial) | G | `generate.cpp` | K5 skip set -> K1 window + log (with the grammar coupling) -> K8 -> K6 setup / default -> K7 option, key, guard -> K9 -> K11 | after waves 1-2 (uses their APIs) |
| 4 (last, owner decision) | G + platform + prefill | `prefill_plan.hpp`, `generate.cpp`, `mem_pressure.*`, `expert_source.cpp`, `pinned.cu` | K10 (D13 trial), K12, optional exact clean-ups | rework against upstream `equal_cut` |

Cross-area: kernels (`native_router.cu`, `native_moe.cu`, `native_bf16.cu`, `verify_kernels.cu`, `rdna_gr.cu`,
`fused_gr.hpp` GrArgs, `native_mmvq.cu` for `MMVQ_WAVE`); prefill (`prefill.cpp` GR_RDNA_Q8 hunk, `equal_cut`); server
(`terminal/serve` grammar plumbing, `AGENT_COUNTERS`); build (CMake: grammar sources, `verify_ecap_test`, grammar tests).

## 5. Open points for the coordinator

1. ECAP needs 9+-row windows: with `--lookup-max-t` out of the default it acts only in the turbo draft (headline 5).
2. T-1032 REJECT: keep every lossy switch default-off; the exact arm must also unset `GR_RDNA_A8` / `GR_RDNA_Q8` and decide
   `GR_INJ_UP` / `GR_FUSED` (the `.def` says bitwise, T-1029 says lossy).
3. K6, K8, K9 (and K11, K12) were default-on on the port branch but absent from the updated arm: they need their own A/B
   on v0.2.23 before anyone credits a speed number to them.
4. `configs/pancake/flashnext-q2_0-turbo-hip-adopted.json` still sets `VERIFY_DEFER_CPU=1` and `ROUTE_PRIOR=0.5`;
   excluded here (D3 OFF, turbo retired).
5. Re-measure the kept decode switches against the new upstream gfx11 defaults (headline 6).
