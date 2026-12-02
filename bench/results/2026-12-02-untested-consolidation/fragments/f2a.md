# Fragment F2a: first half (items 1-66) of the 131 blocked wiring patches of group F

Branch `dev-port-f2a` off `origin/dev-port-f` (023e62e4f). Patches: `bench/results/2026-12-02-untested-consolidation/f-blocked-patches/<sha>.patch`, sorted
alphabetically, items 1-66 (033055faf .. 82687a7bd). Method: per patch the switch(es) were identified, the verdict was re-read in TEST_LEDGER.md (dev, a superset of
every tag's ledger) and in the fragments b, c, e, g of the other groups. Non-positive (DROP/WORSE/BAD/flat after a confirm/inside noise) = not ported, listed here with the
ledger id. Positive or untested = hand-ported onto the v0.2.23 sources (default off). `src/core/conversation_disk_env.def` does not exist on v0.2.23 (the env
classification table was replaced by terminal/data/settings-register.json), so every .def hunk became a settings-register entry (engine-read names only) + docs/SETTINGS.md.

Wiring mapped by hand: `serve/*` -> `terminal/serve/*`, `src/program/generate.cpp` -> `engine/src/program/generate.cpp` (26.3k lines, the old hunks sat at 17k-20k and do not apply),
`src/core/expert_source.cpp` -> `engine/src/core/expert_source.cpp`, `src/prefill/prefill.cpp` -> `engine/src/prefill/prefill.cpp`.

Caller-requested serve test fixes (the two test files belong to patches of the second half, F2b: f63e1bcbb and 961cc9815; the serve side was wired here, the engine side of
f63e1bcbb (fork_checkpoint_points in message_boundary.hpp + generate.cpp) is left to F2b): test_idle_sleep 4 pass (B74 sleep/wake in server.py + engine SLEEP/WAKE lines, commit 4b0c97042),
test_trailing_reminder 2 pass (STRATA_TRAILING_REMINDER, commit 4b0c97042), test_tool_snip 4 pass, test_conv_router 11 pass.

## Counts (66 patches)
- ported (fully or in part): 7
- excluded, non-positive (verdict + ledger id below): 47
- blocked with exact reason (impossible on v0.2.23 without a missing feature): 3 (PF_SWIGLU_Q8, MMQ_LINEAR: llama.cpp MMQ library gone; TURN_MARGINS: rumination meter absent; SHADOW_MISS_W sub-switch: skip_w publication absent)
- done by another group / already on dev: 5
- n/a (docs, preset housekeeping, fixes to code that is not on dev): 4

Stages (suggested, one per ported switch): s_untested_f2a_tool_snip, s_untested_f2a_rf_toplevel, s_untested_f2a_conv_route, s_untested_f2a_slots_max,
s_untested_f2a_expert_entropy, s_untested_f2a_shadow_miss, s_untested_f2a_prefill_timing_cs, plus (serve, caller-requested) s_untested_f_idle_sleep and s_untested_f_fork_point
(see fragment f.md); the serve-only ones are tests of pytest + a live run, the engine ones need the Linux box.

## Table
| # | patch sha | switch(es) | verdict / evidence (ledger on dev) | status | ported commit | suggested stage |
|---|---|---|---|---|---|---|
| 1 | 033055faf | STRATA_THINK_BRAKE | EXCLUDED: T-622 screen PROMOTE was the base slow window; T-901 confirm WORSE (edit -34.6% +-13.6, short -13.2% +-9.9) | excluded (WORSE) | - | - |
| 2 | 0437eaa19 | STRATA_MMVQ_SET (gfx1030 decode) | EXCLUDED: T-626 screen PROMOTE +4.4/+1.8 inside noise; T-901 confirm (n=3) NO DIFFERENCE | excluded (flat) | - | - |
| 3 | 06bbd7be6 | STRATA_DMA_COALESCE | EXCLUDED: T-612 screen PROMOTE -0.7/+0.8 (shared base lift); T-901 confirm no difference | excluded (flat) | - | - |
| 4 | 0cea445f3 | STRATA_PF_GG_DEFER | EXCLUDED: T-606/T-608 screen order effect; T-846 confirm no difference | excluded (flat) | - | - |
| 5 | 0d7230231 | STRATA_TOOL_SNIP (+_HEAD/_TAIL/_KEEP) | T-819 task gate PASS x4 (ceiling 100%, not discriminating): gain untested | PORTED (default off, unset = results as sent) | 2d6335e0f | s_untested_f2a_tool_snip |
| 6 | 0e0aacd32 | STRATA_RF_TOPLEVEL_SCHEMA | T-819 PASS (not discriminating); no gain measured | PORTED (normalize inside prepare_format, covers chat + responses routes) | 2d6335e0f | s_untested_f2a_rf_toplevel |
| 7 | 0edd0cdc4 | STRATA_DEVICE_ACCEPT | EXCLUDED: T-626 +0.2/+0.2; T-901 confirm no difference | excluded (flat) | - | - |
| 8 | 0ee5dd387 | STRATA_DQ_FAST / PF_LEAN_ISSUE / PF_COPY2 / EXPERT_SLOTS_MAX | DQ_FAST: kernels + launch already on dev (T-846 +12.0/+7.6 old tree, T-1199 inconclusive v0.2.23); PF_LEAN_ISSUE EXCLUDED (T-846 long1k -0.7% worse); PF_COPY2 EXCLUDED (T-606/T-846 no gain); EXPERT_SLOTS_MAX untested test knob | EXPERT_SLOTS_MAX PORTED; DQ_FAST already on dev; two excluded | 2d6335e0f | s_untested_f2a_slots_max |
| 9 | 1259de198 | STRATA_PF_SWIGLU_Q8, STRATA_PREFILL_SWIGLU_QUANT | untested (T-630 aborted before the arm ran) | BLOCKED: needs mmq::swiglu_quant in moe_mmq.cu + the strata_mmq library (llama.cpp MMQ left the tree in 0.2.16; v0.2.23 has only mmq_absent.cpp/moe_mmq_stub.cpp, no MMQ group path in prefill.cpp) | - | s_untested_f2a_swiglu_q8 (after a Strata-own fused swiglu+q8_1 prompt kernel exists) |
| 10 | 1bc12f51f | STRATA_SAMPLE_ASYNC | EXCLUDED: T-626 screen DROP -16.0/-7.4 | excluded (DROP) | - | - |
| 11 | 1f54435d9 | STRATA_TURN_MARGINS | T-819 PASS (not discriminating); untested for gain | BLOCKED: needs serve/rumination.py EntropyMeter + lp_entropy + its Service generate-loop wiring (item 34 / A20 "rumination_entropy"); none of it is on v0.2.23 and no group fragment ports it. Unit to assign: port rumination.py + wiring, then the 30-line margin patch applies | - | s_untested_f2a_turn_margins |
| 12 | 211074fd3 | STRATA_GDN_SPECLA | EXCLUDED: T-612 gdn-specla2 DROP -17.3/-6.9, specla4 PROMOTE then T-901 no difference | excluded (DROP/flat) | - | - |
| 13 | 224bc5541 | STRATA_SLICE_MISS (compile fix) | switch itself TESTED BAD T-628 (slice-miss +0.3/-5.6, DROP); not on dev | excluded (fix to excluded code) | - | - |
| 14 | 22a5970f2 | preset: VERIFY_ECAP=1, conversation cache 2048 MiB | owner adoption of a preset default on the old file flashnext-iq2_xs-fast-hip.json (not on dev); dev presets set ECAP=0 deliberately; a preset default is not default-off code | not ported (preset, superseded) | - | - |
| 15 | 22f68a8ee | STRATA_Q36_FA | TESTED-POSITIVE T-906 (+13.7% long32k) | DONE by group b/e/g (ba1e562d1) | ba1e562d1 (dev-port-b) | - |
| 16 | 2a952f8a5 | ExTV rewrite_supersede (conversation_cache.hpp, park_replay_sim) | EXCLUDED: commit text itself: "assessed on the real session: no effect, hazard shown" | excluded (no effect + hazard) | - | - |
| 17 | 2be197faa | STRATA_CKPT_MOVE_PARK, STRATA_PARK_ASYNC | EXCLUDED: T-617 ckpt-move-park -18.5/-0.8 DROP | excluded (DROP) | - | - |
| 18 | 2eeffed22 | retire iq2_xs presets (run-pancake.sh) | housekeeping | n/a: configs/pancake/retired already on dev | - | - |
| 19 | 310420af7 | STRATA_VRAM_CALIB | EXCLUDED: T-626 vram-calib DROP -18.7/-31.9 | excluded (DROP) | - | - |
| 20 | 3283035e5 | STRATA_MMVF_ROWS1 | EXCLUDED: T-612 DROP -24.6/+1.1 | excluded (DROP) | - | - |
| 21 | 32a041da5 | STRATA_LOOKAHEAD_SKIP_RES | EXCLUDED: T-617 -0.2/-0.1 identical text (not shown to act), screen DROP | excluded (flat) | - | - |
| 22 | 3344e0bfb | STRATA_DRAFT_SUFFIX_SKIP | EXCLUDED: T-626 DROP -15.6/-19.6 | excluded (DROP) | - | - |
| 23 | 35689b54a | STRATA_EXPDEC_V2 | EXCLUDED: T-612 DROP (edit -18.4) | excluded (DROP) | - | - |
| 24 | 38d8ab7d6 | STRATA_EXPDEC_NT | EXCLUDED: T-626 DROP -0.6/-1.8 | excluded (DROP) | - | - |
| 25 | 3a51bae4d | STRATA_DRAFT_SCALE | EXCLUDED: T-617 DROP -0.3/-6.0 | excluded (DROP) | - | - |
| 26 | 3a6e381f9 | STRATA_CPU_R4 | EXCLUDED: T-626 DROP -12.7/+0.7 | excluded (DROP) | - | - |
| 27 | 3b6bd53ea | STRATA_PREFILL_TIMING CPU-share line; nvfp4_local_pack slim (split shards) | diagnostic + tool, no gain claim, no result row | PORTED (timing line in prefill.cpp; slim shards in terminal/tools/nvfp4_local_pack.py, tests 11 pass) | 2d6335e0f | s_untested_f2a_prefill_timing_cs |
| 28 | 3d7aeb241 | STRATA_WAIT_COMBINE, STRATA_WAIT_FUSE_ROWS (+FUSE_HITS ...) | EXCLUDED: T-845 confirm no gain (wait-combine edit +0.4%); T-604 wait-fuse-rows alone DROP | excluded (flat/DROP) | - | - |
| 29 | 3db4897ca | STRATA_Q36_ATT_GROUPED, STRATA_Q36_SPEC_SAMPLE | TESTED-POSITIVE (ATT_GROUPED T-906 +4.8%) | DONE by groups b/c/e/g | ba1e562d1 (dev-port-b), group g | - |
| 30 | 429bc7f6e | STRATA_TUNE, STRATA_CONV_ROUTE (+_BATCH_AFTER) | untested (PR #5516); serve test_conv_router now 15 pass | PORTED (engine TUNE line in generate.cpp after the VRAM command; StrataEngine.tune, Service.tune, conv_route_decide, POST /v1/tune) | 2d6335e0f | s_untested_f2a_conv_route |
| 31 | 44e332f19 | STRATA_ENV_DUMP | diagnostic | DONE by group c (c0a57453c) | c0a57453c (dev-port-c) | - |
| 32 | 4517d7d33 | STRATA_ROUTE_TAIL_SKIP_LAYERS | EXCLUDED: T-622 order effect, T-901 confirm no difference | excluded (flat) | - | - |
| 33 | 458ae6084 | STRATA_ADAPT_COPY2 / ADAPT_LAYERWAIT / DMA_FLAG_WRITE / PCIE_FORK | EXCLUDED: T-604 adapt-copy2 DROP -4.8; T-845 layerwait no gain; T-605 dma-flag/fork DROP (-11..-14%) | excluded (DROP) | - | - |
| 34 | 46ad2e7b6 | STRATA_EXPERT_ENTROPY | measurement only, untested; header + expert_entropy_test already on dev | PORTED (generate.cpp after the arena/file pass loop) | 2d6335e0f | s_untested_f2a_expert_entropy |
| 35 | 4acc14d84 | STRATA_SHADOW_MISS, STRATA_SHADOW_MISS_W | not among the T-628 arms: untested, lossy | PORTED ungated form (expert_source.cpp miss branch); _W gate BLOCKED: needs GpuPlanSink::skip_w publication (MISS_SKIP_W machinery absent on v0.2.23); shadow GGUF writer (shadow_pack) not on dev | 2d6335e0f | s_untested_f2a_shadow_miss |
| 36 | 4d9ca0b47 | STRATA_SPEC_MISS_WIN | EXCLUDED: T-626 PROMOTE +2.6/+0.4 inside noise; T-901 confirm no difference | excluded (flat) | - | - |
| 37 | 4e2d42dfd | STRATA_DRAFT_CLIP | EXCLUDED: T-612 PROMOTE +4.5/+0.6; T-901 draft-clip3 no difference | excluded (flat) | - | - |
| 38 | 4e86e295c | STRATA_FUSE_PLAN/COMBINE/SHGATE/QGEMV/SWIGLU_DOWN, MMVF_ROWS | EXCLUDED: T-612 DROP (devplan-fuse-plan -27.5, fuse-swiglu-down -24.5, mmvf-rows -12.0 ...) | excluded (DROP) | - | - |
| 39 | 50773db38 | STRATA_ROUTE_PRIOR_ERANK | EXCLUDED: T-628 DROP -6.1/-0.5 | excluded (DROP) | - | - |
| 40 | 51c250347 | STRATA_BUDDY | EXCLUDED: T-622 buddy4 short -18.3% | excluded (WORSE) | - | - |
| 41 | 51ffdde69 | STRATA_FS_AFFINITY | EXCLUDED: T-814 PROMOTE <= +2.6% inside noise; T-901 no difference | excluded (flat) | - | - |
| 42 | 520270172 | STRATA_LOOKUP_OLDER | EXCLUDED: T-617 lookup-older8 -1.6/-2.0 DROP | excluded (DROP) | - | - |
| 43 | 55e4dd545 | STRATA_MTP_SPIN_US | EXCLUDED: T-617 mtp-spin50 -2.1/-18.8; T-901 spin1000 edit -1.1% worse | excluded (DROP) | - | - |
| 44 | 56c1249c8 | STRATA_HIP_FAST_MATH (build option) | EXCLUDED: T-815 PROMOTE void (order effect); against base-late -2.4/-3.0% no gain | excluded (flat) | - | - |
| 45 | 5db7290a8 | STRATA_ADAPT_PROMPT, STRATA_RAM_ADAPT2 wiring | EXCLUDED: T-608 inside noise; T-846 confirm adapt-prompt under the bar | excluded (flat) | - | - |
| 46 | 5dd8cec30 | STRATA_MOBILE | EXCLUDED: T-628 DROP +0.4/-5.3 | excluded (DROP) | - | - |
| 47 | 5f4fe885e | STRATA_ACTQ_SKIP_NOCPU, STRATA_POOL_SPIN_US | EXCLUDED: T-617 -0.2/-0.7 flat; T-901 spin arms no difference | excluded (flat) | - | - |
| 48 | 614459091 | STRATA_EXPERTS_SEQ_READAHEAD | already on dev (expert_source.cpp reads it); T-617/T-901 no effect anyway | already on dev | - | - |
| 49 | 627e3b74d | STRATA_DRAFT_ENTROPY, STRATA_SPEC_ENTROPY, STRATA_TYPICAL_THINK | EXCLUDED: T-626 draft-entropy DROP -13.7/-21.0, adaedl DROP; T-628 typical-think DROP | excluded (DROP) | - | - |
| 50 | 638931322 | STRATA_GR_UPPRE | EXCLUDED: T-626 DROP -18.4/-22.4 | excluded (DROP) | - | - |
| 51 | 63bf6abda | STRATA_EXPERT_ENTROPY_TIER (+_GIB/_MIN/_SLOTS/_THREADS) | EXCLUDED: T-626 PROMOTE +4.9/+1.6 inside noise; T-901 confirm no difference | excluded (flat) | - | - |
| 52 | 67cccfd73 | STRATA_HIP_HEAD_FMT / HEAD_ARGMAX_FUSED | EXCLUDED: T-812 DROP -1.5/-1.9 | excluded (BAD) | - | - |
| 53 | 693cdf63d | prefill.hpp set_usage fix | fix to ADAPT_PROMPT code, which is excluded and not on dev | n/a (nothing to fix) | - | - |
| 54 | 69545a25e | STRATA_POOL_GUIDED | EXCLUDED: T-617 -5.2 worse | excluded (WORSE) | - | - |
| 55 | 6aea396d6 | STRATA_HC_PERSIST_Q8 | EXCLUDED: T-628 BAD -27.4% short | excluded (BAD) | - | - |
| 56 | 6d5741866 | STRATA_SESSION_STREAMED / SESSION_TWO_PASS defaults | EXCLUDED: T-818 no gain (every interval spans 0), removed from dev | excluded (no gain) | - | - |
| 57 | 6f4ffe363 | STRATA_SPEC_LOOKUP_Q, STRATA_SPEC_DEPTH_DECAY | EXCLUDED: T-617 spec-depth-decay -4.9 worse; spec-lookup-q identical text | excluded (WORSE/flat) | - | - |
| 58 | 6fd104f05 | bytes_needed_impl with_pf (PF_AHEAD) | fix to PF_AHEAD code, absent on dev (signature differs) | n/a | - | - |
| 59 | 723574b45 | STRATA_ARENA_POPULATE | EXCLUDED: T-612 PROMOTE +4.7/+3.2 order effect; T-901 no difference | excluded (flat) | - | - |
| 60 | 736d382b4 | STRATA_CPU_POOL_COST | EXCLUDED: T-617 -0.3/-3.8 worse | excluded (WORSE) | - | - |
| 61 | 757215de4 | STRATA_PA_SCHED_FENCE (build macro) | EXCLUDED: T-815 PROMOTE void (order effect), against base-late -2.5/-1.5% no gain | excluded (flat) | - | - |
| 62 | 775ab26f4 | iq_embed_rows grid.y fix | correctness fix | already on dev (iq_kernels.cu kMaxGridY loop) | - | - |
| 63 | 778f43859 | STRATA_TOKEN_RECYCLE, SSD_LITE, HYDRA_TOP2, SPEC_REASON | EXCLUDED: T-626 token-recycle DROP -3.4 edit, ssd-lite-hydra DROP -14.5, ssd-lite T-901 no difference; T-628 spec-reason +0.6/+0.5 no effect | excluded (DROP/flat) | - | - |
| 64 | 7d172cd13 | docs consolidation (pointer rewrites in comments/headers/tools) | docs only | n/a (documentation, owned elsewhere) | - | - |
| 65 | 824abfd30 | STRATA_MMQ_LINEAR | untested (T-630: rep 0, n=1 only) | BLOCKED: needs the strata_mmq library (moe_mmq.cu, llama.cpp MMQ removed in 0.2.16; engine/tests/cuda/prefill_mmq_linear_test.cpp on dev has nothing to link) | - | s_untested_f2a_mmq_linear |
| 66 | 82687a7bd | STRATA_RDNA_KQ_MAXCOLS (9-16 column K-quant) | EXCLUDED: spec 50/51 intervals include zero; T-699 maxcols8 is not faster than 16, NO DIFFERENCE | excluded (flat) | - | - |

## Evidence of the port batches (PC side, ROCm 6.2 clang, Windows)
- CPU configure (MSVC, Ninja, tests on): "Configuring done" / "Generating done" on every batch (logs C:/Users/iancu/f2a-cpucfg.log).
- HIP gfx1100 configure (STRATA_ENABLE_HIP=ON, CMAKE_HIP_ARCHITECTURES=gfx1100, ROCm 6.2 clang, HIP_PLATFORM=amd, CMAKE_PREFIX_PATH=SDK): "Configuring done" / "Generating done" on every batch (f2a-hipcfg.log).
- Objects compiled with ROCm 6.2 clang, 0 errors: generate.cpp.obj (strata), expert_source.cpp.obj (strata_engine), prefill.cpp.obj (strata_prefill). #if/#endif balanced in generate.cpp (219/219), expert_source.cpp (77/77), prefill.cpp (92/92).
- pytest: terminal/serve test_tool_snip 4, test_conv_router 11, test_structured (TopLevelSchema 3 new; 1 baseline failure test_the_server_does_not_import_jsonschema_at_start, same on unmodified dev-port-f), test_idle_sleep 4, test_trailing_reminder 2; tools/test_settings_register 8; terminal/tools/test_nvfp4_local_pack 11 pass 2 skip.
- Nothing was run on a GPU or on the box (owner order: bring and consolidate, no testing now).
