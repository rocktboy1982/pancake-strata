# Fragment F: tags archive/worktree-agent-*  (45 tags, all 2026-11-28)

Branch dev-port-f off origin/dev 743dc202a. Method: tag tips, ancestry and merge-bases computed (45 tags, 1 = base eec0c0896 already on dev);
union of commits not on dev = 317, of which 270 not patch-equivalent to dev (git cherry). Old-line layout (src/, include/, serve/) mapped to
engine/ and terminal/. Per commit: (1) whole-commit apply; (2) 3-way apply (clean only); (3) file-level port of the files the commit added;
(4) the wiring hunks that do not apply on v0.2.23 are kept verbatim as bench/results/2026-12-02-untested-consolidation/f-blocked-patches/<sha>.patch
(old paths; `git apply --3way` after mapping src/include/tests/cmake -> engine/, serve -> terminal/serve). Tested non-positive or unclear switches were NOT ported.

## Tag groups (by ancestry: a tag is "in" every tag that descends from it)
- Base: a4d19dd0 = eec0c0896 (on dev, 0 unique).
- Single-commit snapshots: a1e2f1f3 (TOPK_REGKEYS), a6470848 (GDN_NORM128/SCAN_UNROLL), aa1319fb (PF_GU_EXACT).
- 86-165 commits: a78f4a64, ac6ae442, ad44564d, a38398b0, a5569009, a0c17af7, ae72f219, a14b53d3, aa27442a, a3551fc3, aa998a57, a3d5b515, a6a5a8f4, ac986778,
  a10fdd32, a9ee947c, aa9b72bc, a6eccfb2, a8bdcaaa, ae0df71b, afe47ed7, af0855eb, a003bcde, a9d522b0 (one-feature-per-worktree snapshots of the same line, 11-15).
- 205-262: a97bde3f, ac583e4a, abb54b94, add049db, ae16b7c6, a7a99878, a6c34f2a, adb57094, a9ad81bf, a9faea7b (merge chains, 11-16).
- Tips (superset of everything): af0f19a5 (300), ab7d063f (299), a8e5b6b6 (290), ab23a957 (291), aed31da2 (287), ae8fa019 (285), a0538ee9 (284).
- Docs on every tag: TEST_LEDGER.md rows of all tags are a subset of dev's ledger (checked on 6 tips: 0 ids missing from dev). Ledger on dev holds the verdicts used below.

## Counts (270 unique commits)
- docs/plan-only (no code, no new file): 47 -> not ported (docs are the three-file set, owned elsewhere).
- tested non-positive / unclear, skipped by switch name (53): see "stays out" below.
- applied whole or 3-way (default off): 49 applied; 5 of them reverted afterwards (3 MCP_*, WARMUP_REPLAY, a generate.cpp guard that opened an unmatched #if) -> net 44, mostly spec files and tools.
- file-level port of new files: 33 commits -> 41 code files (see table), wiring blocked in 143 commits (patch archive, 131 patches after dropping tested-no-gain ones).
- bench specs absent on dev: 41 ported (bench/specs); raw results and ECAP quality-gate files: 107 files under f-results/ (evidence, not run on dev).

## Units
| tags | unit | class | evidence (ledger on dev) | ported? commit | origin tag+commit | switch / test / suggested stage |
|---|---|---|---|---|---|---|
| a14b53d3 | TIER_REWARM, PARK_BOUNCE etc. | ON-DEV | dev 2ff2d629b | yes (earlier) | ef8d9a4f6 | - |
| ab7d063f etc | B74 idle sleep (serve/suspend.py + test_idle_sleep.py) | UNTESTED-CODED | no ledger row | files yes; server.py wiring blocked (conflict) | 961cc9815 | STRATA idle_sleep_s; test_idle_sleep.py 4 fail until server.py wired; s_untested_f_idle_sleep |
| ab7d063f | FK-27 CACHE_FORK_POINT / TRAILING_REMINDER (test_trailing_reminder.py) | UNTESTED-CODED | none | test only; core wiring blocked | f63e1bcbb | test errors on import until wired; s_untested_f_fork_point |
| ab7d063f | json watcher retirement fixes 5.6-5.10 | UNTESTED-CODED | none | test files; patch blocked (applies on its own server.py base only) | dc71ea26f | s_untested_f_bugfix_5x |
| af0f19a5 | expert byte entropy (STRATA_EXPERT_ENTROPY, _TIER) | UNTESTED-CODED | none | yes headers + expert_entropy_test (ctest PASS) | 46ad2e7b6 / 63bf6abda | s_untested_f_expert_entropy |
| af0f19a5 | light-expert CPU preference (STRATA_LIGHT_EXPERT_CPU) | UNTESTED-CODED | none | yes expert_tiers.hpp + test PASS | 88111559a | s_untested_f_light_expert |
| af0f19a5 | tier scores SIEVE/FORECAST/LEARNED | UNTESTED-CODED | none | yes tier_policy_score.hpp + test PASS | e61517966 | s_untested_f_tier_scores |
| af0f19a5 | shared n-gram pool (STRATA_NGRAM_MOD) | UNTESTED-CODED | none | yes ngram_mod.hpp + test PASS | 91a96ad8d | s_untested_f_ngram_mod |
| af0f19a5 | measured VRAM reserve (STRATA_VRAM_CALIB) | UNTESTED-CODED | none | yes vram_calib.hpp + test PASS | 310420af7 | s_untested_f_vram_calib |
| ac583e4a | Token Recycling / SSD-lite / Hydra top-2 / SpecReason drafters | UNTESTED-CODED (SPEC_REASON arm flat, T-628) | none for recycle/ssd/hydra | recycle_drafts.* + test PASS + suffix_drafter propose_after_const; generate.cpp wiring blocked; spec_reason.hpp kept only because the test includes it | 778f43859 | s_untested_f_recycle |
| aed31da2 | gfx1030 HEAD_WIDE, ROUTE_PLAN, HEAD_SAMPLE kernels | UNTESTED-CODED | none | kernel files + parity sources only (not in build, hip configure unaffected); wiring blocked | cf92980b6 | head_wide_parity / route_plan_parity need a gfx1030; s_untested_f_gfx1030_head |
| aed31da2 | MMVQ_SET | UNTESTED-CODED | none | mmvq_set_parity.cpp only; wiring blocked | 0437eaa19 | s_untested_f_mmvq_set |
| abb54b94 | CPU R4 rows (STRATA_CPU_R4), DEVICE_ACCEPT, HC_WN4, MMQ_LINEAR | UNTESTED-CODED (MMQ_LINEAR, HC_GATED16 were in spec 97, aborted by the COMBINE_WRITE defect T-630: not measured) | none | parity/test sources only; wiring blocked | 3a6e381f9, 0edd0cdc4, 997845fab, 824abfd30 | s_untested_f_cpu_r4 etc |
| a8e5b6b6 | QSA_WAVE32 (cmake parity script) | UNTESTED-CODED | none | script only; needs gfx11 binary | a87204525 | s_untested_f_qsa_wave32 |
| ab7d063f | MORI tool-idle/TokenCake, ASYNC_STREAM, ASYNC_COMPACT, SESSION_STREAMED | TESTED, NO GAIN | T-818 spec 110: every interval spans 0; T-941 confirm: WARMUP_REPLAY worse (+15.8%), TOOL_IDLE_PREWARM no gain | NOT ported (removed again) | 604149f76, 6c01bf7a9, 0ca017763, 15d883805 | - |
| ab7d063f | MCP_ASYNC / MCP_SPEC / MCP_EARLY_STOP | INCONCLUSIVE (unclear) | T-821 n too small, no gain in time per success | NOT ported (reverted) | 49fc2f3f1, 7876c7934, 355f0f243 | listed as unclear |
| af0f19a5 | TOOL_SNIP, THINKING_POLICY, TURN_MARGINS, RF_TOPLEVEL_SCHEMA | UNTESTED for gain (T-819 PASS x4 = non-inferior, not discriminating) | T-819 | prompt_kind.py, tool_snip.py + tests (thinking_policy 7 pass, prompt_kind 17 pass; tool_snip needs frontend wiring: 1 fail) ; wiring blocked | 0d7230231, 93ca67ad7 | s_untested_f_serve_prompt |
| af0f19a5 | TEAL / BlockFFN / LQER / OEA / SLICE_MISS / CPU_ACT_SPARSE / DOWN_T / MOBILE / HC_PERSIST_Q8 / ROUTE_PRIOR_ERANK / STANDIN+RECHECK / SUBFIT | TESTED BAD | T-628 spec 95 (14 DROP, losses to -50%), T-632 spec 99 (-44..-50%) | NOT ported (removed) | b6e229712, c7715e1e4, 3cfd2e169, 42cd933d0, 90f76ffb1, 50773db38 | - |
| af0f19a5 | STANDIN alone, ROUTE_BUDGET(_AUTO), SER, SPEC_REASON | PROMOTE inside noise (unclear) | T-628 | NOT ported | 90f76ffb1, f58f8f16e, 9ee4699f6 | unclear |
| abb54b94 | XAttention (STRATA_XATTN) | TESTED, no effect (arm below its 65,536 start; not a test above 64K) | T-631 spec 98 DROP | NOT ported | c9e80b241 | unclear, rerun needed at >64K |
| abb54b94 | R-KV, ATTN_QMAJOR, SELECT_SPLIT2 | PROMOTE inside noise (1 arm) | T-629 | NOT ported | 261818c9e, 73c82c1b4, c55e861d2 | unclear |
| af0f19a5 | HEAD_ARGMAX_FUSED | TESTED BAD | T-812 -1.5/-1.9% | NOT ported | deb15084b | - |
| af0f19a5 | PF_COMBINE_WRITE, HC_GATED16 (fault) | TESTED BAD (defect) | T-630, T-658, T-792 | NOT ported | 3792cd530, 516480813 | - |
| a8e5b6b6 | PF_GU_EXACT Tensile GEMM family | TESTED BAD | T-607 DROP (no gain on 7900 XT) | ported then removed | b1ae3a5c3, c9d47cd1e | - |
| a9faea7b | MTP_IN_VERIFY, MTP_EAGER | TESTED BAD / NOT PORTED on dev | T-1503, T-145 | NOT ported | be78d29fc, 8a35cf16b | - |
| ac986778 etc | RDNA 9-16 col K-quant (RDNA_KQ_MAXCOLS), WMMA_IQ4SHARE, MMQ_RDNA3_J32_ROLLED, MMVQ_IL_PLAIN | MIXED: 9-16 col screen +3.7% short / +3.8% edit (spec 50) and spec 51 12 repeats +1.8% / +4.3%, intervals include zero; T-699 NO DIFFERENCE; IQ4SHARE T-596 NO GAIN; J32_ROLLED T-609 DROP; IL_PLAIN T-602 FAIL | T-699, T-596, T-609, T-602 | NOT ported | b9b34ca1e, 5cf8d1105, 27fb132f4, f3f1c2fa4, da91c4013 | UNCLEAR, not positive (listed for the owner) |
| ab23a957 etc | QSA_PAGE_SEL / PARTIAL_TOPK | TESTED BAD | T-616 all 3 DROP | NOT ported | 8ddee1f17 | - |
| a9d522b0 etc | BUDDY, BANDIT, TIER_LRU, ADAPT_CLASSLRU, PROB_MASS, ROUTE_TAIL_SKIP, LINK_DEFAULTS, THINK_BRAKE | PROMOTE suspect order effect (T-622) / T-814 screen; PROB_MASS DROPPED T-929 | T-622, T-814, T-929 | NOT ported | various | unclear |
| ae72f219 etc | Q36_EXPERTS_USED, MISS_SKIP_W | screen 5 PROMOTE (T-615) vs T-808 5 DROP | T-615, T-808 | NOT ported | 055abadaa | unclear |
| a3d5b515 | ADAPT_IDLE_COPY | FAIL T-613, PROMOTE void (order effect) T-646/647 | NOT ported | ad3fadade | unclear |
| ab7d063f | ECAP gated quality / VERIFY_ECAP=1 | POSITIVE, ON-DEV (VERIFY_ECAP in dev code) | quality gate: ecap1 PASS +0.29 pts, ecap0 REJECT +0.95 (files in f-results/bench/quality-hip/2026-11-15-ecap-gated) | results kept; code on dev | fed9e8423 | - |
| af0f19a5 | many exact opt-ins with wiring in generate.cpp/prefill.cpp/pool (EVENT_WAIT, DRAFT_CLIP, GDN_SPECLA, FUSE_*, DMA_COALESCE, POOL_*, FS_AFFINITY, DALI, IO_URING, LOOKUP_OLDER ...) | UNTESTED-CODED (or T-584 PASS = exactness only) | none / T-584 | BLOCKED: hunks do not apply to v0.2.23 generate.cpp, kept as patches (131 files); the four-fold list of names is in f-blocked-patches | many | needs hand port per switch, each is its own stage s_untested_f_<name> |
| all | bench specs 58-98 etc. | tests (specs) | - | yes 41 specs + the 32 whole-commit spec commits | - | run after the code exists |

## docs_say / tests_found / results_found
- docs_say: the tags' ledger/LEADS/MOD_PLAN are older than dev's; all T- ids on the tags exist on dev. Dev ledger T-579..T-972 hold the 2026-11-15/16 screens listed above.
- tests_found: ported and PASS on CPU (ctest in build-portf-cpu): expert_entropy_test, expert_tiers_test, tier_policy_score_test, ngram_mod_test, vram_calib_test, recycle_drafts_test; read_before_edit 9 pass; serve py: prompt_kind 17, thinking_policy 7 pass. Present but not buildable/wired: parity sources for HEAD_WIDE, ROUTE_PLAN, MMVQ_SET, CPU_R4, DEVICE_ACCEPT, HC_WN4, MMQ_LINEAR, QSA_WAVE32 (need GPU or wiring).
- results_found: spec result files for specs 40-60 (f-results), ECAP gate verdicts, 16-col and WMMA few-col result files; all have ledger rows on dev (T-5xx), the rows are the verdict.

## Not ported and why
- Tested non-positive / unclear (above): per owner rule.
- ~143 wiring patches: old generate.cpp/prefill.cpp hunks (line numbers 20000+) do not apply to the v0.2.23-based dev; manual port needed (kept as patches, nothing lost).
- 47 docs-only commits (MOD_PLAN/plan.html wording), 53 skipped by name (a part of them only carry the generic names ACTQ_SKIP/ARENA_WARM through plan.html tooling, these were not re-checked).
