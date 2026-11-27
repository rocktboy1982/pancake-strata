# Inventory F: server, web UI, tools, configs, specs, run scripts, tests, docs

Compared: merge-base `146df3c46`, `origin/port/rdna3-decode` (1b7b6b777), tag `v0.2.23` (3cc9d598d), `origin/updated-strata` / `-v0.2.17`. Object-level git only. Nothing was built or run, so every UPSTREAM-HAS-IT is a code read (unconfirmed static analysis). `bench/results` not read.
Scope (owner): port only what is in use by the daily service (`run-pancake.sh`, `pancake.service`, :11437, preset `configs/pancake/flashnext-iq2_xs-fast-hip.json`) or marked KEEP/ADOPTED, plus fixes they need; tooling/docs only to build, test, gate, benchmark those, and the three knowledge docs.

Decisions: PORT (into upstream layout) / ROOT (keep at repo root, our own tooling) / UPSTREAM / EXCLUDE.

## 0. Read first
- Prior hand ports exist: `origin/updated-strata` (v0.2.16) and `origin/updated-strata-v0.2.17`. Reuse `terminal/serve/status_page.py`, `terminal/serve/web/status.{html,js}`, `tools/pancake/build_updated.sh`, presets, specs 220-223. They omit most server features below (the diff of `terminal/serve/server.py` is 22 lines).
- T-1030/T-1032: `updated`, `updated-exact`, `updated-turbo` are all REJECTED by the quality gate against stock v0.2.16; cause not attributed. The v0.2.23 port needs its own gate. `updated-exact` still sets lossy flags.
- Path collisions: none of our added paths exists in v0.2.23. Root `bench/`, `configs/`, `data/`, `tools/pancake/` are free (upstream root `tools/` exists, without `pancake/`). Modified files that clash: `AGENTS.md`, `README.md`, `docs/*`, `.gitignore`, `.gitattributes`.
- Do not copy our `serve/server.py` (+1995/-112): it imports many excluded modules at top level and upstream split it (`server_parts/`). Hand-port the kept hunks.

## 1. Server: PORT into terminal/
| item | evidence of keep | decision / notes |
|---|---|---|
| Grammar: `serve/grammar.py`, `strata_grammar` hooks in server.py (all three APIs: 3d3eef53e, bcbdeb5d2), `test_grammar.py`, `test_grammar_routes.py` | T-315 ADOPTED, T-318, T-591; preset `--grammar on` | PORT. Not in v0.2.23 (no `--grammar` found). Needs the engine side (`include/strata/program/grammar/*`, engine option); land together. updated-strata dropped it from its preset; the owner's scope keeps it. |
| Loop guard: `serve/loop_guard.py` (default on; includes log-only behaviour counters), hooks, `test_loop_guard.py` | MOD_PLAN 3 "server" row; in use. No effect A/B (MOD_PLAN 5, "loop guard on/off" still queued) | PORT. Upstream only has `reasoning_loop_recovery`; check the two do not both act. Keep Maya MIT credit/notice. |
| Fixture changes for default-on guard (24c67f2b3): `test_server.py`, `test_reasoning_loop_recovery.py`, `test_request_accounting.py` hunks | needed by the guard | PORT only the guard-off hunks into upstream tests. |
| `reasoning_budget_grace: 512` (b454ce702) | MOD_PLAN 3; preset key | PORT (not upstream). Tests are inside `test_loop_guard.py`. Strip code shared with rumination / think-probe. |
| Turn log: `turn_log` / `_write_turn_log` (1c0f248ae, f1df90c5a effort, 6fcbfa550 temperature, d7defcbb2 thinking tokens), `test_turn_log.py` | MOD_PLAN 3; preset key; used by `replay_turns.py`, `restore_check.py`, status page; T-404 | PORT. Not upstream. |
| `serve/agent_loop.py` counters (`STRATA_AGENT_COUNTERS=1`) | T-513 ADOPTED, log only; preset env | PORT the counters part (module imports loop_guard). Nudge / oldString / externalize are default off: strip or leave inert. Trim `test_agent_loop.py`. Note: updated-strata and RD ports left it out (MOD_PLAN 5) so it can be dropped if the owner wants. |
| Tolerant tool calls (93762959b) | MOD_PLAN 3 | VERIFY FIRST. Upstream has `tool_call_recovery` (default on) and large parser work. Run `serve/test_tolerant_tool_calls.py` against `terminal/`; port only failing cases (candidate: announced call that then does not parse must not swallow the rest of the answer, `MalformedToolCall`). |
| Tool argument types (2f0cee057) | fix for the above | UPSTREAM (`declared_type` #2371, True/False #5979, null #5493). One difference to test: ours reads any union containing string as string; upstream can JSON-decode "123" for ["string","null"]. |
| Portal `/pancake`, `/status`, `/status.json` (214c8cd31, 5de6da431 secret redaction, 19ffe37ab, 8f1ff717f), nav links in web/index.html + monitor.html | MOD_PLAN 3 (served instance), T-556, T-989 (owner order) | PORT from updated-strata (status_page.py 516 lines + html/js + test + route hunk), rebased on v0.2.23. Check that secrets redaction and turn-log/grammar fields are present. |
| telemetry.py: AMD name from PCI id, amdgpu sysfs fallback without NVML, VRAM total (8a9c5bce7, 372110511, 9d4561056) + tests in test_server.py | T-610 (fix of the portal) | PORT if the v0.2.23 portal shows null name / VRAM (v0.2.23 has no PCI-name table; its sysfs fallback not compared in detail). |
| Disconnect watcher race, bug 5.10 (dc71ea26f), `test_json_watcher_retirement.py` | fix in the daily server path | PORT: v0.2.23 has `watch_done` but no `watch_lock`. Check `_json` retirement before applying. The other bugs in that commit are engine area. |
| `env_to_user`, `effort_position`, `reasoning_close_retry`, `sampling`, `lib_dirs`, `drafting` | preset keys | UPSTREAM. |
| STOP never raises (2b6f65e9c), server_bind without getfqdn (5e8652196), GGML_NO_BACKTRACE/childenv (088057b80: images.py, strata_cli, strata_control, tests/terminal/test_no_debugger_children.py) | fixes | UPSTREAM (files / code present in terminal/). |
| `reasoning_tokens` in usage (2d5d44709) | - | UPSTREAM. |

### Server: EXCLUDE (default off, not in preset or unit; reason: not adopted / no measured gain)
async_compact (T-818), async_stream (T-818), WARMUP_REPLAY (T-818, T-941), tool_idle (T-818, T-941, T-972), tool_snip / TOOL_STEP_SPLIT / THINKING_POLICY / TURN_MARGINS / RF_TOPLEVEL_SCHEMA in structured.py (T-819), mcp_async / mcp_spec / early_stop (T-821 inconclusive), context_dedup (lossy), conv_router + STRATA_TUNE, prompt_kind + domain profiles (T-215), knob_trial, park_divergence (T-168; spec 62 / T-587 no gain), request_capture (diagnostic), prompt_normalize (T-875), rumination.py + rumination_close/entropy (A20 KEEP OFF, D11, T-529), think probe soft close (A19), BANDIT, keep_reasoning + preserve_thinking in frontend/responses.py, canonical_tools, AUTO_PIN, CACHE_TOOL_BOUNDARY, ADMIT_SHORT_FIRST / ADMIT_CACHE_AWARE, SIDE_QUERY_ONESHOT, TOOL_ADDITION / TOOLSEARCH_PASSTHROUGH, TRAILING_REMINDER, KEEPALIVE_DATA, DS4 restore points, reasoning_budget_by_effort, idle_sleep + suspend.py (CUDA only), iommu_check (startup log line only), DSV4.1 additions, test_keepawake/test_lifeline tweaks (take only if those tests fail). Their `test_*.py` go with them. If the engine inventory keeps any matching engine switch, re-open the server half.

## 2. Run scripts and presets (ROOT, with path edits)
- `run-pancake.sh`: ROOT. Edit: `serve/server.py` -> `terminal/serve/server.py` (two places); build with `cmake -S engine -B build-hip` so `<REPO>/build-hip/strata` and the `/build-cuda/`->`/$BUILD/` sed stay valid; check `.venv` against `terminal/requirements.txt`; drop the qwen36 / qwen38-35b cases (strata-poly, CUDA only, excluded unless another inventory keeps it).
  - Existing defect: `iq2_xs exact` resolves to the retired `flashnext-iq2_xs-hip.json` and falls back to the CUDA preset `flashnext-iq2_xs.json`. Fix or remove `exact`.
- `tools/pancake/pancake.service`: ROOT, unchanged paths (the installed unit matches). It calls `run-pancake.sh` by absolute path in /home/dan/clone-of-d/src/Strata. `Conflicts=` old units is harmless.
- `tools/pancake/capped.sh`, `os_tune.sh`: ROOT (used by the run script).
- `configs/pancake/flashnext-iq2_xs-fast-hip.json`: ROOT (daily). Edit: `STRATA_HIPBLASLT_TUNING` -> `<REPO>/terminal/tools/hip/gfx1100-hipblaslt-100401.txt` (same blob upstream); `--mtp-draft-vocab` -> `<REPO>/terminal/data/draft_vocab_en.bin` (same blob). Engine inventory must confirm every env/arg exists after the port (incl. `--grammar`, `PREFILL_EQUAL_TAIL` D13 trial).
- `data/expert-profile-pancake.bin`: ROOT (T-194; same location as updated-strata; absent upstream).
- `configs/pancake/flashnext-q2_0-fast-hip.json` (the one run-pancake picks) and `-fast-hip-adopted.json`: ROOT (T-377 ADOPTED opt-in, D8). The two names differ: merge into one.
- From updated-strata: `flashnext-iq2_xs-updated-hip.json`, `flashnext-iq2_xs-plain-upstream.json` (gate/benchmark arms; refresh plain for v0.2.23).
- EXCLUDE: turbo presets incl. updated-strata turbo-hip DRAFT (retired / T-1032 REJECT), `retired/`, CUDA fast/base presets (RTX 3060 gone), rdna3test, q36 candidates, qwen36/38 (poly), q2_0 turbo.
- DECISION for owner: `terminal/data/tuned-flags.json` + `terminal/strata_control/tuned_flags.py` + `test_tuned_flags.py` + `flag_diag.{sh,py}`, `diag_group.py`. Owner-ordered on updated-strata/main, but not used by the daily service, and it applies flags at every start on top of a preset. If ported, set `STRATA_TUNED_FLAGS=0` for the daily preset or verify "user setting wins".
- Every kept STRATA_* name: register with upstream `tools/settings_register.py` (`terminal/data/settings-register.json`, `docs/SETTINGS.md`).

## 3. tools/ (ROOT as tools/pancake; no upstream clash)
Keep set:
- Build: `build_updated.sh` (take from updated-strata; already uses `-S engine`).
- A/B: `abtest.py`, `receipt.py`, `switch_report.py`, `promote.py`, `promote_confirm.py`, `spec_lint.py`, `queue_run.sh`, `drop_cache.py`, `night_queue.py`, `nq_clients.py`, `gpu_profile.py`, `conftest.py`, `probes/fake_engine.py`.
- Gates: `quality_gate.py`, `task_gate.py`.
- Replay / TTFT: `replay_turns.py`, `ttft_bench.py`, `ttft_audit.py`.
- Import closure of the kept tests: `test_abtest_core` imports `abtest_replay.py`; `test_quality_gate` imports `build_quality_set.py` (keep it, or trim that test; this overrides its EXCLUDE below). Other local imports of the listed tools and tests stay inside this keep set.
- Abtest inputs (see below): `abtest_replay.py`, `bfla_recall.py`, `conv_cache_sim.py`, `fit_lookahead.py`, `gate_importance.py` are the text of the `pep8` case; `prompts()` reads all five on every run, so they must exist or be replaced by the frozen corpus. `restore_check.py` is only named (BUSY pattern, night_queue steps), not imported by abtest: EXCLUDE unless a night plan runs it.
- Docs: `plan_page.py`, `plan_page_template.html`.
- Tests of the kept tools: test_abtest_{core,cases,render,e2e}, test_screen_drift, test_quality_gate, test_task_gate, test_promote, test_promote_confirm, test_spec_lint, test_replay_turns, test_ttft_bench, test_night_queue, test_receipt, test_queue_run.sh, test_switch_report, test_drop_cache (some name old specs / bench/quality files: adjust).

Required path edits:
| tool | old path assumption |
|---|---|
| abtest.py | launches `serve/server.py`; corpus reads `ROOT/src/**/*.cpp` and `src/spec/*.cpp`; PEP8_SRC lists tools/pancake files. Moving to engine/src CHANGES the prompts of edit/long*/pep8, breaking comparison with ledger numbers: freeze the corpus (for example bench/corpus/ taken from the old tree) rather than repoint. BUSY regex expects `/build-hip/strata`. LD_LIBRARY_PATH is ROCm 10.0. |
| spec_lint.py | `src/core/conversation_disk_env.def` (not in v0.2.23), `src/program`, `serve`, `git ls-files src include serve` -> `engine/{src,include}`, `terminal/serve`; replace the .def source with settings-register.json or a grep. |
| quality_gate.py | calls `tools/force_check.py`, adds `ROOT/tools` to sys.path -> `terminal/tools/`. Upstream force_check has identical `load_arm` (near-tie works) but no `--topk` / `ear`: remove or disable `--ear`. |
| replay_turns.py | `serve.frontend`, `strata_tokenizer`, server launch -> `terminal/`, `terminal/tools`. |
| ttft_bench.py | `ROOT/tools` for ab_engine, agent_turns_bench -> `terminal/tools`. |
| night_queue.py | `serve/server.py`, build-hip, its plan format. |
| queue_run.sh | BUSY pattern / build-hip. gpu_profile.py: build-hip. |
| task_gate.py | check `serve` references (MCP, server config keys). |
- `tools/force_check.py` (ours +111): UPSTREAM; EXCLUDE EAR/--topk (A56, diagnostic).

EXCLUDE (stay on port/rdna3-decode as history):
- `box_chains/` all (run-queue-us*, win/tail chains, redo-chainAA, bench-{sweep,retest,final-us,exact,sched,updated*,rd*,hwq,diag}, rocm102-install, sweep.py, sweep_candidates/retest_groups/backlog json, gate-dev, startdiag_report) and `apply_triage.py`, tests test_box_chains/test_sweep/test_rigor/test_final_round/test_apply_triage. Hardcode /mnt/pancake, /home/dan/auto-runs, src-us, v0.2.16 binaries. `bench-final-us.v3.sh`, named in T-1030, is not in the branch. Benchmark the port with abtest + quality_gate on specs 220-223. Reopen sweep.py only if the AGENTS flag-screen protocol (rules 1-13) is run again.
- `build_matrix.sh`, `check_stubs.py`, `syntax_check.py`, `pre-push*.sh`, `doc_check*`, `hipc_check.py` (old layout; build_updated.sh + ctest is enough; reopen if a pre-push gate is wanted), `test_disk_env_table.py` (no .def upstream; keep only if the engine inventory ports it).
- All simulators / offline research / learn_* / ablate_* / tier_* / kernel_* / gdn probes / trace/ / probes/ other than fake_engine / power_* / window_policy / stack_select / plan_auto / selftune / record_session / prefix_check / mcp_bench_server / host_tune*.sh (host tuning not adopted, T-942) / pcie_link.py (diagnostic) / a41/ hook (warn-only agent hook; the copy in ~/bin is what runs) / test_phase.sh, gen_bases.sh, quality_ab.sh, quality_hip.sh / night_queue_plan.json, win_cuda_queue* / build_quality_set.py, build_task_set.py (their outputs are frozen) / bench_win*, bench_engines.
  `build_quality_set.py`: see the import-closure line above.
- `tools/forks/`, `tools/subfit_fit/`, `tools/replay_classlru.py` + test, `tools/replay_cache_policy.py` changes, `tools/nvfp4_local_pack.py` changes, `tools/test_fattn_sync.py`.

## 4. bench/ (ROOT)
- Specs keep: 49 (T-183 cache), 05c (T-126, only if lookup 12 stays optional), 60, 61, 65 (ECAP T-588/589/591), 62 (T-587), 115 (trend), 161, 163 (PF_F16 T-820/828), 220, 221, 222, 223 (stock vs port). Edit config paths and the `/mnt/pancake/benchus` exe and profile paths in 220-223; update `bench/specs/...` base configs where they point at excluded presets.
- The other about 240 specs: EXCLUDE.
- `bench/quality/set.json`, `set-v2.json`: ROOT (gate inputs; verify the continuations still tokenize). `bench/tasks/default.json`: ROOT. `bench/promotion/switch-exempt.json`: ROOT (promote.py).
- EXCLUDE: bench/quality/*.tsv and verdicts, quality-hip, quality-bitdec, prefetch, tasks/mcp-repo and repo-history, promotion/phase16*, bench/results. Ledger archive paths keep resolving on port/rdna3-decode (same rule as main).

## 5. C++ tests (travel with the engine feature, into engine/)
- PORT with daily features: tests/program/grammar_{,schema_,guard_}test.cpp; src/core/verify_ecap_test.cpp; src/kernels/rdna_gr_parity.cpp, rdna_mmvq_parity.cpp; tests/hip/wait_copy.cpp (WAIT_FUSE); the prefill_plan_test.cpp hunk for PREFILL_EQUAL_TAIL; pool tests for POOL_FUSE_PHASES (engine inventory to name them). Register CPU-only tests in the CPU label list of engine/CMakeLists.txt.
- UPSTREAM by file name (our M/A hunks need the engine inventory's check): expert_cache_segmented, expert_layout, file_expert_source, flag_order, serve_stop_bound, vmm, gpu_pause_time, stream_watch, gdn_stage_bench; tests/terminal/test_no_debugger_children.py.
- EXCLUDE: conversation_disk_{env,tier}, defer_{auto,rank}, gpu_rewrite_parity, iq_own1, iq_sign_fast, pool_micro, q2_fast (unless engine keeps them), subfit_*, switch_report (unless switch report is ported), tests/cuda/*, tests/fuzz/*, mem_pressure, combine_write_rule, pf_ahead_rule, stop_rule, expert_seed, promo_chunk, route_prior_*, think_probe, vram_calib, tests/tools/subfit_fit_math.

## 6. Docs
- MOD_PLAN.md, TEST_LEDGER.md, LEADS.md: ROOT, copy as they are (knowledge docs; no clash). plan.html: regenerate with plan_page.py. Old src/ and serve/ paths in history rows stay; update MOD_PLAN "where things are" and section 3.
- AGENTS.md: clash. Start from upstream (99 lines; version, parts, packaging rules) and add our owner rules (three-file docs, measurement, flag protocol, box operations, credits). Rewrite Layout/Build/Tests for engine/ + terminal/ and drop references to excluded tools (build_matrix, pre-push, test_disk_env_table, box_chains).
- README.md: clash. Keep upstream's; put the fork text in README-PANCAKE.md (updated-strata precedent). main replaces README.md with a stock-vs-updated comparison: owner choice. Credits: our README section 9 must survive (AGENTS rule). Carry rows for kept items only (Project Maya MIT for loop guard / grace; basalt MIT + llama.cpp MIT for grammar; jmnargi MIT for ECAP; Strata-rdna3, Speedy and others per engine inventory). Add notices for MIT code under notices/. LICENSES/hipfire-Apache-2.0.txt only if hipfire-derived code is kept (STRATA_LOOKUP_COPYLANE is not in the preset).
- Do not carry our deletion of the 7 translated READMEs.
- docs/EXPERTDEC.md (+29): carry only if the EXPDEC_DOWN text is not covered upstream (EXPDEC_DOWN exists upstream). docs/DETAILS, MESSAGE_BOUNDARY_CACHE, MODELS, QUANTS hunks: EXCLUDE (opt-ins; three-file rule). Ledger/plan cite QUANTS.md for the Q2_0 agreement figure (upstream file stays).
- .gitignore: add `/pancake-*.json`, `/pancake-*.log` (verify build-hip is ignored). .gitattributes jinja rule: UPSTREAM.
- EXCLUDE: pancake-docs/, data/fork-kb/, ablate.json, pancake-*.out, README-PANCAKE.md only if rewritten from updated-strata (do not copy the stale one).

## 7. Not compared / open
- No tests run: tolerant tool calls, union typing, loop guard vs reasoning_loop_recovery, telemetry and bug 5.10 need runs on the ported tree.
- v0.2.23 may have changed status/monitor pages since v0.2.16; the status_page.py rebase is unchecked.
- Test imports were traced by `import` lines only; subprocess calls and fixture paths in the kept tests were only partly checked.
