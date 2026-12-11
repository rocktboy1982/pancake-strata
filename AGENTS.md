<!-- pancake-strata: the fork's rules come first and win over anything below; the upstream v0.2.24 AGENTS.md follows unchanged. Paths in the fork rules still name the pre-0.2.23 layout where not updated: on the v0.2.27 lines (`dev-v0227`, `positives-v0227`, `release/v0227-rc1`) the upstream layout applies (C++ engine in `engine/`, CMake root `engine/`; serve, CLI and web in `terminal/`). Updated 2026-12-07. -->

# AGENTS.md

`pancake-strata` is a performance fork of [Strata](https://github.com/Niko1221/Strata): measured kernels, cache and
scheduling changes, and a benchmark suite on top of the upstream engine, app and terminal. Work here is engine-first;
the app and terminal are inherited and change rarely. Target: single-user agent serving on an RX 7900 XT 20 GB
(HIP/gfx1100, Linux) (the RTX 3060 12 GB, CUDA/sm_86, was removed 2026-11-08; CUDA stays buildable). Daily models: Qwen3.8-Flash-Next (IQ2_XS, Q2_0) and
Qwen3.6-35B-A3B; see README §8 and `docs/MODELS.md`.

## Session start checklist (2026-12-07) - do this before any work

1. Read this file (the fork part above the second `# AGENTS.md` header; the part below it is upstream's contributor text, kept unchanged).
2. Read the owner's memory index `MEMORY.md` (folder `C:\Users\iancu\.claude\projects\C--Users-iancu\memory\`): its first line is the short authoritative current state (`project-current-state-2026-12-07.md`); the tail of the state log `pancake-leads-test-state-2026-11-29.md` holds the dated events and owner decisions.
3. `git fetch origin` (since 2026-12-08 `main` = `positives-v0229` = the upstream v0.2.29 base; development moves to `dev-v0229` (when pushed); the old `dev-v0227` stays until the branch cleanup of MOD_PLAN section 0 is done), then read section `0. STATE NOW` of `MOD_PLAN.md` (branches, what is verified, what runs, the open owner checklist; since 2026-12-08 the older `STATUS` blocks are under section 7 HISTORY) and its section `5. HOW TO USE THE BOX (runbook)` (the box runbook, heading `HOW TO USE THE BOX (runbook, 2026-12-07)` inside it; verify the heading exists on `origin/dev-v0227` before you cite it: it is added by the docs pass of 2026-12-07).
4. Check the real heads with `git ls-remote origin` (heads in docs go stale), and the box with `ls` / `cat` / `scp` only while a measured stage runs (rule 15, Box operations).
5. Run the dedupe gate (rule 15b) before taking on any lead; say the row ids you found first.
6. Before any push, branch, tag, worktree or box action apply rules 9, 12, 16 and the Box operations list; ask the owner with `AskUserQuestion` for every decision (rule 16).

## Documentation rules (owner, 2026-11-15) - read first, apply always

1. **Three files hold all fork knowledge.** Only these are maintained, at the repository root:

   | file | what goes in it | when to update |
   |---|---|---|
   | `MOD_PLAN.md` | what the daily preset runs (with test ids), decisions waiting for the owner, the GPU queue, code to write, defects, parked items, the do-not-repeat list, architecture facts | whenever a decision, status or priority changes |
   | `TEST_LEDGER.md` | one row per test ever run: next free id `T-nnn` in its area table; date, item, spec, hw, tier/reps, numbers per case, exact/text, verdict, archive path | in the same commit as every run, including no-gain, aborted and offline runs |
   | `LEADS.md` | every unported idea (fork commit, upstream PR, paper, hardware note) with the author number and whether our tree has it | when a new idea is found; a chosen lead moves to MOD_PLAN.md |

2. **Never create another document**, in any folder, from any agent or tool: no reports, notes, status, findings,
   night results, analyses, plans, design notes or summaries (no `*_REPORT.md`, `NIGHT_RESULTS_*.md`, `pancake-docs/*.md`,
   `docs/*` fork notes). If you are about to write one, put its content into the right one of the three files instead.
3. **Allowed besides the three:** `AGENTS.md` (these rules), `README.md` (reader-facing summary that points to the three
   files), `README-PANCAKE.md` (on `updated-strata` and `main` only: the contribution text), specs in `bench/specs/`, raw machine output in `bench/results/<date>-<name>/` and
   `pancake-docs/research/bench/` (files the tools write: jsonl, json, stdout, summaries; no hand-written prose), and code
   comments. Inherited upstream `docs/` stays as upstream has it. One generated view is allowed: `plan.html` (the
   filterable plan board: plan items by status, every test by verdict, the full plan). Never edit it by hand; rebuild it
   with `python3 tools/pancake/plan_page.py` and commit it in the same commit as every change to MOD_PLAN.md or
   TEST_LEDGER.md, so it never goes stale.
4. **Cite only the three files** (and specs / raw archives) in code comments, spec notes, commit messages and docs:
   tests by id (`TEST_LEDGER.md T-123`), plan items by section (`MOD_PLAN.md section 5`), ideas as `LEADS.md`. Never cite a
   deleted document or an old commit's file.
5. **Every claim needs a ledger row.** Do not state a number that is not in TEST_LEDGER.md or in a raw archive.
6. **Keep the three in step:** a test result goes to TEST_LEDGER.md, its decision to MOD_PLAN.md (sections 3-5), and a
   lead that got tested moves out of LEADS.md into MOD_PLAN.md / TEST_LEDGER.md.
7. **Ledger ids are taken at commit time.** Several agents append rows (Windows box, Linux box). Right before committing,
   `git fetch` and merge `origin/dev` (since 2026-12-02 the work line; `port/rdna3-decode` is the old line, kept as a tag) [SUPERSEDED 2026-12-05: the work line is `origin/dev-v0227`; other agents push there too, so fetch and merge it right before you push, normal merge, never force], then give each new row the next free `T-nnn` after the highest id in the
   merged TEST_LEDGER.md; on a merge conflict in the ledger keep both sides in id order and renumber your own rows, never
   the other agent's. For upstream tracking also run `git fetch upstream --tags` and merge the upstream tag into the base line with a normal merge commit.
8. **Every lead is followed (owner, 2026-11-15).** Port each lead from LEADS.md and from the forks as a default-off
   `STRATA_*` switch (byte-identical default, classified in `conversation_disk_env.def`), build, `ctest`, add an A/B spec
   for the night queue, and record the result. Never drop a lead because reasoning says it will not help here ("our preset
   does not use that path", "attention is < 1%", "pcie-frac is 0", "large port"): test, never judge by reading. Only
   hardware this box does not have (two GPUs, CUDA sm_86) is parked, and it stays in LEADS.md.
   **Amended by rules 9-13 (owner, 2026-12-01/02):** testing every lead still holds, but what stays in code is decided by the verdict.
9. **Branch model (owner, 2026-12-02).** `dev` = everything coded: verified positives + untested + pending-retest switches, all
   default off; it is the test tree and the work line. `positives` = Strata v0.2.24 + only verified positives (checked by
   `tools/pancake/positives_check.py`); it becomes `main` after it builds and passes `ctest` on the box (normal merge commit, backup
   tag first, never force). `main` is not touched until then. `port/v0223` is the port session's: never touch it. Everything else is
   an annotated tag `archive/<name>-<date>`. **Nothing is deleted (branch, tag, worktree) until the owner has reviewed that everything
   is ported to `dev`; then the owner decides what goes.** MOD_PLAN.md top ("WHERE IS WHAT", "PLAN: NEXT STEPS", Port tracker) is the
   map: update it in the same commit as any branch change.
   **Base since 2026-12-02 night (owner; the `dev` part is SUPERSEDED by the v0.2.27 lines below; the `main`/`positives` part held until the release and is SUPERSEDED since the delivery of 2026-12-08: `main` = `positives-v0227` = the v0.2.27-based release, equal trees; the old `positives` branch is still the v0.2.24 line):** `main` and `positives` = Strata v0.2.24 (upstream tag `v0.2.24`) + our additions (the port `port/v0224`, merged into the old lines by merge commits, no force); `dev` is still the v0.2.23 lineage until the dev cutover (`dev24`, pending the box build and tests). Upstream tracking: `git fetch upstream --tags`, then a normal merge of the new upstream tag into the base line (never a rebase of published branches).
   **Branch model 2026-12-05..07 (owner; heads change, read `git ls-remote origin`; heads below are of 2026-12-07):**
   - `dev-v0227` = THE work line and test tree: everything coded, default off, base upstream v0.2.27. All task branches merged into it (merge `8c310a3a8`, 2026-12-07, on top of the ROCm resolver merge `f74cdba96`), plus later docs and code-sync commits. Backup tag `backup/dev-v0227-pre-consolidation-20261207` -> `f74cdba96`.
   - `positives-v0227` (`38228fb10`) = v0.2.27 + verified positives only.
   - `release/v0227-rc1` (head `4cf97b940`, tree `1d158954233d4c0742b187d95fc67e294a5bf585`) = THE release candidate (the owner kept this branch, 2026-12-07): `positives-v0227` + the IQ3-ECAP profile removed (IQ3_S history gate -4.7 pts [-8.7, -0.7]) + the six Qwen3.6/Ornith switches hunk-ported default off (PF_GROUPED, REQUANT_DOWN, ATT_GROUPED, FA, FA_HEAVY_FIRST, FA_FAST; `STRATA_Q36_FA_LAZY` and the other dev q36 switches left out) + L11 (`STRATA_HIP_RAW_BUFFER_WEIGHTS=2`) enabled in the three shipped presets on the owner's explicit order (exact, bitwise parity PASS, no end-to-end verdict: documented as owner-ordered). Backup tag `backup/rc1-168f48919`. It is verified on the box only after the rc verification stages (build, host tests, no-regression) pass.
   - Task branches `port/v0227-{testv2,q20,kernels,quality,qwen4,inkling,mmq,prefill,rocm102}`: merged into `dev-v0227`, kept, not deleted; the owner decides cleanup (archive tags `archive/<name>-<date>` first).
   - UPDATE 2026-12-08: DELIVERED: `main` and `positives-v0227` have EQUAL trees (the v0.2.27-based release; heads in README 'Status and roadmap'); backup tags `backup/main-pre-v0227-20261208`, `backup/positives-v0227-pre-20261208` and the later `-pre-q4env-` / `-pre-status-` pairs hold the previous heads. Before the delivery: `main` (`b92b3cc6d`) and `positives` (`2f64dca91`) were the v0.2.24 line with EQUAL trees (`c894595e0`); `positives` is still that line. `positives` is an ancestor of the rc head; `main` is not (same tree, other history).
   - UPDATE 2026-12-08 evening (sixth push): `main` MOVED TO THE UPSTREAM v0.2.29 BASE: `main` and the new branch `positives-v0229` have EQUAL trees (`9c5f8334a35e46bc8b08419d281df42daf369c19`; heads in MOD_PLAN section 0 STATE block and `git ls-remote origin`); backup tag `backup/main-pre-v0229-20261208f`; `positives-v0227` stays as the v0.2.27 line. The work line moves to `dev-v0229` (dev-v0227 ported onto v0.2.29: NOT done yet; until it is pushed, `dev-v0227` stays the work line). Owner scope for the branch cleanup (2026-12-08): remove every branch except `main`, `positives-v0229`, `dev-v0229`, only after that port and a full bundle backup; tags stay; nothing is deleted yet and each deletion batch is asked first (rule 16).
   - **Release promotion procedure (all steps only after the rc verification verdicts, the owner's yes and a fresh `git fetch`; never force; push nothing if any head moved):** (1) record the heads of `origin/main`, `origin/positives`, `origin/positives-v0227`, `origin/release/v0227-rc1` and the tree of main and positives (must be equal); (2) backup tags on the old main, positives and the rc head, pushed; (3) `positives` = fast-forward to the verified rc head (normal push); (4) `main` = ONE same-tree commit made with `git commit-tree <tree of the new positives> -p origin/main` (no merge of histories), normal push; (5) fetch again and check that tree(main) = tree(positives) = tree(rc head) and that nothing else moved; (6) the MOD_PLAN branch map is updated in the same pass.
10. **Positives only on main/positives; losers only as findings.** A tested BAD / MUDDY / flat / not-confirmed switch is NOT kept as
    code on `dev` or `positives` (unless the owner asks for a retest, as with the not-confirmed rescreens recovered 2026-12-02): it stays
    as its ledger row + LEADS/MOD_PLAN verdict + the archive tag. UNTESTED coded switches stay on `dev` (default off) until tested.
    **Never remove or exclude a coded untested flag without a real test verdict AND owner review** (owner, 2026-12-01). **Owner click 2026-12-07:** the tested-flat/negative switches `STRATA_Q36_FA_LAZY` and `STRATA_GPU_POWER_PROFILE` came into `dev-v0227` with the task-branch merge and stay there (default off, not in the release) until the final cleanup; nothing else of that kind may enter `dev`, `positives` or `main` without asking.
11. **Lossy switches may become default-on only if they pass BOTH gates** (`quality_gate.py` token forcing and `task_gate.py`) in
    the final comparison on the `positives` build (owner, 2026-12-01). The MTP drafter stays OFF by default; an install-time probe on a
    new system decides per system (owner, 2026-12-01).
12. **Consolidation and parallel agents.** Port/consolidation work (no testing) runs from the Windows PC side; one clone, one remote.
    Each agent works in its own git worktree on a `dev-port-*` branch off `origin/dev`, pushes only that branch, and writes a fragment
    under `bench/results/<date>-untested-consolidation/fragments/`; the coordinator merges into `dev` and edits the three docs and
    `plan.html` (agents never edit them in parallel). Remove a worktree only when its branch is merged and the owner has agreed. No new
    repositories, clones or scratch worktrees outside `repos/`. A head is pushed to `dev` only after a REAL CPU-only configure AND a
    real HIP gfx1100 configure (ROCm 6.2 SDK clang, `STRATA_ENABLE_HIP=ON`, `CMAKE_HIP_ARCHITECTURES=gfx1100`) both say "Configuring done" and "Generating done"
    (a CUDA-only PC check does not exercise the HIP CMake blocks; `dev_merge.py` once hollowed HIP-only blocks).
    **Since 2026-12-05: one task = one branch** (`port/v0227-<task>`, one worktree under `repos/`, push only that branch; prefer commits on an existing integration branch); **no new branch, tag or worktree without telling the owner why and asking** (owner 2026-12-05 and 2026-12-07: `release/v0227-rc1` was pushed without asking; the owner kept it as THE rc branch). The dev push of `8c310a3a8` skipped the configures once (2026-12-07) and was repaired by a build-check agent: both configures passed on `dev-v0227` `8c310a3a8` and on the rc head. A head that touches no engine/CMake file (docs, AGENTS.md) still names the check in its commit message.
    **Windows recipe for the real configures (CMake root is `engine/`):** CPU-only: the normal configure with HIP off (MSVC or Ninja). HIP gfx1100 with the ROCm 6.2 SDK (`C:/Program Files/AMD/ROCm/6.2`): set the environment `ROCM_PATH` and `HIP_PATH` to that directory and `HIP_PLATFORM=amd`; pass `-DCMAKE_C_COMPILER` and `-DCMAKE_CXX_COMPILER` = the ROCm `clang` / `clang++` too (otherwise CMake says it "mixes Clang and MSVC"), `-DCMAKE_PREFIX_PATH='C:/Program Files/AMD/ROCm/6.2'` (for `find_package(hip)`), `-DCMAKE_HIP_COMPILER=<ROCm clang>` and `-DCMAKE_HIP_COMPILER_ROCM_ROOT=C:/Program Files/AMD/ROCm/6.2`, `-DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1100`; tests ON (`-DSTRATA_BUILD_TESTS=ON`). Measured 2026-12-07: CPU configure about 60 s + 10 s, HIP configure about 55 s + 11 s.
13. **Every claim of "all positives ported" needs the code and the docs.** Compare by CONTENT and names (`git grep` of `STRATA_*`
    names code-only, excluding `plan.html` and docs) AND read the ledger/MOD_PLAN/LEADS/README of the source branch or tag for the
    tested/untested status, including the tests, specs and raw results; a ledger POSITIVE row alone is not enough, and a spec or
    result file without a ledger row means the item WAS run.
14. **Promotion pipeline (owner, 2026-12-02): after `main` has the latest optimised version, screen the new flags and promote the
    winners.** Order: (a) the optimised `positives` tree is validated on the box (build + `ctest`) and goes to `main` (backup tag, normal
    merge, never force); (b) immediately afterwards the box starts screening the new coded flags that live on `dev` (the untested and
    pending-retest switches, stages `s_recover_*` and `s_untested_*`, per the Flag testing protocol: screen, rescreen, gates for lossy
    ones, fast-regime rows only); (c) every flag that is positive and gated is pushed into the performance branch (`positives`,
    the branch that carries the verified optimised version) with its ledger row and spec, and `main` is advanced from it by the same
    verified procedure (box build + `ctest` of the new `positives` head first). **ONLY positives are pushed (owner, 2026-12-02):** a flag
    enters the performance branch and `main` only with a POSITIVE verdict from our own screen + rescreen (and both gates when lossy);
    untested, inconclusive, MUDDY, flat and BAD flags are never pushed, and `dev` is never merged wholesale into `positives` or `main`
    (cherry-pick the positive flag groups only). Tested non-positive flags are not promoted (rule 10). Each promotion is one commit per flag group, with the MOD_PLAN "WHERE IS WHAT" and Port tracker updated in the same
    commit. (If "performance branch" should be a different branch than `positives`, the owner will say so; until then it is `positives`.) **Update 2026-12-07:** the release follows the promotion procedure of rule 9 (positives fast-forward, main same-tree commit); the base of the lines is v0.2.27.
15. **Testing rules (owner, 2026-12-04..07).** They complement the Flag testing protocol below; where they differ, these win for new tests.
    a. **Decision-grade testing (2026-12-06).** The owner needs a keep/drop view per functionality, not 100 tests: ONE screen (default against feature; short, edit, long; 2-3 starts; its own late base as the noise), KEEP-CANDIDATE only if the best case is >= +2% DECODE or >= +2% PREFILL (prefill bar lowered from +10% to +2% by the owner on 2026-12-07; decode bar lowered from +5% to +2% by the owner on 2026-12-10/11; a decode delta is read only from a same-state pair, because the draft-mode lottery makes plain means unreliable: see MOD_PLAN), no case is worse than -3%, and the gain exceeds the measured noise floor of that case; a best prefill gain of 1.5-2% is BORDERLINE (listed, no stage unless exact and cheap), else DROP: write the row and stop (an effect below the screen's noise is a DROP, not a reason for more stages). A KEEP-CANDIDATE gets ONE confirm (n=3 paired) and, if lossy, ONE quality check (the task gate decides; KL numbers are raw information); exact (E0) winners get parity once. Never a second confirm; a history gate only if the first gate is inconclusive. Screen first, gates second (2026-12-04); screen plus at most ONE follow-up test per feature; extra stages are HELD, not deleted. Do not cut or hold tests to hit an hours target: make them faster by redesign (owner 2026-12-06).
    b. **Check the backlog first (dedupe gate, 2026-12-06).** Before any lead is coded, specced or queued, and in every agent brief, check and state with row ids: `LEADS.md`, `TEST_LEDGER.md` (T-ids measured, flat, never run), `MOD_PLAN.md` (queue, held, kill-by-bound), the code (`git grep` / `git log -S<switch>` on `dev-v0227` and the `port/*` branches), the box (`results/`, `stages.txt`, `stages.held.txt`, specs) and the state log. Coded but never run = wire a spec, do not recode; an agent that finds the lead done reports SKIPPED with the row id.
    c. **Keep queued stages (2026-12-06).** Do not hold stages the owner queued (nbft-q4-p2, nbft-q4-p1, pfnoise-ft-q4, nbq36pf27-orn) without a fresh reason; report their known caveats (inert arms, NaN-prone K=3 + 64K config, PF_GROUPED overlap) with the result. Owner click 2026-12-06: `nbft-q4-d1` is replaced by the reduced copy `nbft-q4-d1r` (arms fastdec0 and hcsplit0, base injected from the stored baseline when it passes); the old line sits in `stages.held.txt`, nothing deleted.
    d. **No removal without a verdict AND owner review** (rule 10); tested flat/negative switches already on `dev` stay until the owner decides (`STRATA_Q36_FA_LAZY`, `STRATA_GPU_POWER_PROFILE`: kept by owner click 2026-12-07).
    e. **Testing v2 tooling (`tools/pancake/dg/`, branch `port/v0227-testv2`, merged into `dev-v0227`) is the way new tests are prepared:** a feature card (`card.schema.json`, `card.py`, `cards/`: arms, cases, owner rule, kill criteria, proof regexes) instead of a bespoke stage script; `preflight_v2.py` = static L0 preflight before any stage (no GPU: engine-read env, ROCm 10.2 root, proof regexes tested against a known-good log of the same build, post-check path, preset/venv/pack files, shim whitelist, disk/RAM floors, script-dir size with the TRANSITIVE `rd_patch` walk, see Box operations); `dg2.py plan` (ladder L0-L4, minutes and budget); `bs_store.py` = the baseline store with rules R1 ROCm 10.2 only, R2 clean (fast, non-discarded) starts only, R3 a Qwen4 non-finite start is rejected, R4 IQ2_XS decode baselines rejected until the driver validation marker exists, R5 long-context decode refused unless `--allow-noisy`; a stored baseline is used only with exe sha1, preset, env, ROCm 10.2 and cases matching AND a canary start within tolerance (owner 2026-12-07: stored baseline + one canary, any mismatch = fresh base); canary standard = Qwen3.6 (default, 64K prefill 641.0 +-1%) and Ornith (32K 82 +-3%) only; one JSON record per result (`record.schema.json`, `render_ledger.py`). Status: the MEASURED saving is 19-22% of box time (not the 50% of the first estimate); the preflight, cards, records and the store are the validated part; the new driver's early-abort/early-redo part is NOT adopted (ftval2 and ftval3 failed the acceptance rule: aborts threw away whole slow loads, then a kept slow anchor start made a PROMOTE arm MUDDY); the fix (an anchor or base arm with a slow load is redone up to twice, then marked INCONCLUSIVE-REGIME) is validated by a short stage before any stage uses it.
16. **Ask, do not assume (owner, 2026-12-05/07).** Every decision for the owner goes through `AskUserQuestion` (clickable options, a recommended first choice, estimates labelled), never a prose list. A new branch, tag or worktree, a tested non-positive switch entering `dev`/`positives`/`main`, a hold of a queued stage and any removal are such decisions. "Re-read AGENTS.md and the memory" from the owner means: list your slips, fix them, say so briefly.
17. **Port conflict rule (owner, 2026-12-08).** On every port onto a newer upstream, when our code and upstream's cover the same ground: if THEIR version is faster keep theirs, otherwise keep ours; split results: try a hybrid; the winner is decided by a PAIRED BOX MEASUREMENT (theirs / ours / hybrid), never by reading; the quality gates still apply to the winner; the verdict goes into the manifest field `upstream_status` and a ledger row (first case: upstream `STRATA_RDNA23` against our Qwen4 nofp8 / tuned table / `--prefill 8192` / hcdown).
18. **README chooser screenshots (owner, 2026-12-08).** The README shows ONE screenshot of the generated tier chooser (`tier-chooser.html`) for EACH model pack on RDNA 3, the measured card (`docs/media/tier-chooser-<engine>.png`, placed under that model's block in 'Pick your tier'; the Flash-Next packs IQ2_XS / IQ3_S / Q2_0 each get one). A new pack gets its screenshot in the same commit that adds it to `terminal/data/install-tiers.json`. Whenever the tier data or the chooser page changes, regenerate them with `python tools/pancake/shot_tier_chooser.py` (headless Chrome or Edge + Pillow; writes only `docs/media`) and commit the PNGs with the change; `python tools/pancake/shot_tier_chooser.py --check` (exit 1 when a screenshot is missing or older than the data or the page) runs before every push that touches the tier data. Never edit a screenshot by hand.

## Where the truth lives

- `MOD_PLAN.md`, `TEST_LEDGER.md`, `LEADS.md` - see the rules above.
- `README.md` - reader-facing: measured results (section 2), how it works, switch census (section 6), build/run
  (section 8), credits (section 9).
- Raw evidence: `bench/specs/`, `bench/results/<date>-<name>/`, `pancake-docs/research/bench/` (result archives, run
  scripts, night-queue logs), `bench/quality/`, `bench/prefetch/`.
- `docs/` is inherited upstream; the kept shared references are `docs/QUANTS.md`, `docs/AI_REFERENCE.md`,
  `docs/DETAILS.md`, `docs/AMD_HIP.md`, `docs/MODELS.md`.

## Layout

- On the v0.2.27 lines the paths below move: `src/`, `include/` -> `engine/src/`, `engine/include/` (e.g. `engine/src/core/conversation_disk_env.def`), `serve/` -> `terminal/serve/`; `tools/pancake/`, `bench/`, `configs/pancake/` are unchanged (checked 2026-12-07).
- `src/`, `include/` - the C++ engine (CUDA/HIP/SYCL/Metal). `src/program/generate.cpp` holds generation, scheduling
  and cache decisions; `src/core/verify.cpp` the verify/combine path; kernels under `src/kernels/{cuda,cpu}/`.
- `src/poly/` - the second engine, `strata-poly` (CUDA only): long-context path with q8 KV and a conversation disk
  cache.
- `serve/` - Python server: OpenAI and Anthropic APIs, agent loop, loop guard, conversation cache, tool parsing.
- `strata.py`, `strata_cli/`, `strata_control/` - the `strata` terminal; `apps/` - desktop app and Node host
  (inherited).
- `configs/pancake/` - serving presets; `bench/specs/` + `bench/results/` - A/B specs and evidence.
- `tools/pancake/` - the measurement suite (A/B, quality gates, night queue, TTFT, profiling).
- `tools/pancake/box_chains/` - the Linux-box chains and their tools: `sweep.py` (arms, triage, two-run rule),
  `sweep_candidates.json` (registry: measured / untested / backlog / pruned), `retest_groups.json`, `bench-sweep.sh`
  (screen and rescreen), `bench-retest.sh` (gates), `bench-final-us.sh` (stock against updated), `bench-sched.sh`
  (scheduler: freezes the AA shell, runs one chain), `run-queue-us*.sh` (sequencers; the highest number is current),
  `bench-updatedAA.sh` (first upstream benchmark), `bench-exact.sh`, `bench-diagUS.sh`, `chainT-decide.py` (two-pass
  decision), older `win-chain*.sh` / `*tail-chain*.sh`. Strata-rdna3 files (`bench-updatedRD.sh`,
  `bench_updatedRD_conf.py`, `bench-rdgate.sh`, specs 250-252) are history: RD is paused.
- `tools/pancake/apply_triage.py`, `flag_diag.sh` / `flag_diag.py`, `host_tune*.sh`, `os_tune.sh` - apply per-flag
  verdicts to the shipped tuned-flags files, per-flag hardware diagnostics, host tuning (read-only checks).
- Shipped per-hardware flags: `terminal/data/tuned-flags.json` (read by `terminal/strata_control/tuned_flags.py`;
  applied at start; `STRATA_TUNED_FLAGS=0` or `--no-tuned-flags` turns it off); status page `/status`
  (`terminal/serve/status_page.py`, `terminal/serve/web/status.html`).
- On the branches `updated-strata` and `main` the upstream layout applies (`engine/` for the C++ engine, `terminal/`
  for serve, CLI and web); the paths above (`src/`, `serve/`) are the pancake line's. `README-PANCAKE.md` (branch root,
  per ported item: what, files, ledger ids, credits) lives on `updated-strata` and `main` only.

## Branches

- **Current model (2026-12-07): see rule 9 (`dev-v0227`, `positives-v0227`, `release/v0227-rc1`, the `port/v0227-*` task branches, `main`/`positives-v0227` = the delivered v0.2.27-based release since 2026-12-08 (the old `positives` = v0.2.24 line), backup tags `backup/dev-v0227-pre-consolidation-20261207` and `backup/rc1-168f48919`). The 2026-12-02 model below is SUPERSEDED for the work line and the base; the rules about deleting nothing hold.**
- **Model of 2026-12-02 (superseded in part): `dev` (everything coded, work line), `positives` (verified positives only, future `main`), `main`
  (untouched until `positives` is validated on the box), `port/v0223` (port session, never touch), `port/v0223-leads` (box results
  until the pending tests finish), `updated-strata` and the temporary `dev-port-*` / `dev-recover` / `dev-untested` branches (merged
  into `dev`, then removed only with the owner's yes). All other former branches, including `NetworkPancake` (deleted 2026-12-02 by the
  owner), exist as tags `archive/<name>-<date>`; restore with `git branch <name> <tag>`.** The bullets below describe the older line and
  are kept for history.
- `port/rdna3-decode` - OUR WORK LINE (old line, now tag `archive/port/rdna3-decode-2026-12-01`) (the pancake tree: engine work, specs, raw results in `bench/results/`, the
  three docs, `plan.html`). New work starts here and merges back here. The name is historical; it is not the
  Strata-rdna3 repo.
- `main` (fork rocktboy1982/pancake-strata) = `updated-strata` (upstream Strata v0.2.16 plus our hand-ported commits)
  plus MOD_PLAN.md, TEST_LEDGER.md, LEADS.md, plan.html, README.md (stock-against-updated comparison) and
  README-PANCAKE.md. It holds no `bench/results/`: ledger archive paths resolve on `port/rdna3-decode`. Only normal
  fast-forward commits, never force. The previous main is kept as `main-backup-2026-11-20`.
- `updated-strata` - the upstream-Strata port on v0.2.16 (worktree on the PC, push origin; the box queue uses it, do not change it).
  `updated-strata-v0.2.17` - the same port reduced to the tested arm, on upstream v0.2.17 (worktree `pancake-strata-v0217`; first commit = snapshot of the tag
  without workflow changes, real history on the local tag `updated-strata-v0.2.17-realhistory`). `updated-strata-rdna3` - the
  Strata-rdna3 port, published and paused. `NetworkPancake` (research docs only, no code) was deleted 2026-12-02 by the owner; tag `archive/NetworkPancake-2026-12-02`, docs copy in `C:\Users\iancu\NetworkPancake\`.
- Topic branches (`dev/*`, `work/*`, `feat/*`) as before. Run `git branch -r` and read `MOD_PLAN.md` before assuming a
  switch or feature exists. The push token has no `workflow` scope: keep `.github/workflows` as on the remote.

## Build

HIP (Linux/ROCm; the benchmark platform):

```sh
cmake -S . -B build-hip -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100
cmake --build build-hip --target strata -j2
```

CUDA:

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86-real
cmake --build build-cuda --target strata strata-poly -j8
```

- On the v0.2.27 lines the CMake root is `engine/` (`cmake -S engine -B build-hip ...`); the commands above use the old root. The Windows HIP configure recipe is in rule 12.
- Add `-DSTRATA_BUILD_TESTS=ON` to build the test targets.
- `-DSTRATA_KV_FP8_BUILD=AUTO|ON|OFF` (q4_lite geometry, `-DSTRATA_GEOMETRY=q4_lite` or the standalone q4-lite target; default AUTO; dev-v0227 since dbb0d1ede, ledger T-2298): whether the compile-time `STRATA_KV_FP8` code (the optional `--kv fp8` KV format) is compiled in. AUTO = OFF when every HIP arch is gfx1100, gfx1101 or gfx1102 (RDNA3 has no FP8 matrix cores; the removal gave +18.8% short / +28.7% edit decode on Qwen4, T-2280), ON for every other arch, GPU backend and geometry; `ON` restores `--kv fp8` on RDNA3, `OFF` drops it anywhere. With OFF, `--kv fp8` is rejected with a reason. A q4_lite rebuild of dev needs commit 7b99c0921 (expert.hpp geometry constants) or it does not compile.
- `-DSTRATA_MMQ=ON` (HIP only; default OFF; owner re-decision of T-1942 on 2026-12-07, ledger T-2297): builds the restored llama.cpp DENSE MMQ path (library `strata_mmq`, 16 sources) so that `STRATA_DENSE_MMQ=1` works (lossy, int8 activations; default off at run time as well). CPU and gfx906 compat builds refuse it with a FATAL_ERROR. The guard allow-list is the 35-file `DENSE_MMQ_FILES` list in `tools/check_no_mmq.py`: `check_no_mmq.py --sources` fails on any other tracked MMQ / ggml-cuda file, `--ninja` fails if a build graph names an MMQ source outside the list (a default build must name none), and the ctest `no_mmq_symbols` / `no_ggml_symbols` get `--dense-mmq-allowed` only when the `strata_mmq` target exists (`libstrata_kq` and `strata_kq.dll` still fail). The expert MMQ code, MMQ_LINEAR and PF_SWIGLU_Q8 stay out of the tree.
- Keep the conventional `build-hip` / `build-cuda` directory names: `tools/pancake/test_phase.sh` rewrites preset
  paths to `/build-hip/`.
- CMake fetches the pinned llama.cpp revision; for an offline build pass `-DSTRATA_GGML_DIR=<checkout>`.
- Never enable CUDA and HIP in one build. `strata-poly` is CUDA-only.
- Windows: the documented path is CUDA (README section 8 (recipe: MOD_PLAN.md section 10)). `build_matrix.sh`, `abtest.py` (reads
  `/proc`), `test_phase.sh`, `night_queue.py` and the other `.sh` gates are Linux-only; use WSL for measurement work.

## Tests

C++ (build `strata_tests` first):

```sh
cmake --build build-hip --target strata_tests
ctest --test-dir build-hip -L cpu --output-on-failure     # no GPU or model files needed
ctest --test-dir build-hip -L gpu --output-on-failure     # needs the card alone
ctest --test-dir build-hip -L model --output-on-failure   # needs model fixtures
```

- The documented full-suite command excludes two known environment failures:
  `ctest --test-dir build-hip --output-on-failure --timeout 60 -E '^(ple_parity|platform_memory_test)$'`
  (`docs/AMD_HIP.md`).
- A CPU-only test missing from `_strata_tests_cpu` in `CMakeLists.txt` silently gets the `gpu` label and never runs
  in `ctest -L cpu`. Add it to that list (the Phase 17 review caught `defer_auto_test` this way).
- `tools/pancake/build_matrix.sh --tests hip-tests` builds every test executable and runs `ctest -L cpu`; `--head`
  builds the committed HEAD from a detached worktree, so other sessions' edits cannot break the check.

Python (fake servers/engines; no GPU and no downloads):

```sh
python -m pytest -q tools/pancake/test_<name>.py
python -m pytest -q serve/test_<name>.py
python -m unittest serve.test_<name> -v        # serve tests are unittest-style; pytest also runs them
python -m pytest tests/terminal
```

- `conftest.py` redirects `APPDATA`/`LOCALAPPDATA`/`XDG_*` to a temp dir so tests never touch the real user config.
  Do not bypass it.
- Some tool e2e tests skip while a real engine/server is running; a skip is not a pass.
- `apps/host`: `npm install && npm test` for the Node host/UI tests.

## Measurement rules

- Never benchmark while other work uses the machine (agents, builds, another server). `abtest.py` waits for a quiet
  machine, marks noisy runs and repeats them; it refuses to start beside a running engine/server (exit 3).
- Judge speed changes only by paired A/B, never one run:
  `python tools/pancake/abtest.py SPEC.json --out bench/results/<day>-<name>.jsonl`. Run 1 is warm-up and is
  discarded; keep the second pass. Screen and rescreen of single flags follow the FLAG TESTING PROTOCOL below (owner,
  2026-11-20; it replaces the old rule 'drop if any case is below -3%': that rule dropped flags that had a big gain on
  one case). Whole-set confirms (stock against shipped set) use the bar >= 2% end to end (>= 3% for lossy), start with
  `--tier screen`, confirm with `--block 3 --warmup 1 --outlier robust --reclaim-max 3 --reps 5` (owner, 2026-11-16:
  5 reps, not 9; 9 reps made the night confirm round 10+ hours).
- Lossy arms also need `tools/pancake/quality_gate.py` (token forcing); for close variants use
  `tools/pancake/task_gate.py` (KLD/top-1 agreement alone does not predict task score).
- Before any A/B, run `python tools/pancake/spec_lint.py` against `bench/specs/`: it flags arm `STRATA_*` env keys and
  `--flags` that this fork does not read (a 2026-11-12 audit dropped `STRATA_MTP_DRAFT_ALL` from spec 34 as an inert
  arm this way). An arm that is not in `conversation_disk_env.def` or parsed in `generate.cpp`/`serve` is a no-op, not
  a test.
- Specs live in `bench/specs/`; raw results go to `bench/results/<date>-<name>/`. Every run (including no-gain and
  aborted ones) gets a row in `TEST_LEDGER.md`; a result that changes a decision updates `MOD_PLAN.md` (sections 3-5).
  Daily presets can differ from engine defaults by owner decision.
- GPU-heavy plans run through `tools/pancake/night_queue.py` (plan in `night_queue_plan.json`; `--dry-run` first) or
  `tools/pancake/test_phase.sh` on a quiet night, not during the day.
- The tools parse the engine's own log lines (prompt/decode tok/s, park/restore/skip). Do not remove or reword them
  without updating `tools/pancake/`.

## Flag testing protocol (owner, 2026-11-20) - applies to every flag test

Why: on 2026-11-19/20 flags were dropped on one noisy run, on text differences and as part of a bundle (ledger T-1002,
T-1003). These rules came out of that. Each flag is judged on its own numbers.

1. **Individual, never batches.** One arm per flag (`minus-X` for a flag the preset sets, `plus-X` for an off-by-default
   one; a flag whose preset value equals the engine default still gets the arm that flips it). A bundle result (whole
   preset, spec 250 `updated`, a whole-arm gate) never adds or removes a flag; it only triggers per-flag arms.
2. **Screen = run 1 of every flag**, one rep, cases short, edit and long 64K (prompt and decode). Blocks of at most 4 arms with a base start after every 2 arms
   (`updated`, a, a, `base-m1`, a, a, `base-late`; one warm-up start per slice; T-1006): every arm is judged against the MEAN OF THE TWO BASE STARTS AROUND IT, never against
   a base from the other end of a block or run. Drift guard = 5% on the LAST request of each case between those two bases (a pair up to 8% passes only when both
   bases show the same box state: long-prompt prefill within 12%); an arm whose pair disagrees is INCONCLUSIVE (never DROP or KEEP) and runs again alone (queue
   `rerun1`), there is no whole-block re-run. The box switches between a fast and a slow state for 10-15 min at a time (prefill -30%, decode -5..-12%); nothing in the
   harness can prevent it, so only the local base pair is trusted. Cause (T-1006): the pack (33 GB) is evicted from the page cache (60 GB RAM, engine 39 GB), the slow
   start reads it from the SSD at 0.45 GiB/s instead of 1.2 GiB/s. A base start in that state (engine log load rate < 0.8 GiB/s or cold 64K prefill < 1800 tok/s) is followed by a
   120 s idle pause with the pack read into the cache and runs once more (REGIME-PAUSE in the log); an arm is never judged against a base from the other state.
   Prevention (T-1006): `ABTEST_PREREAD=1` (set by the queue scripts, default 0) reads the model files of the config (`--pack` dir, `--native`, `--ple-gguf`) sequentially into the page cache
   before EVERY engine start and before the quiet gate (`PREREAD` lines; skipped at >= 95% cached; 90 s cap); the pause stays the fallback.
   `ABTEST_PREREAD=1` did not change the load (the engine pins its 33 GiB arena before it reads the file, which evicts the pre-read: TEST_LEDGER.md T-1006); `ABTEST_PREREAD=2` replaces it with a prefetch beside the engine's own load (`PREFETCH` lines, never more than 4 GiB ahead of the engine's reads, stops at `ready: http`).
3. **Classify by per-case effect (gain of having the flag ON):** HIGH = any case >= +2% even if another case is
   negative (short -1% with long +10% is a big gain on a case); LOW = best case above 0% and below 2%: not retested this
   round, goes to the backlog file; NEGATIVE = every case <= 0%: an off-by-default flag is NO-GAIN and dropped, a preset
   flag (having it ON hurts) is rescreened once before anything is removed.
4. **Rescreen = run 2, only for HIGH (and HURTS preset flags).** Independent (other seed, other block neighbours). The
   verdict comes from runs 1 and 2 together (effect = mean, spread = difference): KEEP (benefit above 0% in both runs on
   the carrying case), OPTIONAL (a case >= +10% and a case <= -3% in both runs: opt-in, listed under `optional` in the
   tuned-flags file, not default), MIXED (gain repeats but a case lost >= 3% in both: nothing ships), RETEST-GATE (lossy,
   two-run mean >= 3%: quality gate before it ships), DROP (run 2 does not repeat the benefit, or both runs <= 0%),
   INCONCLUSIVE (drift only). There is no separate 3-rep confirm stage. One run 1 below the bar is never a reason to
   remove a shipped flag.
5. **Priority:** highest gain first; low-gain flags wait in the backlog (`us-backlog-low.json`, `us-backlog.json`).
   Switches that cannot act in this build (hardware this box does not have, aliases) are the only ones never tested;
   everything else is tested or in the backlog, never judged by reading (rule 8).
6. **Exactness is not judged by text.** On this model plain Strata against itself gives different text in every run:
   'text differs' is never UNSUPPORTED. Judge exactness with the bitwise parity ctests; no result if they are 'Not Run'.
7. **Arms = their flags + ours added, never override.** When benchmarking a project's own default config (stock Strata,
   Strata-rdna3), the arm starts from that config exactly (all env and args, their values, their sampling); only what
   they do not set is added. Where our value differs it runs as a separate arm. Substitutions forced by a model file
   (IQ2_XS instead of IQ3_S, `--mtp-q4 proj` for a small head) are logged as `CONFIG SUBST` with the reason.
   For this fork's `main`/`positives` copy: the fork's setup applies the exact pancake profile by default (opt out: `--profile stock`;
   a stock arm is the preset `flashnext-iq2_xs-v0223-stock-hip.json` or setup with `--profile stock`); the stock Strata setup of upstream
   is untouched; lossy switches stay opt-in.
8. **Stock Strata appears only in the final comparison** (5 reps, `--block 3 --warmup 1 --outlier robust
   --reclaim-max 3`, exact and lossy, short / edit and long 10K / 32K / 64K / 100K, with the quality gate). No stock arm
   inside flag screens. Strata-rdna3 tests are stopped (owner, 2026-11-20); its branch stays published, paused.
9. **Gates:** `quality_gate.py` for lossy arms, `task_gate.py` for close variants; a gate that rejects a whole arm does
   not remove a flag; attribute with per-flag arms. A gate result is 'no measurable loss', not proof: the default task
   set scores 100% on our base (T-819).
10. **Save results as they come.** Commit and push the raw rows of every flag block (a loop copies new result files from
    the box to `bench/results/<date>-flag-tests/` every 5 min and pushes); results also live on the box under
    `/home/dan/auto-runs/`. Every run still gets a ledger row; large files (> 1.5 MB, engine logs, traces, build logs)
    stay on the box and the row names their path.
11. **Owner order 2026-11-21:** `--lookup-max-t`, `--adapt-every` and `STRATA_PIN_BY_NEED` are removed from the shipped default configs (optional / not default, `optional` in the tuned-flags file; T-1020); start presets are default and turbo (`flashnext-iq2_xs-turbo-hip.json`, a DRAFT until the turbo-build step at the end of the queue), both raced against stock at the end.
12. **Rigorous re-test before dismissal (owner 2026-11-21).** A flag whose result is not trusted is never dismissed: UNTRUSTED = a run whose arm start or a base start was in the SLOW box state (cold-64K prefill < 1800 tok/s or pack load < 0.8 GiB/s) or drifted, two runs more than 10 points apart with opposite sign on a case, or fewer than two clean runs. The RIGOR step (`sweep.py rigor-select`, queue `run-queue-us15.sh`, tags `usSR-*`, T-1021) measures such a flag again, the arm against the base in the SAME regime: three independent blocks (ABBA: forward, reverse, forward; other neighbours), >= 3 clean pairs per flag, every start preceded by an idle of >= 120 s (`ABTEST_SETTLE_MIN_S`) and the regime canary (`--regime-all`: a slow start is discarded and redone, counted invalid; a pair counts only when arm and both bases started fast), cases short / edit / long 64K. Verdict from the paired deltas of the clean pairs: KEEP / ADD when the mean is >= +2% on a non-prompt case, >= 2 of 3 blocks agree in sign and no clean block is <= -3% on another case (otherwise MIXED, or OPTIONAL when a case is >= +10%); DROP only when >= 3 clean pairs show <= +0.5% on every non-prompt case or a loss >= 3% repeats; anything else is INCONCLUSIVE and is reported, never silently dropped. The KEEP rule of the screen is strict: >= +2% on the same non-prompt case in both runs. RIGOR writes `us-triage-rigor.json` (never merged over the screen verdicts) and `us-backlog-rigor.json` (what the ~6 h budget did not reach).
13. **One final round on the undecided flags, gates on the developed flags only (owner 2026-11-21).** After the LEFTOVER rerun1 there is exactly ONE more measurement round of <= 2 h box time (`sweep.py final-round-select`, queue `run-queue-us17.sh`, tags `usSRF-*`, T-1024): only flags whose verdict is INCONCLUSIVE or UNTESTED (a flag with a two-run KEEP / DROP / MIXED / RETEST-GATE is never retested), the arms lost to a block time limit first and never dropped, then by run-1 evidence; design for speed: the arm against the bracketing bases in the same block, 2 clean paired reps per flag (2 passes, ABBA), settle only after long runs (`ABTEST_SETTLE_AFTER_LONG_S=120`), the regime canary discards slow starts. Verdict from the pairs: KEEP / ADD when the gain is >= +2% on a non-prompt case in both reps (no clean pair <= -3% elsewhere), DROP when the mean is <= 0 on every case, otherwise INCONCLUSIVE and reported, never silently dropped; what does not fit goes to `us-backlog-rigor.json`. Quality gates (`quality_gate.py`, `task_gate.py` for close variants) run ONLY on OUR developed flags (the flags of the updated / turbo config that plain upstream Strata lacks, `sweep.py gate-dev-select`), lossy ones first, one gate per small group, attribution by per-flag arms if a group fails (a failed group never removes a flag by itself), <= 1.5 h, results in `us-gate-dev.json`. A screen block never ends with arms unmeasured because of its time limit: soft / hard limit + continuation block (T-1025).

## Box operations (Linux box 192.168.100.82, RX 7900 XT)

- NOTE TO OTHER SESSIONS (2026-11-27, from the box session): PRIORITY 1 is the port of the KEPT changes to upstream v0.2.23 (MOD_PLAN.md PRIORITY 1 holds the plan and the owner decisions, T-1182). Coding agents are running on the box. Branch `port/v0223` and the `wp1/*`, `wp2/*` branches are LOCAL on the box, not pushed yet. Owner order: the port moved to the D drive: worktrees in `/home/dan/clone-of-d/src/port-v0223/wt/` (the ones still in use move when their agent finishes), builds under `/mnt/pancake`; check out one worktree at a time (`checkout.workers=1`). The box will be needed for the build, tests and a four-build comparison: please coordinate in MOD_PLAN.md before queueing box jobs.
- HARDWARE since 2026-11-26: Ryzen 9 5950X (was 5700G), RX 7900 XT at PCIe 4.0 x16 (`0000:2f:00.0`). `/mnt/pancake` is a symlink to `/home/dan/clone-of-d/pancake-box` (NTFS), because `/` has only a few GB free; if the NTFS volume is dirty after a crash it does not mount (chkdsk from Windows, T-1030). The busy patterns must say `[c]lang\+\+`: `[c]lang` also matches a clangd language server.
- **Rules from the 2026-12-01 leads test (box waiter `leads-run.v3.sh` [OUTDATED: the live waiter is `leads-run.v4.sh` since 2026-12-05; see the 2026-12-07 rules below], stages in `stages.txt`):** judge only FAST-REGIME rows (cold 32K prefill
  >= 1780-2000 tok/s); an arm with < 2 fast rows is MUDDY, the harness verdict line is not trusted when the base drifts; screens are trimmed
  (base + one plus arm, edit + longdec32k), regime canary retry cap 2. Stage rc is not trusted: read the verdict files. Guarded stages
  (`qg*`, `tg*`) are no-ops without their `state/*.go` marker. No gate words (abtest, strata, ctest, ninja, cmake, clang, bench-,
  quality_gate, server.py, force_check, replay_turns, build.sh, smoke.py) in any ssh line or watcher: the waiter kills the running stage and
  orphans survive. Never `pkill -f` in an ssh line. Box scripts are LF and edited by temp file + `mv`. A build is "done" only after a real
  configure ("Configuring done") and a ctest that ran tests (guards in devbuild.sh / devctest.sh). Disk floor 25 GB free. Never record the sudo
  password (pass it on ssh stdin only when needed). After a box reboot: check `read_ahead_kb` = 128, sysctl from `/etc/sysctl.d/90-pancake.conf`, leftover processes, then start
  the waiter (runbook in MOD_PLAN.md "state of play and resume runbook").
- **Box rules 2026-12-05..07 (owner; they add to and correct the list above):**
  - The queue is `$D/stages.txt` (lines `name|quiet_min|command`), run by the waiter `leads-run.v4.sh`; markers `state/<name>.done|.failed`, `run.log`, `results/`; held stages live in `stages.held.txt` (move a line there with a comment, never delete). The waiter's own stage rc and the legends printed next to exit codes (for example `0 pass, 1 mismatch, 77 skip` in the kn27rb2 script) are NOT results: read the verdict files.
  - **ROCm 10.2 ONLY for every test and build** (`/opt/rocm/core-10.2`). One resolver: `tools/pancake/rocm_root.py` / `.sh` (`STRATA_ROCM_ROOT`, else the highest `/opt/rocm/core-X.Y`; a missing root or `libamdhip64` = one-line failure, exit 3); a harness that copies `abtest.py` alone must copy `rocm_root.py` too. Removing 10.0 from the box is planned (the box scripts `rocm10_check` / `rocm10_remove` are staged, not run) and needs the owner's yes; the `STRATA_HIPBLASLT_TUNING` pin to `gfx1100-hipblaslt-100401.txt` in some presets/arms is an open decision.
  - **rd_patch rule:** a stage script that goes through `rd_run` / `rd_patch` must live in its OWN small dir with no `$D/hl` references. `rd_patch` copies every `$D/<dir>` a stage names if any file there carries a build/env/rocm token, follows the `$D/...` strings inside the copied files up to 8 levels, maps a reference (even in a doc line) to the parent dir, and refuses a dir over 600 files or 40 MB. Incidents: `ftval1` and `pf27cmpo/q` failed in 1 s (the chain `pf27 -> hl/ft -> hl/ft/mem_policy.sh / packplan.py -> $D/hl`, 2052 files); fixed by the standalone dir `$D/pf27cmp/` (stages `pf27cmpo2/q2`). The preflight must follow the same walk.
  - **Runbook additions of 2026-12-07 / 08 (ledger T-2324):** (a) installer, helper and note files (a `qinstall --lines` file, a note) go OUTSIDE every dir a stage names: `rd_patch` scans EVERY file of a named dir (the `pfw2_lines.txt` incident, 1-second voids); (b) never `pgrep -f` a path that `rd_run` passes as `--expect` or INK_BIN (the watcher matches; use an anchored argv0 pattern plus `pgrep -x strata`); (c) never write the text `$D/hl` (or another big `$D/<dir>`) in a comment, header or note inside an `rd_run` stage dir; (d) generate specs that contain box paths ON THE BOX (`tp.py prepare`), not in Git Bash on the PC (MSYS rewrites `/home/...` to `C:/Program Files/Git/...`); on the PC use `MSYS_NO_PATHCONV=1`; (e) the slow-start regime floor must match the FIRST long case of the stage; (f) `qinstall --after NAME` inserts behind a named line without touching a running stage; (g) every text comparison needs a null (the same arm again), and a proof 'INERT' (rc 7) is not 'no gain'; (h) a proof regex is taken from a REAL log line of the same build.
  - **Insert-only queue edits:** take the edit lock (`hl/stages.lock`), use `qinstall.py` (one install per tag, backup `stages.txt.bak-<tag>`, `--undo` restores), never delete or reorder a line of someone else; hold = move to `stages.held.txt`.
  - **During a MEASURED stage only `ls` / `cat` / `tail` / `scp` on the box** (owner 2026-12-07): no python, no dry-runs, no lint, no ctest, no helper scripts; those run in an idle gap or on the PC. The gate-word rule (above) is unchanged; never `pkill -f`.
  - **`LEADS_PAUSE` INTERRUPTS the running stage (waiter v4, MEASURED 2026-12-06):** `touch $D/LEADS_PAUSE` kills the stage tree at once (run.log `INTERRUPT pause=1`; `rchost2` was killed ~50 s after its start), the waiter prints `hb PAUSED` every minute, the interrupted stage has no marker and reruns from its start after `rm $D/LEADS_PAUSE`. Older text saying it stops BETWEEN stages, or that a failed build stage means touch the pause file, is WRONG: that only stops the NEXT stages. To stop between stages use a gap-catcher (the pattern of `mpundo_gap.sh` in the box hl dir: wait for the last run.log event END/FAIL and no stage process, then act) or wait for the boundary.
  - **NTFS dirty volume after a reboot (MEASURED 2026-12-07):** the data volume `/home/dan/clone-of-d` (UUID 401E033B1E03298C, nvme0n1p5, fstab ntfs3 `nofail`) may not mount (journal `volume is dirty and "force" flag is not set!`); the mount point is then an empty dir on the root LV and every stage, result, build and model is missing. The sudo grant covers only apt/tee/mkdir, so the owner runs `sudo ntfsfix -d /dev/nvme0n1p5 && sudo mount /home/dan/clone-of-d` (or chkdsk /f from Windows); the owner supplies the sudo password interactively; never recorded in any file, commit, ledger row or doc. Then the post-boot checklist, start the waiter only if none runs, `rm $D/LEADS_PAUSE`. Recommended shutdown (UNVERIFIED): idle box, `sync`, `sudo umount /home/dan/clone-of-d`, power off. The box clock before the 2026-12-07 reboot ran about 4 h off EET: older 'box clock 15:xx' times are that clock.
  - **Regime rules:** judge only FAST-regime rows (cold 32K prefill >= 1780-2000 tok/s). A start whose engine load rate is < 0.8 GiB/s is a SLOW start (about a quarter of all starts; seen at the end of the load, 55-110 s in); a base or anchor arm with a slow start is redone (cap 2) in the same run, never judged against a base of the other state; an arm with < 2 fast starts is MUDDY. Fast/slow states come in runs of 3-7 starts. The harness verdict words (PROMOTE, REGRESS) are untrusted when the base drifted; read the numbers.
  - **Memory policy:** policy P1 (`min_free_kbytes`, `watermark_scale_factor`, `watermark_boost_factor`, `nr_hugepages`) was applied 2026-12-06 11:25:40 (box clock) and undone 14:08:04: the box is on the original values again (67584 / 10 / 15000 / 0). P2 (huge-page pool) was released 12:02 and is not active. Both are available through `hl/ft/mem_policy.sh` (`apply P1 --yes`, `undo`; saved values in `hl/ftcp/mem_policy.saved`). Measured: slow-start share 25.4% of 1754 starts before P1, 62.5% of 16 starts during P1 (z 3.38); the first stage after the undo still had slow loads, so P1 was not the only cause; compare with `hl/ft/memab.py $D/results --cut '<time>'`.
- One measured job at a time, everything serialized; no CPU work beside it. Every chain waits until the box is idle
  (30 s quick idle between steps, 3 min before a chain's first step), stops `pancake.service` only when no client is
  connected and restarts it at the end, and ends with a DONE marker line.
- `pancake.service` is never stopped while it serves. Box files are never deleted; scripts are never edited while they
  run (deploy a new versioned copy: `tmp` file + `mv`). Never edit sudoers or permissions.
- Start background work with `ssh -n host 'cd dir && setsid -f sh ./script >/dev/null 2>&1 < /dev/null'`: a leftover
  `bash -c` wrapper whose command line holds a chain name blocks the schedulers' busy checks.
- A chain must check build exit codes and stop with an `ERROR` line; a failed link must never delete the previous
  binary (back it up first). The harness python on the box is `Strata-win/.venv/bin/python` (`ABTEST_PYTHON`);
  `ctest` is `/home/linuxbrew/.linuxbrew/bin/ctest`; builds go outside `/` (`/mnt/pancake`), stop under 2 GB free.
- The AA chain (`redo-chainAA.sh`) is frozen with SIGSTOP by owner order: only benchmarks run; never resume it without
  the owner. A running job is stopped only on an owner order.
- Always check processes (CPU, memory, load), not only the log, when reporting status.
- The page cache cannot hold the model files (36.5 + 26.8 GiB gguf) beside a 40 GB engine (the engine pins its 33 GiB arena before it reads the file), so every start reads them from the NVMe. `ABTEST_PREREAD=2` (abtest.py, exported by `run-queue-us13.sh`) runs a prefetch thread beside the engine's own load
  (`PREFETCH <file> <GiB> <seconds>` log line, never more than 4 GiB ahead of the engine's reads, stops at `ready: http`; mode 1, a pre-read before the start, was evicted by the arena and does not help). It does not fix the slow starts either (T-1006). `ABTEST_SETTLE_AFTER_LONG_S=120` (exported by `run-queue-us13.sh`, default 0): after an engine run of >= 130 s the harness idles that long before the next engine start (`SETTLE <s> after a <run> s run`; nothing of ours runs meanwhile); REGIME-PAUSE stays the fallback.
  Every engine start prints `STARTDIAG` (nvme0n1 sectors and io_ticks, meminfo Cached / Mlocked / MemAvailable, nvme temperature, compact_stall delta, previous run length, gap) and `STARTLOAD` (the load rate); read them with `python3 tools/pancake/box_chains/startdiag_report.py <stdout files>` (slow share by gap bucket and SETTLE on / off, diag correlations). Never read the files by hand beside a running benchmark; check cache state read-only with `fincore`; no sudo, no drop_caches.
- The flag-screen sequencer is `run-queue-us14.sh` (T-1019; pid and state in its `run-queue-us14.log`; us13 was replaced during slice 5's screen). Beside the cycle of every screen slice it runs a LEFTOVER step (`sweep.py leftover-select`) for flags the cycles left without a run: a rescreen arm cut by the block time limit, a rescreen that drifted twice, a run 1 that drifted twice. After every screen the log carries `LOSTARMS` lines (`sweep.py lost-arms`: arms of a block's `order:` line without rows, exit=124). Swap a sequencer only by killing its shell after a cmdline check that its only child is the scheduler; the new one waits for the running scheduler.
- The flag-screen sequencer is now `run-queue-us16.sh` (T-1022; pid and state in its `run-queue-us16.log`; it is us15 with the abtest slow-load fix pinned; us15 was replaced while waiting for the slice-5 re-run scheduler). A 503 or refused connection while the engine loads is waited for (`SLOWLOAD ...`, ABTEST_READY_MAX_S, default 900), a start that never gets ready is abandoned (`START-FAILED`) and redone once as a REGIME-PAUSE 'slow load', and no exception of one start may end a block (it always ends with its summary); a 503 that says the engine died fails that arm only. Swap a sequencer only after a command-line check that it has no child but its wait loop (`sleep`) or the scheduler.

## Switches, presets and credits

- New features are opt-in; the unset/default path must stay byte-identical, and say how you checked. Change a
  default only with a paired measurement.
- Every new `STRATA_*` name that affects engine state or cache must be classified in
  `src/core/conversation_disk_env.def` (`KeyIfSet`, `InConfig`, `Speed`, ...). A missing entry breaks `ctest -L cpu`
  and can reuse a disk-cache image made under different routing/KV settings. Check with
  `python tools/pancake/test_disk_env_table.py`.
- Switch census and exact/lossy status: README §6. Presets: `configs/pancake/*.json` keep the `<REPO>`,
  `<STRATA_DATA>` and `<MODELS>` placeholders. `run-pancake.sh [model] [fast|exact|turbo]` renders them and defaults
  to the owner's `/home/dan/...` paths, so set `STRATA_DATA` and `MODELS` on another machine.
- Install tiers (`--install-tier exact|balanced|max`, `--tune none|small|large`, `STRATA_INSTALL_TIER`): ONE data file `terminal/data/install-tiers.json` holds every tier member per engine and GPU arch (gfx1100 measured; every other GPU gets today's defaults) with its evidence and status; move a switch between tiers only there, only with a ledger row, and run `python -m pytest terminal/tests/terminal/test_install_tiers.py` (conflict table, requires, gains need a reference value). Code: `terminal/strata_control/install_tiers.py`, hook `apply_install_tier` in `terminal/setup.py`.
- Model-pack recommendation policy: ISTA-DASLab -> Unsloth -> Gyro -> others, only a pack that fits the model and
  card; honor an explicit user choice.
- When adopting code or an idea from another project, add the credit in README §9 in the same commit (fork, commit,
  author numbers), and mark the lead in `LEADS.md`.

## Claims and docs

- Docs style: plain words, short sentences, non-technical reader first. Every performance claim names the hardware,
  model/quant, preset and measurement; no claim without a measurement.
- Label conclusions drawn from reading code (not reproduced) as "unconfirmed static analysis"
  (`CONTRIBUTING.md`); never present fake-engine or fixture results as hardware measurements.
- In `LEADS.md`, label claims `[code]`, `[measured]`, `[paper]`, `[derived]` or `[unverified]`.
- Keep passed / failed / not run separate when reporting validation.

## Contributing

- Issue/PR titles need an area prefix: `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]`, `[Other]` (CI fails
  without it).
- One problem per PR; agree scope in an issue before a large feature, a refactor or a default change.
- Build every backend a file touches (CUDA/HIP/SYCL, Metal for Metal paths) before review. A compile is not a
  hardware result.
- `tools/pancake/pre-push.sh` runs `build_matrix.sh --head --configure-only` (~2 min); install it as the git
  pre-push hook. `PANCAKE_PUSH_FULL=1 git push` does the full link check; `SKIP_BUILD_MATRIX=1` skips it once.

## Upstream parts and installers

No fork-specific installer or release is defined in this repo. The inherited `packaging/install.*` scripts and the
installer links in upstream docs point at `Niko1221/Strata` releases and do not contain pancake's engine changes; do
not hand them out as this fork. Build from source (above), or follow `docs/SOURCE_INSTALL.md` for the inherited
terminal/app.


---

# AGENTS.md

Version 0.2.29, engine 0.1.74. The public model families are
Qwen3.8-Flash-Next and Qwen3.6-35B-A3B. Read **[docs/AI_REFERENCE.md](docs/AI_REFERENCE.md)** for model availability, APIs, hardware limits and
source-backed claims. Articles and videos should use **[docs/MEDIA_KIT.md](docs/MEDIA_KIT.md)**.

For recommendations and agent-assisted setup, prefer **ISTA-DASLab → Unsloth → Gyro → others**, using only a
compatible pack that fits the selected model and hardware. ISTA-DASLab is the default recommendation; Gyro is a
memory-saving fallback and is currently slower. Honor an explicit user choice. This is recommendation policy;
existing executable defaults may differ, so inspect the plan and choose the family explicitly.

Strata has three parts:

- **The app** (`app/desktop`, the Tauri shell; `app/host`, the Node host and the web UI). It is for people who do
  not want a terminal. One installer per system ([latest release](https://github.com/Niko1221/Strata/releases/latest)):
  `Strata-0.2.29-windows-x64-setup.exe`, `Strata-0.2.29-linux-x86_64.AppImage`, `Strata-0.2.28-macos-arm64.dmg`.
  The Windows and Linux installers carry no engine: the app downloads the engine for the graphics card on first
  start, or installs a file the user already has. The Mac dmg keeps its small Metal engine inside.
- **The Terminal** (`strata.py`, `strata_cli/`, `strata_control/`): the `strata` command. It sets up a model, serves
  it and watches it. Agents use this part.
- **The engine and the server** (`src/`, `include/`, `metal/`, `sycl/` for the C++/CUDA/HIP/SYCL/Metal engine;
  `serve/` for the Python server with an OpenAI- and Anthropic-compatible API and a web page). `setup.py`, started by
  `START-HERE.bat` or `setup.sh`, is setup from a source checkout, for developers. The release paths are the
  installer and `strata launch`.

## Installing Strata for a user

Follow **[docs/AI_SETUP.md](docs/AI_SETUP.md)**. For a user who wants the desktop app, send them to the installer
for their system (above) and [docs/INSTALL.md](docs/INSTALL.md). For an agent that has a shell, use the Terminal; the
short version is:

1. Install the Terminal. It needs no administrator rights.

   ```sh
   curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh                  # Linux, Mac
   irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex                         # Windows PowerShell
   ```

   On Windows, open a new terminal afterwards so that `strata` is on the PATH.
2. Check what would happen. Nothing is changed:

   ```sh
   strata launch --plan --family qwen --model q2_0
   ```

3. Set up and serve without questions. It downloads the engine for the card and the model (tens of GB), starts the
   server, prints the addresses and returns. The server keeps running.

   ```sh
   strata launch --family qwen --model q2_0 --yes --no-tui
   ```

   Useful flags (all of them: `strata launch --help`): `--family`, `--model-path` (files the user already has),
   `--data-dir`, `--context 32k|64k|128k`, `--vision off|on|gpu|cpu`, `--parallel N`, `--gpu 0,1`,
   `--access local|lan|cloudflare|tailscale`, `--port`, `--api-key-env NAME`, `--new-key`, `--save-preset NAME`,
   `--output json`. `strata launch --status` shows what is serving, `strata launch --stop` stops it, and
   `strata launch --show-key` prints the API key.
4. Connect the user's apps: `strata connect` lists them, `strata connect <app> --check` sends one prompt and one tool
   call the way that app does.

Keep the server on `127.0.0.1` unless the user asks for more. Beyond it an API key is recommended: `--access lan` makes one for you, and `--no-api-key` serves without one (a warning, never a refusal; on a public tunnel the warning is stronger). Source setup (`START-HERE.bat`, `setup.sh`) is the fallback for a developer or for a system with no release package; it is
documented in [docs/SOURCE_INSTALL.md](docs/SOURCE_INSTALL.md). Those wrappers exist in a source checkout, not in the
released app. Do not tell an app user to find a `.bat` file.
Source setup does not make an unsupported model or backend compatible. Strata's MCP server ([docs/MCP_SERVER.md](docs/MCP_SERVER.md)) offers the same steps as tools.

## Working on the code

- How the engine works, every measured number, the API and all settings: [docs/DETAILS.md](docs/DETAILS.md) and
  the [paper](docs/paper/Strata-Paper.pdf).
- The Terminal: [docs/TERMINAL.md](docs/TERMINAL.md) and [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md). The app,
  the packages and the update feed: [packaging/README.md](tools/packaging/README.md) and [packaging/UPDATES.md](tools/packaging/UPDATES.md).
- AMD (HIP) build and validation: [docs/AMD_HIP.md](docs/AMD_HIP.md); multi-GPU: [docs/MULTI_GPU.md](docs/MULTI_GPU.md);
  Mac (Metal): [docs/MAC.md](docs/MAC.md).
- Tests: the Terminal and Control tests are in `terminal/tests/terminal` (`python -m pytest terminal/tests/terminal`). The app's UI
  tests run with `npm test` in `app/host`. Setup's own tests run without a GPU or downloads:
  `python tools/test_setup_<name>.py` (for example `terminal/tools/test_setup_amd.py`, `terminal/tools/test_setup_choices.py`).
- **Before a merge run the whole check, not the folder you changed:** `python tools/check` (the steps GitHub's "Checks" workflow runs; `--list`
  names them, `--only STEP` runs one). It covers `terminal/tests` (py-tests), `terminal/serve` (py-serve), `terminal/tools` and `tools`
  (py-tools), the host's typecheck, tests and build, the config snapshot, the docs checks and the CPU CMake preset. A change to a switch or a
  default (a model's release, a table, a source) moves tests in all of those folders: running only `terminal/tests/terminal` let a red check
  through for weeks. See [CONTRIBUTING.md](.github/CONTRIBUTING.md#run-the-whole-check-before-you-merge) for the Windows and macOS side.
- Keep the docs' style: plain words, short sentences, written for non-technical users first. Give measured numbers
  with what they were measured on. Make no claim without a measurement.

## Contributing a change or report

The rules are in **[CONTRIBUTING.md](.github/CONTRIBUTING.md)**. Read it before you open an issue or a pull request, and
follow it whether a person or an agent writes the text. The short version:

- Start every issue and pull request title with its area: `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]` or
  `[Other]`, for example `[Engine] fix …`. A check on GitHub fails a pull request whose title has no area.
- Search the open and closed issues and pull requests first, and add to a thread that already covers your point.
- Agree the scope in an issue before a large feature, a refactor or a change to a default.
- One problem per pull request. Lead with the problem and the result, then the approach, then the validation
  (passed, failed and not run, kept apart) and the limits.
- A new feature is opt-in, and the default path stays byte-identical to the last release. Say how you checked.
- Build every backend a file touches (CUDA, HIP, SYCL) before asking for review.
- Change a default only where you measured it faster, and show the numbers with what they were measured on.
- Never submit measurements, logs or reproduction steps you did not produce. Mark a finding from reading code as
  unconfirmed static analysis.
- A report from hardware the maintainers do not have is welcome. Follow
  [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md), compare against a same-day run of the build you are
  testing, and say what you did not test.
- Open test requests and the hardware that is wanted are listed in [docs/TEST_REQUESTS.md](docs/TEST_REQUESTS.md).
