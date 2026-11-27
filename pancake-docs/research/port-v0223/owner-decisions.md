# Port to upstream v0.2.23: owner decisions (2026-11-27)

1. Scope: port ONLY the changes we kept (daily preset / kept updated arm / KEEP or adopted and not reverted, plus needed fixes). Priority 1, multiple agents.
2. DQ_FAST: retest it. Port it, test it FIRST, drop it if it is not OK.
   - "OK" as the assistant will apply it (existing project bar, lossy): at least +3% on the measured case, no case below -3%, and quality_gate.py verdict PASS against plain v0.2.23. The near-tie column is reported, not decisive (it also fails exact-class arms, T-960).
3. Tuned flags: yes. Bring ours, but where upstream's tuned flags already have a key with a different value/config, keep THEIRS. Only add what they do not have.
4. Overlaps with upstream's new kernels: ADAPT our changes to the new v0.2.23 kernels; renaming our switches is allowed.
   How the assistant applies it:
   - Upstream's switch names and meanings stay as they are. Where our name now means something else upstream (PF_F16), or collides, our feature gets a new name.
   - With our switches unset, the build behaves exactly like plain v0.2.23.
   - Adapt = build our idea on top of upstream's new kernel, not replace upstream's kernel with our old one. Where nothing of ours is left to add, drop ours and say so.
   - Every rename is listed (old name -> new name) in the settings register, the presets and the ledger, so old ledger rows stay readable.
5. "When ready do a test to compare them" (owner 2026-11-27): after the port builds and passes its tests, run the comparison without asking again.
   Assistant's reading of "them": plain upstream v0.2.23, our port on v0.2.23, and the two earlier ones already built here (stock v0.2.16, old updated). Same box, same session: speed (short, edit, long decode, prompt reading) and the quality gate with plain v0.2.23 as the stock.
6. "Move the project to D also if space is low, you have my blessing" (2026-11-27). Port worktrees live in /home/dan/clone-of-d/src/port-v0223/wt/ ; builds under /mnt/pancake (D). A worktree an agent is using moves only after that agent finishes. Parallel git checkouts on the NTFS drive are avoided (checkout.workers=1, one at a time).
7. "Be autonomous from now on, finish all you can, I'm going to sleep" (owner, 2026-11-27 about 23:55). Plan: merge -> build -> fix -> ctest/parity -> wave 2 server-grammar + config -> DQ_FAST test -> on/off A/Bs -> four-build comparison -> quality gate -> ledger/plan -> commit + push. Limits unchanged: no sudo, no permission/safety edits, no working around a denial, no destructive git.
   State: worktrees in port-v0223/wt/ (integ = port/v0223); build script /mnt/pancake/port0223/build.sh SRC BUILD ON|OFF; build-integ under /mnt/pancake/port0223/.
