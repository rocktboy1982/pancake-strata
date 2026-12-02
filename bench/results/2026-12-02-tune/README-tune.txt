TUNE STACK of main Strata - procedure (PC session 2026-12-02, branch dev-tune; not a maintained doc: the three maintained docs stay MOD_PLAN.md, TEST_LEDGER.md, LEADS.md)

GOAL (owner 2026-12-02): the fastest main Strata (origin/main = positives tree, built on the box as build-pos / worktree poswt) by stacking every flag that was judged positive on its own screen. Rules: AGENTS.md rules 9-14 and the Flag testing protocol.
A stacked result never adds or removes a single flag; it only validates the combination. A flag enters the stack on its own screen verdict. Lossy flags become default-on only after BOTH gates (quality_gate.py token forcing AND task_gate.py) in the final comparison; exact flags need no gate.

FILES
  bench/specs/1020-v0223-tune-stack.json       round 1 (arms base, plus-ecap, plus-adapt-1-32, plus-exact-stack, plus-all, base-late, plus-all-late; cases short, edit, longdec32k, long3k; screen tier)
  bench/specs/1020g-v0223-tune-stack-gate.json gate arm list (plain, plus-all) for quality_gate.py / task_gate.py
  bench/specs/1021-v0223-tune-round2.json      round 2 placeholder (base-stack = the round-1 stack; plus arms appended below)
  configs/pancake/flashnext-iq2_xs-v0223-tuned-hip.json   CANDIDATE preset = stock v0.2.23 + the stack, NOT wired (run-pancake-v0223.sh does not know it)
  bench/results/2026-12-02-tune/stages-tune.txt           box stage lines (tune1, tune1d, gate dry runs, guarded gates)

THE STACK OF ROUND 1 (exact values; DECODE_TIMING=1 rides in every arm of the spec as diagnostics only, it is not part of the preset)
  ECAP lowered gate (LOSSY)   env STRATA_VERIFY_ECAP=0 STRATA_VERIFY_ECAP_MIN_ROWS=5                         spec 535b plus-ecap0-from5; T-1887, T-1927; gates qg535 T-1889 + tg535 T-1896 PASS (old build)
  tail-auto (exact)           env STRATA_ADAPT_SWAPS_AUTO=1 STRATA_PROMPT_TAIL=1 STRATA_PROMPT_TAIL_W=64      spec 512 plus-tail-auto; T-1933 / T-1934 (edit +8.6%, then +2.4% contaminated)
  CPU k-miss (exact)          env STRATA_ADAPT_KMISS=2,4  with args --adapt-every 1 --adapt-swaps 32        spec 537 plus-kmiss-2-4 (box result edit +4..+7%, longdec32k +2..+12%; ledger rows not on origin/dev)
  DFlash2 GEMM ncols (exact)  env STRATA_DF2_GEMM_NCOLS=1                                                     spec 523 plus-df2-gemm-ncols; T-1937 LOW +0.4..0.9% (inside drift): last member, dropped first on a regression
  NOT in the stack: expert deferral (adds nothing on top of ECAP, T-1927), SWAP_BUDGET_CLOCK (muddy, T-1934), PLE_EARLY, ring f16, SPEC_ADAPT, MTP prefix 1, restore 2, KTUNE, CPU kernel variants.

BUILD CAVEAT: KMISS, GEMM_NCOLS and SWAP_BUDGET_CLOCK exist only on dev, not in the positives tree 30d3de431 (MOD_PLAN: "live on dev, not on positives"). On build-pos those two members are inert (their proof lines do not print). Stage tune1d runs the spec on the merged dev build; to ship them on main they must be ported to positives first (owner decision, rule 10).

ROUND 1 READING (spec 1020, FAST-regime rows only, base drift judged: base vs base-late, plus-all vs plus-all-late)
  1. proof lines first: an arm without its proof line is INERT, not a result.
  2. plus-exact-stack text must equal base (harness text check); different text = an "exact" member is not exact: stop and bisect.
  3. plus-exact-stack >= base on every case and plus-all >= plus-ecap on edit and longdec32k = the stack is valid. Otherwise remove the LAST member (GEMM_NCOLS, then kmiss, then tail-auto) and rerun (a new stage name; never edit a finished stage).
  4. plus-adapt-1-32 is the control of the 537 args (engine default is --adapt-every 4 --adapt-swaps 96): if it alone is negative, kmiss must be judged with the default args.
  5. Valid stack -> touch the .go markers (see stages-tune.txt) -> qg1020 then tg1020 on plus-all. PASS on both = ECAP (and the stack) may be proposed as default; the owner decides (rule 10). Wire the tuned preset only then.

ROUND 2 (spec 1021): HOW THE WINNERS OF THE 22 SCREENS m980 .. m1000 ARE APPENDED
  Source list: bench/results/2026-12-02-screens/stages-new.txt (m980, m981, m982, m440c, m983, m983n, m984, m985, m986, m987, m988, m989, m990, m991, m992, m993, m994, m995, m996, m997, m998, m999, m1000).
  A screen winner = POSITIVE on FAST-regime rows with its proof line present, and not inside base drift; judged ON ITS OWN in its own screen (the screens run on the merged dev build, base = plain stock; they are not stacked).
  Template, for each winner W, in this order:
   a. Order: exact winners first (largest verified gain first), then lossy winners. Never two new flags in one arm.
   b. In bench/specs/1021-v0223-tune-round2.json add ONE arm after base-stack:
        "plus-<flag>": {"args": {the stack args, copied from base-stack}, "env": {the base-stack env + the flag's exact env value from its own spec 98x..1000}}
      (copy the arm's env and args from the winning screen's spec, never from memory) and add its proof regex under "proof" (copy from its screen spec).
      Keep warmup, base-stack and base-stack-late as they are (base-stack-late goes last in the arms list = the drift arm).
   c. Stage: tuneN|1|. .../env-mrg.sh && screen1 tuneN 1021-v0223-tune-round2 <cases of the flag's own screen plus short,edit,longdec32k> plus-<flag>   (build: merged dev build; the flag must be coded there).
   d. Judge the plus arm against base-stack (and base-stack-late for drift), FAST rows only, proof line first.
        - exact flag: text must be identical to base-stack; gain >= 0.2% on its target case and no case regresses: the flag STAYS in the stack: copy its env/args into base-stack and base-stack-late of the spec (and into the 1020g gate spec plus-all arm and the tuned preset when it joins the candidate), then add the next winner.
        - lossy flag: same speed rule, then its own gates (quality_gate.py and task_gate.py, arms plain vs the stack WITH the flag, the same stage form as qg1020 / tg1020, guarded by a .go marker). It joins only if both PASS.
   e. STOPPING RULE: stop adding when a flag shows below 0.2% on its target case, or when the stack regresses (the new base-stack is below the previous stack on any case beyond drift, or a text check fails). A flag that fails is NOT removed from dev or from its own verdict (rule: no removal without test, owner 2026-12-01); it is only left out of the stack. When the last added flag regressed the stack, rerun once without it to confirm, then stop.
   f. After the last round: the final comparison (3 reps, 4 cases, both gates on every lossy member, tuned preset vs stock) decides the default-on set; the owner confirms. Docs (MOD_PLAN, ledger, LEADS) are written by the docs session from the box rows, not from this folder.

UNKNOWN / NOT FOUND (list kept honest)
  - the exact qg535 / tg535 stage lines and the spec 535g (box-only; the command flags are reconstructed from ledger T-1889 / T-1896 and the q600g / q450g stage lines).
  - env-pos.sh and its screen1 function (box files); stage lines follow today's stages-new.txt format.
  - the ledger rows of the cpk1 / s537 k-miss results (T-1943 and later are not on origin/dev); the numbers come from the owner's message.
  - the sc1 spec (box-only): its ECAP arm is the plus-ecap0-from5 form of 535b (same env), T-1927.
  - whether ADAPT_SWAPS_AUTO + KMISS + --adapt-swaps 32 interact (tail-auto was measured with the engine default 4 / 96, kmiss with 1 / 32): plus-adapt-1-32 and the stack arms are the first test of the combination.
