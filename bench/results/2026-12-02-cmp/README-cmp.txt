STOCK v0.2.23 AGAINST OUR POSITIVES BUILD - 1-to-1 short comparison (PC session 2026-12-02, branch dev-cmp, NOT RUN)
Question (owner): where do we gain decode tok/s and TTFT over stock Strata at the SAME version, measured in a few minutes on the box.
Folder: spec files bench/specs/1010-... (full pancake arm) and 1011-... (exact-only companion); box scripts stock_make.sh, stock_tests.sh, env-stock.sh,
cmp_report.py; stage lines stages-cmp.txt. No MOD_PLAN / ledger / LEADS edits: the box agent ledgers the run (ids at commit time).

1. WHAT EACH ARM RUNS (identical command line and preset; only the engine binary and the env differ)
   Preset of every arm: configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json = what upstream's setup writes for Qwen3.8-Flash-Next IQ2_XS on this
   box (commit 46fc8ce7c): --pack/--native/--ple-gguf IQ2_XS, --expert-profile terminal/data/expert-profile.bin, --expert-cache auto, --prefill auto,
   --spec 4 --spec-min-p 0.5 --mtp (the server's Auto swaps this to DFlash2 at start, same code in both arms), --max-context 131072, --kv int8,
   --kv-resident 32768, env STRATA_HIPBLASLT_TUNING only. The server (terminal/serve/server.py) is the one of the checkout abtest runs from
   (poswt) for BOTH arms; the diff to upstream's server does not touch the Auto / engine-args code. abtest sets STRATA_TUNED_FLAGS=0.
   stock         engine = upstream Strata v0.2.23, $D/build-stock/strata (stock_make.sh, recipe build4.sh, tests OFF); env: none (stock config untouched,
                 AGENTS.md rule 7). Same expert-profile.bin and hipBLASLt table as the positives tree (the files are byte-identical).
   pancake       engine = positives build, $D/build-pos/strata (origin/positives tree 30d3de431 = origin/main content); env (all default off in the build, so
                 switched on here): STRATA_PROMPT_TAIL=1 + STRATA_PROMPT_TAIL_W=64 (T-1746, exact), STRATA_GR_DOWN_PF=2 (T-1702/T-1744, exact, parity PASS),
                 STRATA_VERIFY_ECAP=0 + STRATA_VERIFY_ECAP_MIN_ROWS=5 (LOSSY lowered ECAP gate, T-1887/T-1889/T-1896/T-1927, gates PASS).
   pancake-exact (spec 1011) the same without the two ECAP keys: every switch exact.
   stock-late / pancake-late / pancake-exact-late: repeats of the same arm at the end, for the drift check. Order is ABBA (stock, pancake, pancake-late,
   stock-late); a "warmup" start (stock binary) runs first and is never judged. drift_check is off in the spec (it would add a third stock start named
   base-late); the late arms are explicit instead.
   NOT in the pancake arm (and why): STRATA_MSG_CKPT_TAIL (cache-reuse switch, only a multi-turn replay shows it: spec 600r), expert deferral (no gain
   on top of ECAP, T-1927), STRATA_ADAPT_OVERLAP (+3% cold edit, needs --adapt-every/--adapt-swaps), MTP draft vocabulary (MTP only), ADAPT_SWAPS_AUTO
   (opt-in, flat). The pancake daily presets (v0223-port-hip etc.) are not used: they carry unverified flags; this is "positives only".

2. RUN (box; PC never connects)
   1) PC, repo C:\Users\iancu\repos\pancake-strata, local git only. Bundle the UPSTREAM TAG v0.2.23 = commit 4560d03793482ef367294cfbd86a4df8d5679e72
      (tree 4fb29329791c6efa1fd016ec00cbe9ade9bcd42c; our fork's snapshot 2ef633765 has the same engine/terminal files, only .github differs):
        git update-ref refs/remotes/origin/stock 4560d03793482ef367294cfbd86a4df8d5679e72
        git bundle create stock.bundle refs/remotes/origin/stock          # full history of that commit, about 300 MB
      Small variant (history not needed, same tree, stock_make.sh checks the TREE, not the commit):
        C=$(echo "stock Strata v0.2.23 (tree of upstream tag commit 4560d0379)" | git commit-tree 4560d03793482ef367294cfbd86a4df8d5679e72^{tree})
        git update-ref refs/remotes/origin/stock $C
        git bundle create stock.bundle refs/remotes/origin/stock
      Copy stock.bundle to /home/dan/clone-of-d/pancake-box/leads-test/ (D). The ref is local to the PC clone; `git fetch --prune` may drop it later, harmless.
   2) Copy stock_make.sh stock_tests.sh env-stock.sh cmp_report.py to D (LF), and the two specs to D/poswt/bench/specs/ (tar xmf).
   3) Add the lines of stages-cmp.txt to the box stages.txt: stockmake, stocksmoke, cmp1, then cmp2 if time allows.
   Cost: build 15-25 min once; cmp1 = 5 engine starts (warmup + 4 arms), about 12-15 min; cmp2 the same.

3. WHAT THE HARNESS DOES PER ARM (abtest --tier screen: 1 rep, each request of short and edit sent TWICE in one engine start, long3k once)
   short   decode tok/s of a 29-token prompt, 512 new tokens: first = cold, second = warm (identical request, prompt cache).
   edit    2.2K-token code prompt, 512 new tokens: first = COLD edit (prompt read + decode), second = WARM edit (cached prompt, decode only).
   long3k  cold 2.9K-token prompt with a unique first line, 32 new tokens: prompt tok/s and the prompt time (= TTFT).
   Binary per arm: the arm key "exe" (absolute path) overrides the preset's exe (abtest.py make_config); arms without "exe" run the preset's
   <REPO>/build-hip/strata. Every arm of these specs names its binary explicitly, so nothing depends on a build-hip link in poswt.

4. THE ANSWER (python3 $D/cmp_report.py $D/results/cmp1.jsonl [--stock stock,stock-late --pan pancake,pancake-late]; for cmp2 use --pan pancake-exact,pancake-exact-late)
   Per case and per cold/warm the table gives, for stock (mean of stock + stock-late) and pancake (mean of pancake + pancake-late):
   - decode tok/s: short cold/warm, edit cold/warm, long3k (a 32-token decode, rough). THE decode answer: edit cold and warm, short warm.
   - ttft ms: the engine's own prompt-phase time ("read in X ms" of 'strata serve: prompt N tokens = R reused + F read in X ms', from the per-start engine
     logs in results/cmp1/): short = tiny prompt, edit cold = 2.2K prompt, long3k = 2.9K prompt; WARM rows = the time with the prompt reused (the reuse
     gain). TTFT is not an abtest field: if the engine logs are missing, cmp_report approximates cold ttft as prompt tokens / prompt tok/s and says so.
   - prompt tok/s: fresh tokens per second of the prompt phase (cold long3k / cold edit; a warm row's rate counts only the few re-read tokens, ignore it).
   "gain" = pancake against stock, positive = pancake better (ttft sign flipped). Expected from the ledger: edit cold +45..+99% (ECAP), edit warm +30..+45%,
   short +8%, long3k prompt and ttft flat (prompt kernels are the same; PROMPT_TAIL / GR_DOWN_PF act mostly at long contexts); read what shows, not this.

5. HOW TO JUDGE (AGENTS.md Flag testing protocol, Measurement rules; owner rules 2026-11-29)
   - Fast regime only: the cold long3k prompt of every kept start must be >= 880 tok/s (the stage runs --regime-all --regime-prefill-min 880; a slow start
     is redone up to 5 times). cmp_report marks a start SLOW when the harness kept it slow after its retries.
   - Drift: stock-late against stock and pancake-late against pancake (last column); above 5% on a case the pair disagrees, the verdict is MUDDY, not a
     result: run the stage once more (owner triage: MUDDY = postpone once, never judge). Gains below the base-to-late spread are noise.
   - One start per arm is a SCREEN: it shows where the gains are and their size, not a confirm (confirm = --block 3 --warmup 1 --outlier robust
     --reclaim-max 3 --reps 5 with the short / edit / 10K..100K cases of rule 8, quality gate on the lossy arm).
   - PROOF first: pancake arms must show 'STRATA_PROMPT_TAIL: N-token prompt' and 'STRATA_VERIFY_ECAP=0 (changes the output)' in their engine logs (spec
     "proof"; `python tools/pancake/proof_check.py SPEC ARM LOG`); without them the arm is INERT. PROMPT_TAIL needs the prompt-tail round to apply
     ('skipped (...)' lines mean no effect on that request). GR_DOWN_PF has no proof line: it shows only in decode speed.
   - Stage cmp1 must end with SCREEN_DONE rc=0 and no 'FAILED' lines; a failed arm shows as MISSING in cmp_report.

6. EXACTNESS
   Text differs between stock and the pancake arm by design: ECAP is lossy (it changes which experts a draft row reads). It passed the quality gate
   (T-1889: mismatch -0.043 pt against plain) and the task gate (T-1896, 36 of 36), but the harness line 'DIFFERENT text -> lossy or placement-dependent'
   is expected, and also appears between two plain starts on this model (rule 6): never read it as a failure. pancake-exact (spec 1011) has only exact
   switches (placement / bitwise parity ctests), so the decode difference there is the exact-positives part of our gain; the difference between cmp1
   and cmp2 is the cost-free lossy ECAP part. Report both, label ECAP "lossy, gates passed".

7. LIMITS (read before quoting a number)
   - Both arms use the dev checkout's server and harness; only the engine binary and env differ. The stock build uses the same CMake flags as build-pos
     (build4.sh: HIP gfx1100, AMD_COMMUNITY_TUNING ON, NATIVE_EXPERTS ON, WINDOW_MAX_T 16, Release -O3).
   - Warm rows: the second request is the identical prompt, so it measures prompt-cache reuse + decode, not a new conversation turn. Multi-turn reuse
     (STRATA_MSG_CKPT_TAIL, cache switches) needs replay_turns.py (spec 600r), not this test.
   - Box state: PCIe 4.0 (26 Nov upgrade), 60 GB RAM; label any quoted number with the box generation and the date.
