# pancake: Strata v0.2.49, tuned for the Radeon RX 7900 XT

pancake is upstream [Strata](https://github.com/Niko1221/Strata) plus speed work for AMD cards. The speed switches are off unless you set them. Without
them it takes upstream v0.2.49's code paths, with these exceptions:

- `STRATA_VERIFY_DEVICE_HITS` is on by default for Qwen4 with `STRATA_RDNA23=1` on an RX 7900 XT, one card and one chat (upstream PR #12825).
- The expert tier is put back before a new request only when asked for (`STRATA_Q4_TIER_RESET=1` or `STRATA_SPEC_FIXED=1`; upstream PR #12802).
  Short prompts start 73 to 100 ms sooner (T-2507, Qwen4, RX 7900 XT); equal greedy requests can then answer differently.
- Repairs of faults and exactness fixes that have no switch.

Install and use it as [README.md](README.md) describes; build the engine from this tree.

## Speed

Qwen4-35B-A3B UD-IQ4_XS, RX 7900 XT 20 GB, ROCm 10.2, Ryzen 9 5950X. Mean of two starts, tok/s, measured on 2026-12-31 in separate sessions of the
same day (upstream: T-2503, pancake: T-2501), so take the difference as a guide.

| decode | upstream v0.2.48 | pancake with its settings |
|---|---|---|
| editing a file | 345 | 386 |
| writing code | 168 | 195 |
| explaining | 177 | 196 |
| after an 8K prompt | 152 | 178 |
| after a 28K prompt | 135 | 149 |

First word of a reply in long chats (Qwen4, RX 7900 XT, conversation spill folder on a hard disk, T-2532 to T-2534):

- A chat whose last message you edit: 0.75 to 0.86 s instead of 1.3 to 2.6 s, from the second turn on, with
  `STRATA_CACHE_MESSAGE_BOUNDARY=1 STRATA_BOUNDARY_SUPERSEDE=1 STRATA_ARENA_LOCK_FIRST=1`. The lock needs an unlimited memory-lock limit and
  `vm.compact_unevictable_allowed=0` (T-2533). Answers differed from a run without these switches in turns 1 and 2 of 6 (T-2532).
- Six agents that take turns: 0.4 s instead of 2.1 s with `--conversation-cache-slots 12` (T-2534).

Quality on 48 prompts (11,920 positions): PASS twice, no non-finite value (T-2506). The settings change output bits.

To use them: `winners` in [bench/pancake/profile-qwen4-gfx1100.json](bench/pancake/profile-qwen4-gfx1100.json), on top of its base settings.

## Where things are

- [bench/pancake/README.md](bench/pancake/README.md): every feature, its switch, its source and what was measured
- [bench/pancake/OPTIONS.md](bench/pancake/OPTIONS.md): all options carried over from the older branches, one line each, with their old figures
- [bench/guard/README.md](bench/guard/README.md): the performance guard. Every port runs `python tools/perf_guard.py check`, then
  `python tools/perf_guard.py run --model NAME --exe ENGINE`, and is merged on exit code 0 only
- [MOD_PLAN.md](MOD_PLAN.md): the plan; [TEST_LEDGER.md](TEST_LEDGER.md): all measurements;
  [negative results](pancake-docs/research/negative-results-2026-12-31.md): what did not work;
  [audit of the old branches](pancake-docs/research/old-branches-audit-2027-01-01.md): where each option of the earlier fork went;
  [the port of 2027-01-01](pancake-docs/research/port-night-2027-01-01.md): steps, faults found, what did not work

## Install levels: measured, final run pending

Every option of the earlier fork is in main since 2027-01-01, off by default. Sets for three levels (exact, balanced, performance; `max` in
`terminal/data/install-tiers.json`) were measured on the RX 7900 XT, ROCm 10.2, two starts per arm. **They are not shipped:** that file still holds the
earlier Qwen4 sets, and the final run on a build of main has not been done. "Served set" is the settings of the speed table above
(`STRATA_GDN_CHUNKED=2`).

| model | exact | balanced | performance |
|---|---|---|---|
| Qwen4-35B-A3B IQ4_XS | shipped exact set + device hits, `STRATA_Q8_INPLACE`, `STRATA_GR_DOWN_RPW`, suffix v2, MTP lookup skip, lookup windows 16: edit decode 270 -> 357 tok/s, other prompts +4 to +10 % (T-2537). Quality not distinguishable from the defaults (T-2548), texts differ (T-2541) | served set with `STRATA_GDN_CHUNKED=0`: quality PASS (T-2547); long prompts 6 to 9 % slower than with `=2` (T-2540) | served set (quality PASS, T-2547) + `STRATA_COPY_LANE`, `STRATA_SUFFIX_V3` (edit of a long file 226 -> 266 tok/s, T-2542) + the cache switches above |
| Agnes 3.1 Flash IQ4_XS | Qwen4's exact set: edit +37 % against Qwen4's shipped exact tier (T-2546) | Qwen4's served set: long prompts +68 to +78 %, edit +37 %, code +18 % (T-2546); its quality run is pending | no separate run yet |
| Inkling-2-Mini SQ-10, prompt / decode against the defaults at 4K, 32K (T-2543) | `STRATA_INK_DEC_FUSE=31`: +2 / +9, 0 / +4 % | + `STRATA_INK_GQA_SHARED`, `STRATA_HIP_MOE_I8`: +9 / +12, +4 / +25 %; quality run pending | + the `STRATA_INK_FAST_*` parts, `STRATA_INK_DEC_SPLITS=16`: +78 / +11, +78 / +24 % (with `STRATA_INK_Q8_TRUNK` +78 / +17, +88 / +17 %); quality run pending |
| Qwen3.6-35B-A3B, 32K prompt (T-2545) | engine defaults: 1,086 / 46.4 tok/s prompt / decode | flash attention stack + `STRATA_Q36_FUSED_W11`: prompt +42 %, decode -3 %; quality run pending | + `STRATA_DENSE_MMQ` (build with `-DSTRATA_MMQ=ON`): prompt +111 %, decode -1 %; the MMQ passed its quality run (T-2527), the set not yet |
| Ornith, 32K prompt (T-2544) | engine defaults: 1,041 tok/s prompt | fused prompt attention: +24 %; quality run pending | + `STRATA_DENSE_MMQ`: +85 %, decode equal within 2 %; quality run pending |

- For Qwen3.6 and Ornith, `--kv fp16` / `fp8` are being added to the levels: measured on older bases, lossy (the answers differ), final levels pending.
  Decode after a 32K prompt: Qwen3.6 UD-Q6_K_XL +29 % / +48 % (T-2173), Ornith +31 % / +60 % (T-2213). Exact keeps fp32.
- The Qwen3.6, Ornith and Inkling figures were taken without drafting; a served run with drafting on is still to be done.
- Ornith with `STRATA_Q36_FUSED_W11` and `STRATA_Q36_REQUANT_DOWN` is queued. `STRATA_Q36_REQUANT_DOWN` alone gave no gain (T-2544).
- Flash-Next has no level run on this base yet.

## In work

| model | state |
|---|---|
| Agnes 3.1 Flash | runs: build with `-DSTRATA_GEOMETRY=agnes31`. With its own MTP layer and the Qwen4 settings: decode code 167, after an 8K prompt 167, edit 290 tok/s, long prompts about 5,000 tok/s (T-2514, RX 7900 XT). Those settings PASS the quality check on this model twice (T-2516). Packed by hand, no catalog entry; upstream PR #12908 |
| Qwen3.6-35B-A3B | dense MMQ on top of flash attention: prompt 2,286 tok/s at 32K and 1,649 at 64K (1,076 and 683 with the engine defaults), quality PASS (T-2527) |
| Qwen4 drafter | DFlash2 drafters against MTP: queued, no figure yet. The earlier comparison (T-2469) ran DFlash2 with MTP's draft length, so it is not a fair figure |
| Mistral 5 Nano (NemoChonk) | upstream already runs it on AMD; baseline on the RX 7900 XT is next |

## The earlier fork

Its engine kernels, tools and configs are kept at tag `main-before-port-2026-12-24`. Entries of MOD_PLAN.md and TEST_LEDGER.md from before
that date describe that fork: their switches and numbers apply to the tag.
