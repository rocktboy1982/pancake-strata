# pancake package on upstream Strata v0.2.41

Every feature is opt-in: without its switch the code path is upstream's. Each one also lives alone on a `feat/*` branch
cut from upstream; `pkg/pancake-0240` holds all of them.

| feature | branch | switch | what it does | source |
|---|---|---|---|---|
| GDN alpha/beta 4-warp kernel | `feat/gdn-ab-hip` | `STRATA_GDN_AB_HIP=1` | faster verify for T<=8 on gfx1100 (HIP) | pancake |
| packed Q6_K head threshold | `feat/q6-packed-min-cols` | `STRATA_Q6_PACKED_MIN_COLS=N` | below N columns read the GGUF layout | pancake |
| grammar for tool calls / JSON | `feat/grammar-clean` | `--grammar on` | holds a call or JSON reply to its schema; written for Strata, no third-party code | pancake; request format and server side after basalt d64768699, 02e1006fe, 011e13d72 |
| swap budget hill climb | `feat/adapt-swaps-auto` | `STRATA_ADAPT_SWAPS_AUTO=1` | swaps per round chosen online | idea: Pie (UC Berkeley) |
| k-miss tier admission | `feat/adapt-kmiss` | `STRATA_ADAPT_KMISS=k,W` | admit after k misses in W rounds | pancake |
| prompt tail | `feat/prompt-tail` | `STRATA_PROMPT_TAIL=1` | last prompt chunk's routing counts for the expert tier | idea: Strata-HotRod fd41f7174 (sangharshadhyeta, MIT), written fresh |

## Compare against stock

Build the engine twice for the model's geometry (Qwen4-35B: `-DSTRATA_GEOMETRY=q4_lite`): once from a clean upstream
checkout, once from this branch. `base.json` is an ordinary server config for the model (stock defaults).

    bench/pancake/compare.py --stock ../strata-stock --stock-exe ../build-stock/strata \
        --exe ../build-pkg/strata --config base.json --features

Close other GPU users first. The table lands in `compare-out/results.md`.
`profile-qwen4-gfx1100.json` holds the tuned upstream switches (`STRATA_RDNA23=1` and others), so the `tuned` column
separates what settings give from what the ported code gives.

Unit tests: configure with `-DSTRATA_BUILD_TESTS=ON`, build, `ctest -R 'grammar|swap_budget|kmiss|prompt_tail'`.

## Measured (Qwen4-35B IQ4_XS, RX 7900 XT, ROCm 10.2, on the v0.2.40 build, 2026-12-24)

Long decode is the mean of 4 runs, the rest one suite run. `tuned` is stock code with the profile's switches.

| metric | stock | tuned | package |
|---|---|---|---|
| 4K prompt tok/s | 2426 | 3505 | 3506 |
| agent turn first token (s) | 1.84 | 0.94 | 0.94 |
| long decode, code tok/s | 153 | 180 | 185 |
| long decode, rewrite tok/s | 205 | 366 | 349 |

**The speed comes from the settings, not from the ported code.** Against `tuned`, none of the feature arms (GDN kernel,
packed-head threshold, adapt, swaps-auto, k-miss, prompt tail) gave a difference larger than the run-to-run spread
(rewrite alone varies between about 200 and 370 tok/s). All of them stay off unless switched on. The grammar is a
correctness feature; the high-temperature tool-call test spread 19-28 of 40 between arms and cannot rank it.
The grammar numbers above are of the earlier grammar engine, not of `feat/grammar-clean`.
