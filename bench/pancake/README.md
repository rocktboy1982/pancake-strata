# pancake package on upstream Strata v0.2.48

Every feature is opt-in: without its switch the code path is upstream's. Each one also lives alone on a `feat/*` branch
cut from upstream; `pkg/pancake-0240` holds all of them.

| feature | branch | switch | what it does | source |
|---|---|---|---|---|
| GDN alpha/beta 4-warp kernel | `feat/gdn-ab-hip` | `STRATA_GDN_AB_HIP=1` | faster verify for T<=8 on gfx1100 (HIP) | AlligatorDan/Strata-7900XTX b0c441354 (MIT) |
| packed Q6_K head threshold | `feat/q6-packed-min-cols` | `STRATA_Q6_PACKED_MIN_COLS=N` | below N columns read the GGUF layout | pancake |
| grammar for tool calls / JSON | `feat/grammar-clean` | `--grammar on` | holds a call or JSON reply to its schema; the automaton was written for Strata | pancake; guard, redraw, request format and server side adapted from basalt d64768699, 02e1006fe, 011e13d72, c7813a6c3 (MIT) |
| swap budget hill climb | `feat/adapt-swaps-auto` | `STRATA_ADAPT_SWAPS_AUTO=1` | swaps per round chosen online | idea: Pie (UC Berkeley) |
| k-miss tier admission | `feat/adapt-kmiss` | `STRATA_ADAPT_KMISS=k,W` | admit after k misses in W rounds | pancake |
| prompt tail | `feat/prompt-tail` | `STRATA_PROMPT_TAIL=1` | last prompt chunk's routing counts for the expert tier | idea: Strata-HotRod fd41f7174 (sangharshadhyeta, MIT), written fresh |

## Added on the v0.2.47 base

All off by default. What two of them do together is in [AMD_HIP.md](../../docs/AMD_HIP.md#several-of-these-switches-at-once); licenses
and commits are in [HOW_IT_WORKS.md](../../docs/HOW_IT_WORKS.md).

| feature | branch | switch | source |
|---|---|---|---|
| prompt experts on the matrix cores | `hybrid-prompt-lane-0246` | `STRATA_XTX_Q4_PF=fp16` or `int8` | 6Xkljk8Vj7Tk1k4/Strata 752237e19 |
| prompt attention for two queries at a time | `hybrid-prompt-lane-0246` | `STRATA_PA_PAIRS=1` | 6Xkljk8Vj7Tk1k4/Strata 0ee261839 |
| independent programs of a window side by side | `perf-gfx1100-parts-0247` | `STRATA_HIP_LEVELS=1` | 6Xkljk8Vj7Tk1k4/Strata f6e1f23dd |
| prompt GDN recurrence and norm in one program | `perf-gfx1100-parts-0247` | `STRATA_GDN_PP=3` | 6Xkljk8Vj7Tk1k4/Strata 877522f35 |
| prompt block selection with an error bound | `perf-gfx1100-parts-0247` | `STRATA_SELECT_PICK=1` | 6Xkljk8Vj7Tk1k4/Strata 08c5a6abc |
| joined decode and draft launches | `perf-fusions-0245` | `STRATA_XTX_FUSE=<bits>`, `STRATA_GUMBEL_FAST=1` | routhjim/Strata, branch `xtx-qwen4` |
| no MTP draft before a lookup window | `up/mtp-lookup-skip` | `STRATA_MTP_LOOKUP_SKIP=N`, `STRATA_MTP_LOOKUP_SKIP_FULL=N` | idea: ExLlamaV3 PR 856 |
| predicted experts copied into shared slots | `up/foresight-ring` | `STRATA_FS_RING=N` | ideas: Apex, Speculating Experts, radiance |
| shared expert's quantized input reused on HIP | `up/sh-q8-reuse-hip` | `STRATA_SH_Q8_REUSE=1` | Alon-W/Strata 6a705feba |

## Carried over on the v0.2.48 base (2027-01-01)

Options of the earlier fork that were missing here. All off by default. The figures are from the earlier fork (RX 7900 XT); what has been measured on this base since (2027-01-01) is in [PANCAKE-MAIN.md](../../PANCAKE-MAIN.md) under "Install levels" and in `TEST_LEDGER.md`, rows T-2537 to T-2548.

| what it does | switch | earlier figure | output | source |
|---|---|---|---|---|
| Qwen3.6: fewer routed experts per token | `STRATA_Q36_EXPERTS_USED=K` | decode +18 % (K=6), +11 to +12 % (K=7) | lossy, quality not checked | serboox/strata f8fb28ca1f08, 0f040ef5e8c8 (licence not verified) |
| Qwen3.6: a sampled request drafts too | `STRATA_Q36_SPEC_SAMPLE=1` | none | same distribution | copied and adapted from storm-ace/Strata f74984a171 (MIT) |
| Ornith: files with a Q4_K down tensor keep the fast prompt path | `STRATA_Q36_PF_GROUPED=1` | 16K prompt x14, decode after it x0.92 | small difference (KL 0.0082) | pancake |
| Ornith: those down rows are rewritten at load | `STRATA_Q36_REQUANT_DOWN=1` | 16K prompt x19 with flash attention, decode after it x0.88 | small difference (KL 0.0058) | idea: ILG2021 3f2818332f |
| Qwen3.6: fused int8 prompt experts on RDNA3 | `STRATA_Q36_FUSED_W11=1` | prompt +7.3 % at 32K, +4.4 % at 64K | small difference (KL 0.0018) | pancake, on upstream's gfx12 kernels |
| Inkling 2: 8-bit dense attention weights in decode | `STRATA_INK_Q8_TRUNK=1` | plain decode +8.6 / +6.5 / +4.9 % at 4K / 32K / 64K | lossy, quality not checked | upstream's Strix Halo kernels; idea: pengin0503 87e51ded2 |
| a long branch past a shared prefix is parked | `STRATA_PIN_PARK_TOKENS=N` | none | exact | pancake |
| saved sessions keep the system prompt's checkpoint | `STRATA_SESSION_KEEP_ROOT=1` | none | exact | pancake |
| the server warms the engine before it takes requests | `STRATA_STARTUP_WARM=1` or `2` | none | exact | pancake |
| the server's threads stay off the decode cores (Linux) | `STRATA_SERVER_CPUS=auto` | none | exact | pancake |
| tool calls a client merged are shown as the steps this server wrote | `STRATA_TOOL_TURN_RESTORE=1` | none | other prompt form | pancake |
| a last message of reminders goes into the system turn | `STRATA_TRAILING_REMINDER=1` | none | other prompt form | adapted from Ben1078/Strata 8b90ab8077 (MIT) |

The other options of the older branches came in on the same day. [OPTIONS.md](OPTIONS.md) lists all of them with their old figures.

The list that ports are checked against is [bench/guard/ledger.json](../guard/ledger.json). A new feature adds its entry there in the same pull
request; see [bench/guard/README.md](../guard/README.md).

## Settings measured on the v0.2.48 base (2026-12-31)

`winners` in [profile-qwen4-gfx1100.json](profile-qwen4-gfx1100.json), on top of its base settings: `STRATA_XTX_Q4_PF=fp16`, `STRATA_PA_PAIRS=1`,
`STRATA_XTX_FUSE=7782399`, `STRATA_MTP_LOOKUP_SKIP=8`, `STRATA_MTP_LOOKUP_SKIP_FULL=24`, `STRATA_SCORES_THREAD_F16=1`. `STRATA_VERIFY_DEVICE_HITS`
is on by default for Qwen4 with `STRATA_RDNA23=1` on an RX 7900 XT, one card and one chat.

Qwen4-35B-A3B UD-IQ4_XS on an RX 7900 XT (20 GB), ROCm 10.2, Ryzen 9 5950X, two starts each, tok/s:

| case | fork on 0.2.47, same settings | fork on 0.2.48 |
|---|---|---|
| prompt, 8K tokens | 5,530 / 5,550 | 5,884 / 5,834 |
| prompt, 28K tokens | 5,927 / 5,911 | 6,154 / 6,208 |
| prompt, 2.9K tokens (edit) | 5,078 / 5,133 | 5,006 / 5,014 |
| decode, edit | 392.5 / 387.3 | 386.3 / 385.1 |
| decode, code | 189.3 / 193.3 | 198.0 / 191.1 |
| decode after 28K tokens | 141.2 / 144.2 | 148.4 / 149.6 |

Quality, `force_check.py` on 48 prompts written by another model (11,920 rows), all of these settings against none of them, two runs each:
-0.008 and -0.210 points of mismatches, PASS twice, 0 non-finite. The prompt switches and the joined launches change output bits.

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
