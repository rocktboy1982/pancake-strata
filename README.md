# pancake-strata

<p align="center"><img src="docs/media/pancake-strata-banner.svg" alt="pancake-strata against upstream Strata on an RX 7900 XT: grouped bars for decode (short chat, edit) and prompt rate (3K, 10K, 64K) with upstream main, our exact switches only, and our recipe plus opt-in switches, and a quality-gates-pass strip" width="900"></p>

**A performance fork of [Strata](https://github.com/Niko1221/Strata) for running large mixture-of-experts language models on one consumer GPU with a lot of system RAM. Optimised and measured on AMD RDNA 3.**

[What is Pancake](#what-is-pancake) | [Pick your tier](#pick-your-tier) | [How fast](#how-fast-is-it-compared-to-strata) | [Install](#install) | [Hardware and models](#supported-hardware-and-models) | [Build](#build-from-source) | [Quality](#quality-what-exact-and-lossy-mean) | [Documents](#project-documents) | [Licence](#licence-provenance-and-third-party-notices) | [Interactive tier chooser](tier-chooser.html)

Status: MOVED 2026-12-08 to upstream Strata **v0.2.29**: `main` and `positives-v0229` carry the Pancake release on the v0.2.29 base (equal trees); the v0.2.27 release stays as `positives-v0227` and the backup tags. Checked on v0.2.29 on an RX 7900 XT with Qwen4 (q4_lite): the box test suite passes, our recipe on the v0.2.29 build is a tie with ours on v0.2.27 (-0.02% to +0.32%), the shipped hipBLASLt table is unchanged by a re-tune, and plain upstream v0.2.29 is slower than ours (decode -6% short, -7% edit; prefill -24% at 3K, -45% at 64K). NOT re-measured on v0.2.29: Qwen3.6, Inkling and Flash-Next; their numbers below were taken on the v0.2.27 engine. The work line is `dev-v0227` until development moves to v0.2.29. The old `positives` branch is still the v0.2.24 line. Every number in this file is labelled MEASURED, SCREEN (one or two starts, not a result by itself), ESTIMATE, THIRD-PARTY or UNVERIFIED, and every measured number has a row in [TEST_LEDGER.md](TEST_LEDGER.md).

Update 2026-12-09: `main` and `positives-v0229` now carry the merged performance line (equal trees): the Pancake release on v0.2.29 plus the engine work of the AlligatorDan fork (Strata-7900XTX, MIT, his commits and page [README-7900XTX.md](README-7900XTX.md) kept) plus a real merge of upstream `main` `3c18849d1` (62 Intel Arc / SYCL commits; engine 0.1.78). Measured on the RX 7900 XT with Qwen4-35B-A3B UD-IQ4_XS: the recipe in Table 0 is faster than the stock arm of T-2397 by +30.4% (short decode), +62.1% (edit decode) and +135% to +142% (prefill 3K / 10K / 64K) (T-2397); CORRECTION 2026-12-10: that stock arm was the v0.2.29 port build with the fp8 KV route compiled OUT, started through the benchmark launcher, so it is faster than upstream's own build; against upstream `main` `3c18849d1` built with its defaults (fp8 route compiled in) the same recipe measures +61.4% short, +105.2% edit and +142.7% / +140.7% / +135.9% prefill 3K / 10K / 64K (T-2414), and with only the six exact switches and no lossy one +24.1% short, +52.4% edit and +37.8% / +73.4% / +98.2% prefill (T-2415); the 62 upstream commits change nothing on this card (T-2395); the task gate is not worse than 5 pts (T-2392); the greedy text is NOT identical. The Intel / SYCL code is merged but not run here. The install tiers (`terminal/data/install-tiers.json`) are unchanged: the Table 0 recipe is not a tier.

Base: this tree is upstream Strata **v0.2.29** (tag v0.2.29, app 0.2.29) plus our positives, ported with `tools/pancake/carry_port.py` (conflict rule: keep the faster of theirs and ours, decided by paired box measurement). Every measured number on this page except the Qwen4 v0.2.29 checks in the status line was taken on v0.2.27 and has not been re-measured on v0.2.29.

## What is Pancake

Pancake is a fork of Strata (upstream: [Niko1221/Strata](https://github.com/Niko1221/Strata), base tag v0.2.27). Strata runs models whose experts do not fit in graphics memory by keeping the experts in system RAM and computing part of them on the CPU. Pancake keeps that engine and changes how fast it runs on one kind of machine.

- **What we changed.** Exact speed-ups (same math as upstream; on Qwen4 'exact' means no measurable text change beyond the run-to-run null: 5 of 25 replies differ from base against a null of 6 of 25, T-2352) and optional lossy speed-ups (the answers change a little; the measured cost is stated). Everything is off unless you pick it: with no `STRATA_*` switch set the engine takes upstream's code path. Nothing is lossy by default.
- **How we know.** Every claim is a paired A/B run on one box against upstream Strata v0.2.27 with its defaults, the same harness and fast-regime starts only. Details: [How we measure](#how-we-measure).
- **Who it is for.** People who run a large mixture-of-experts model (35B parameters and up) on a single GPU, an AMD RX 7900 XT or XTX above all, with 64 GB of RAM or more, and want it faster without changing the model.

## Optimised for AMD RDNA 3

The measured speed-ups were built and tested on one RX 7900 XT (gfx1100, 20 GB, Linux, ROCm 10.2). RDNA 3 has wave32 matrix instructions (WMMA) but no FP8 matrix cores, and the 7900 cards have 20-24 GB. The speed-ups follow from that shape of chip:

- **No FP8 matrix cores:** the Qwen4 `nofp8` build removes the compile-time FP8 KV code from the RDNA 3 build and decode gets about 22% faster. The cause is inferred (that code can only cost time on a chip without FP8 matrix cores); it was not profiled.
- **WMMA kernels:** the Qwen3.6 flash-attention path (`k_attn_fa2_wmma`) is a WMMA kernel for gfx11. The fused experts (W11) and the dense MMQ path are int8 WMMA / MMQ kernels with the RDNA 3 configurations.
- **gfx11 fast set:** the Inkling FAST bundle is the gfx11 fast set; the engine refuses it on other chips.
- **Per-GPU tuning tables:** the hipBLASLt tables are tuned per card and per library version (`gfx1100-hipblaslt-100500...`); a table is only valid for the card it was tuned on.

**Other GPUs** (NVIDIA / CUDA, RDNA 2, RDNA 4, CDNA, other arches) get Exact only, which is upstream's behaviour. Nothing has been measured there, so nothing is claimed. **To get tiers for another card:** run the tune-up (`--tune small` or `--tune large`, see [Install](#install)) to measure your own card, or contribute measured entries to `terminal/data/install-tiers.json` (the one data file that holds every tier member, its evidence and its status).

## Pick your tier

Three tiers, next to the reference:

- **Stock Strata**: upstream v0.2.27 with its defaults on the same box. It is the reference for every number, not an outside engine.
- **Exact (ours)**: upstream's defaults plus our exact speed-ups: the same math and no measurable quality loss (not guaranteed token-identical text). Stock is only the reference. Default of the installer.
- **Balanced**: Exact plus the lossy parts whose measured cost is small (mean KL <= 0.0025 against the default) and, when a task gate exists, a task-gate verdict that is not REJECT.
- **Max**: every faster measured part that does not conflict with another; larger quality cost, stated per row.

Speeds are tokens per second on the RX 7900 XT box; percentages are against the Stock column. A computed tok/s value (stock times the stated gain) is marked with `~`. Source of every cell: `terminal/data/install-tiers.json` and the ledger rows named in [How fast is it compared to Strata](#how-fast-is-it-compared-to-strata). The interactive version of these tables is [tier-chooser.html](tier-chooser.html) (one self-contained page, generated from the same data file, so the two cannot drift apart: `python tools/pancake/gen_tier_page.py --check`).

#### Qwen4-35B-A3B (q4_lite engine)

| | Stock Strata (tok/s) | Exact (ours) | Balanced | Max |
|---|---|---|---|---|
| short decode | 100.2 | ~122.6 (+22.4%) * | ~122.6 (+22.4%) | n/m |
| edit decode | 135.6 | ~172.6 (+27.3%) * | n/m | n/m |
| prefill 3K | 1338.7 | ~1760.4 (+31.5%) * | ~1769.8 (+32.2%) | ~1835.4 (+37.1%) |
| prefill 64K | 1675.2 | ~2328.5 (+39.0%) * | ~3075.7 (+83.6%) | ~3228.1 (+92.7%) |
| Quality cost | none (the reference) | same math, no measurable quality loss (not guaranteed token-identical text; per-member check nbq4x: replies differ from base in 5 of 25 requests, a base repeat in 6 of 25 and 6 of 25: within the run-to-run null) | text differs in 6 of 25 prompts against a run-to-run null of 2 of 25; no KL tool for this engine yet; task gate tg31b: PASS (code-edit tasks: 68.0% vs base 68.3%, -0.3 pts, interval [-3.3, +2.5]) | HCDOWN: 6 of 25 prompts differ (null 2); GDN_CHUNKED lossy-small; no KL tool for this engine yet; task gate tg31b with GDN_CHUNKED: PASS (67.3% vs 68.3%, -1.0 pts, interval [-3.5, +1.5]) |
| Status | reference | measured (final Exact as an arm, speed and text: nbq4n3) | measured (gate PASS on the shipped stack: nbtg-q4n, T-2364) | measured (gate PASS on the shipped stack: nbtg-q4n, T-2364) |
| Contains | upstream defaults | nofp8 build default + tuned hipBLASLt table + --prefill 8192 + STRATA_SH_STREAM=1 + STRATA_SIDE_MIXER=2; same math as the default; text within the run-to-run null (5 of 25 vs null 6 / 6, T-2352; the pair 6 of 25 vs null 8, T-2357) | exact + STRATA_PF_HCDOWN=1 + STRATA_HIP_QUEUE_PRIME=nn, STRATA_EXP_MODE=8, STRATA_VERIFY_QDEDUP=1, STRATA_GR_Q8_DOWN_MODE=1, STRATA_GR_Q8_PFS=0, STRATA_QFUSE_HC_LOCAL=0 | balanced + STRATA_GDN_CHUNKED=1 |

`*` = the exact members measured one by one (T-2298/q4dfp8c, T-2288, nbq4c1); Balanced and Max are full-stack arms (nbq4s1, nbq4t1). The tuned-table file (101 rows) ships in the repo as `terminal/tools/hip/gfx1100-hipblaslt-100500-q4.txt`, so that member is applied, not skipped. The Qwen4 task gate `tg31b` (100 code-edit tasks x 3 reps, margin 5 pts; base 68.3%, 410/600 pooled, two base runs identical, null +0.0 [-4.0, +4.0]) PASSED for the Balanced stack (nofp8 build + table + `--prefill 8192` + `STRATA_PF_HCDOWN=1`: 68.0%, diff -0.3 pts [-3.3, +2.5]) and for the Max stack (plus `STRATA_GDN_CHUNKED=1`: 67.3%, diff -1.0 [-3.5, +1.5]); time per run 2.7 s -> 2.1 s. PASS means not detectably worse than 5 pts on code-edit tasks, not equal. KB env bundle (T-2356, T-2357; nbkb1 / nbkb2, n=2 / n=3, on top of the Exact tier): `STRATA_SH_STREAM=1` + `STRATA_SIDE_MIXER=2` (Exact members): short decode +5.97%, edit +7.71%, 3K prefill -0.53%, 64K -0.05% (n=3), text 6 of 25 vs a null of 8; the six further names of Balanced (`STRATA_HIP_QUEUE_PRIME=nn`, `STRATA_EXP_MODE=8`, `STRATA_VERIFY_QDEDUP=1`, `STRATA_GR_Q8_DOWN_MODE=1`, `STRATA_GR_Q8_PFS=0`, `STRATA_QFUSE_HC_LOCAL=0`) add +1.93% / +1.55% alone (n=2); the whole bundle +9.25% short, +8.24% edit (n=3), text within the null. CAVEAT: measured on top of the Exact tier only; the combinations with hcdown and gdnchunk were measured by the card `nbq4n3` (below); the tier tables' decode / prefill numbers (vs stock) do not include the bundle. The box card `nbq4n3` then measured the final tiers as arms against the delivered Exact (T-2362): Exact +5.99% short / +7.80% edit, Balanced +9.24% / +9.93%, Max +9.20% / +7.99%, no case below -3%, text within the null (6, 7, 7 of 25 vs a null of 9). The task gate `tg31b` covered the stacks WITHOUT the six env names; the gate `nbtg-q4n` (T-2364) then ran on the SHIPPED Balanced and Max env sets (100 tasks x 3 reps, margin 5 pts, code-edit tasks): base 67.5% (405 / 600), Balanced 67.7% (+0.2 pts [-2.7, +2.8]), Max 68.7% (+1.2 pts [-0.7, +3.2]), both PASS (PASS means not detectably worse than 5 pts, not equal). All three Qwen4 tiers are `measured`. Exact-recipe text check `nbq4x` (25 greedy requests, one start per arm, default q4_lite build; T-2352): replies that differ from base: exact (tuned table + `--prefill 8192`) 5 of 25; the table alone 8; `--prefill 8192` alone 8; the run-to-run null 6 and 6 (two repeats of the base); the old fp8 build 6 (information). The null on this request set is 6 of 25, so the exact tier is within the null; the two single members exceed it by 2 requests while their combination does not (not credible as a real effect), and the nofp8 build change is not text-different (the old fp8 build: 6 of 25). Decision (the coordinator's judgement; the owner may overrule): Exact keeps its members; nothing moves to Balanced; `STRATA_PF_HCDOWN` is not in Exact. The earlier check `nbai-q4-txt` (7 of 25 against a null of 0 of 25, T-2340) used one null start that happened to be perfect and is superseded. Speed in the same stage (information): weighted prompt rate 356 -> 470 tok/s (1.32x) for the exact arm, long 16K prompt 1693 -> 3062 tok/s. Exact means the same math, not a promise of identical text, because greedy text can diverge after one different token. All-in card of the candidate build (arm with every Qwen4 member, n=2, fast regime, SCREEN; the base is the OLD stock build, so the decode gain contains the nofp8 build change; T-2339; the exact arm alone: decode +22.85%, 3K prefill +31.40%, 64K prefill +82.40%): decode 100.00 -> 122.75 tok/s (+22.75%), 3K prefill 1338.15 -> 1832.85 (+36.97%), 64K prefill 1672.95 -> 3227.25 (+92.91%). Dense MMQ is not a Qwen4 member: it was measured negative (below). Reference: nbq4s1.

![Tier chooser for Qwen4-35B-A3B on RDNA 3: stock Strata next to our Exact, Balanced and Max tiers (screenshot of tier-chooser.html, RX 7900 XT / XTX, coding-agent view)](docs/media/tier-chooser-qwen4.png)
*Screenshot of [tier-chooser.html](tier-chooser.html) for Qwen4-35B-A3B on AMD RDNA 3, regenerated from `terminal/data/install-tiers.json` by `tools/pancake/shot_tier_chooser.py` (the same numbers as the table above).*

#### Qwen3.6-35B-A3B (UD-Q4_K_XL)

| | Stock Strata (tok/s) | Exact (ours) | Balanced | Max |
|---|---|---|---|---|
| short decode | 110.2 | same as stock | ~117.0 (+6.2%) | n/m |
| decode at 32K | 47.2 | same as stock | n/m | ~52.0 (+10.2%) |
| prefill 32K | 1040.7 | same as stock | ~1304.0 (+25.3%) | ~1853.5 (+78.1%) |
| prefill 64K | 642.8 | same as stock | ~1033.6 (+60.8%) | ~1356.3 (+111.0%) |
| Quality cost | none (the reference) | none: same answers within the run-to-run noise | KL 0.0022; see the ledger rows of the FA stack and W11 | KL 0.0034; plus a context trade: 82K context instead of 131K |
| Status | reference | measured | provisional | provisional |
| Contains | upstream defaults | the defaults (nothing proven faster AND exact for this pack) | exact + the FA stack + FA_FAST + W11 (combined measurement UNVERIFIED) | balanced + dense MMQ (needs a build with -DSTRATA_MMQ=ON) + the 82K context |

Exact is thin on purpose: no exact speed-up was found for this engine and no further search is planned (owner, 2026-12-07). FA_FAST sits in Balanced and Max, inside the FA stack (it needs it and costs no quality over it). Dense MMQ is Max only: Qwen3.6-family engines, RDNA 3 only, needs `-DSTRATA_MMQ=ON`, long-prompt prefill only, the largest KL of the Qwen3.6 parts. The decode 32K gain in Max is the optional 82K context limit (131K otherwise). The Balanced combination of FA stack + FA_FAST + W11 is UNVERIFIED as one arm; the percentages are the FA stack. Reference sources: mqs1952w11 (short decode), nbdense-dec (decode after 32K read), nbmq-dense-confirm (prefill). All-in arm (screen, candidate build, n=2, fast regime): short decode 111.00 -> 115.25 tok/s (+3.83%), 32K prefill 1038.75 -> 2144.90 (+106.49%), 64K prefill 642.35 -> 1556.70 (+142.34%); its KL (token forcing, 4135-token prompt, 65 steps) is 0.003216 mean, top-1 95.4%, above the 0.0025 Balanced limit and below the 0.003418 of FA + dense, so the all-in recipe is lossy-class and Balanced for Qwen3.6 is judged by its own parts. The all-in arm ran the Max environment set (ATT_GROUPED, FA, FA_HEAVY_FIRST, FA_FAST, FUSED_W11, DENSE_MMQ) with `--max-context 131072`, NOT the shipped Max `--max-context 81920`, so it is not the shipped Max recipe card (T-2337, T-2338): the table above and the banner (642.8 -> 1356.4 tok/s, +111.0%, T-2312) are not changed by this screen; the owner may order a re-derivation.

![Tier chooser for Qwen3.6-35B-A3B on RDNA 3: stock Strata next to our Exact, Balanced and Max tiers (screenshot of tier-chooser.html, RX 7900 XT / XTX, coding-agent view)](docs/media/tier-chooser-qwen36.png)
*Screenshot of [tier-chooser.html](tier-chooser.html) for Qwen3.6-35B-A3B on AMD RDNA 3, regenerated from `terminal/data/install-tiers.json` by `tools/pancake/shot_tier_chooser.py` (the same numbers as the table above).*

#### Inkling-2-Mini

| | Stock Strata (tok/s) | Exact (ours) | Balanced | Max |
|---|---|---|---|---|
| prefill 4K | 1524.4 | same as stock | n/m | ~2571.7 (+68.7%) |
| prefill 32K | 1218.3 | same as stock | n/m | ~2216.1 (+81.9%) |
| prefill 64K | 1019.8 | same as stock | n/m | ~1911.1 (+87.4%) |
| decode at 4K | 58.6 | same as stock | ~59.9 (+2.2%) | n/m |
| decode at 32K | 45.6 | same as stock | ~54.8 (+20.2%) | n/m |
| decode at 64K | 36.2 | same as stock | n/m | n/m |
| Quality cost | none (the reference) | none: same answers within the run-to-run noise | KL 0.00044; decode focus: +20.2% decode at 32K (screen n=1) | KL 0.00235; prefill focus: +68.7% / +81.9% / +87.4% prefill |
| Status | reference | provisional | provisional | provisional |
| Contains | upstream defaults | the defaults | exact + GQA_SHARED + DEC_FUSE=31 (decode focus) | GFX11_FAST bundle + MOE_I8 + DEC_FUSE=31 (prefill focus; no GQA_SHARED: the engine refuses it) |

Exact is thin on purpose: the only proven-exact member is `STRATA_INK_DEC_FUSE=31` (small; +5.0% / +4.3% decode; it is the Exact tier in `terminal/data/install-tiers.json` and Balanced and Max inherit it); the FAST bundle is not bit-exact. Balanced is the decode choice, Max is the prefill choice; the engine refuses the two together. Reference: nbinkfast-conf2 (stock arm). All-in card of the candidate build (arm C = the five FAST sub-switches + GQA_SHARED + DEC_SPLITS=16 + DEC_FUSE=31 + MOE_I8, n=2, SCREEN; computed from the csv): prefill 1524.5 -> 2659.8 tok/s (+74.5%) at 4K and 1218.7 -> 2274.1 (+86.6%) at 32K; decode 60.25 -> 64.4 (+6.9%) and 45.6 -> 56.2 (+23.2%); token-forcing KL 0.002370, top-1 99.22% (harness class FAIL = lossy-small); 64 greedy tokens equal at 3000 / 12000 / 32768 (smoke NEAR, the context hash differs); no Inkling task gate exists (T-2343, T-2344, T-2345).

![Tier chooser for Inkling-2-Mini on RDNA 3: stock Strata next to our Exact, Balanced and Max tiers (screenshot of tier-chooser.html, RX 7900 XT / XTX, coding-agent view)](docs/media/tier-chooser-inkling.png)
*Screenshot of [tier-chooser.html](tier-chooser.html) for Inkling-2-Mini on AMD RDNA 3, regenerated from `terminal/data/install-tiers.json` by `tools/pancake/shot_tier_chooser.py` (the same numbers as the table above).*

#### Flash-Next packs (IQ2_XS, IQ3_S, Q2_0)

| pack | Stock Strata | Exact (ours) | Balanced | Max |
|---|---|---|---|---|
| IQ2_XS | upstream defaults (no absolute stock tok/s recorded in the data file) | `STRATA_GDN_CHUNKED=1`: 64K prefill +5.0% (2296.8 -> 2411.8 tok/s, n=3), gate class A (T-2207); confirmed on the candidate build (nbai-iq2b, n=3): 32K +5.43%, 64K +6.52% prefill, short decode -2.10% inside the 3.80% null (T-2342; the first card nbai-iq2 is void, T-2341) | same as Exact (nothing further measured for a tier) | same as Exact |
| IQ3_S | upstream defaults (no stock reference run exists: the arena numbers compare with OUR resident stack) | the exact arena + overlap profile `pancake-iq3` (experimental, never the default) | same as Exact (no lossy member qualifies) | same as Exact |
| Q2_0 | upstream defaults | defaults + the 73-row table (no gain claimed) | lossy ECAP cap 1 (edit +13.7%) via the profile `pancake-q20` | lossy ECAP cap 0 + MIN_ROWS 5 (edit +27.6%) via the profile `pancake-q20` |

The Flash-Next pack tiers (IQ2_XS, IQ3_S, Q2_0) are in `terminal/data/install-tiers.json` with status `provisional` (quality evidence is token-forcing and task gates, not KL: there is no KL tool for these packs, so for Balanced passing gates stand in). IQ2_XS: Exact = the 73-row hipBLASLt table + `STRATA_GDN_CHUNKED=1` (the register still says LOSSY, KL 0.0025 on an R9700: kept visible in the data) + the pancake-exact placement options; Balanced = `STRATA_ROUTE_TAIL_SKIP=7`; Max = `STRATA_ROUTE_TAIL_SKIP=4`; ECAP (`--profile pancake`) is an alternative to the tail skip, never an add-on; lookup-8 + suffix-6 is not offered until its confirm runs. IQ3_S: Exact = the exact arena + overlap profile `pancake-iq3` (>= 62 GB RAM, 58G cap; gains are against OUR resident stack, there is NO stock comparator; cost: 32K prefill -9%), Balanced = Max = Exact; the ECAP profile was removed from the release candidate (history gate -4.7 pts [-8.7, -0.7], T-2158) and is never offered; IQ3_S was MUDDY in the rc receipt. Q2_0: Exact = defaults + the table (no gain claimed); Balanced = ECAP cap 1 (edit +13.7%) and Max = ECAP cap 0 (edit +27.6%) through the profile `pancake-q20`, which the owner decided on 2026-12-08 to write (O3): written and merged into the delivery candidate (profiles `pancake-q20` Balanced and `pancake-q20-max` Max; lossy, default off, edit-only; the evidence T-2171, T-2189, T-2190, T-2196, T-2197 was measured 4-6 Dec on an earlier build and was not re-run on the final head). Inkling Exact holds `STRATA_INK_DEC_FUSE=31` (bit-exact by parity, T-2245).


**Speed facts** (MEASURED on the box, n=3 starts per arm unless stated; sources in the tables of the next section):

- Qwen4 decode +22.4% short and +27.3% edit from the RDNA 3 `nofp8` build alone (q4dfp8c; T-2280, T-2298); prefill +31.5% from the tuned hipBLASLt table and +39.0% at 64K from `--prefill 8192` (T-2288; nbq4c1).
- Inkling-2-Mini FAST bundle: prefill +68.7% / +81.9% / +87.4% at 4K / 32K / 64K, decode within -0.9% .. +1.9%, KL 0.00235 (nbinkfast-conf2, nbinkfast-kl2).
- Qwen3.6: the FA stack gives prefill +25.3% (32K) and +60.8% (64K), with dense MMQ +78.1% and +111.0% (KL 0.0022 and 0.0034).
- Flash-Next IQ2_XS: `STRATA_GDN_CHUNKED=1` +5.0% at 64K, token-forcing gate class A (T-2207; nbgdnqg-iq2).
- Not shown: any comparison with llama.cpp or another engine (not measured), any NVIDIA or Windows speed-up, and end-to-end task accuracy for the lossy tiers (the task gates are queued; see [Quality](#quality-what-exact-and-lossy-mean)).

![Tier chooser for Flash-Next IQ2_XS on RDNA 3: stock Strata next to our Exact, Balanced and Max tiers (screenshot of tier-chooser.html, RX 7900 XT / XTX, coding-agent view)](docs/media/tier-chooser-flashnext-iq2xs.png)
*Screenshot of [tier-chooser.html](tier-chooser.html) for Flash-Next IQ2_XS on AMD RDNA 3, regenerated from `terminal/data/install-tiers.json` by `tools/pancake/shot_tier_chooser.py` (the same numbers as the table above).*

![Tier chooser for Flash-Next IQ3_S on RDNA 3: stock Strata next to our Exact, Balanced and Max tiers (screenshot of tier-chooser.html, RX 7900 XT / XTX, coding-agent view)](docs/media/tier-chooser-flashnext-iq3s.png)
*Screenshot of [tier-chooser.html](tier-chooser.html) for Flash-Next IQ3_S on AMD RDNA 3, regenerated from `terminal/data/install-tiers.json` by `tools/pancake/shot_tier_chooser.py` (the same numbers as the table above).*

![Tier chooser for Flash-Next Q2_0 on RDNA 3: stock Strata next to our Exact, Balanced and Max tiers (screenshot of tier-chooser.html, RX 7900 XT / XTX, coding-agent view)](docs/media/tier-chooser-flashnext-q20.png)
*Screenshot of [tier-chooser.html](tier-chooser.html) for Flash-Next Q2_0 on AMD RDNA 3, regenerated from `terminal/data/install-tiers.json` by `tools/pancake/shot_tier_chooser.py` (the same numbers as the table above).*

## How fast is it compared to Strata

Everything here was measured on one box against Strata itself, on the same box with the same harness. **"Strata" is the reference arm, not an outside engine:** upstream Strata v0.2.27 with its defaults in Tables 1-3, upstream Strata v0.2.29 as shipped in Table 0. *Stock build* = a stock build of v0.2.27 (Qwen4: `build-q4l-102`, from the up27 tree). *Switch unset* = the same dev binary with the switch not set (the Qwen3.6 default arm, the Inkling stock arm, the Flash-Next default arm).

**Box:** Ryzen 9 5950X, RX 7900 XT (gfx1100, 20 GB), 64 GB RAM, PCIe 4.0 x16 (since 26 Nov 2026), ROCm 10.2, Linux.
**Method:** cold prefill = tok/s over a fresh prompt (no prefix reuse); decode = tok/s after the read; n = 3 engine starts per arm unless labelled; 95% intervals; A-B-B-A order; fast-regime starts only. SCREEN = n=1-2 starts, not a result by itself. Per-stage raw files are box only (ledger index row T-2301; the older rows T-2207, T-2268, T-2278, T-2288, T-2298 and T-2166 are cited where they exist).

**Table 0. The published tree against stock Strata v0.2.29 as shipped** (Qwen4-35B-A3B UD-IQ4_XS, q4_lite engine; MEASURED 2026-12-09, stage `nbstock-card`, T-2397). Box: RX 7900 XT 20 GB (gfx1100), Ryzen 9 5950X, ROCm 10.2, Linux, PCIe 4.0 x16; fast regime, n=2 starts per arm (forward and reverse order), absolute tokens per second, the run-to-run null of the case in the last column. **Recipe: AlligatorDan environment (the 33 settings of his page) + `--spec 4` + MTP runtime mtp-rt-1207 + `--prefill 8192` + our tuned table.** *Stock* = plain upstream v0.2.29 as shipped (preset defaults `--prefill 4096 --spec 3 --spec-min-p 0.5`, the previous MTP runtime, no table). **CORRECTION 2026-12-10: the stock arm of this table (`build-p29q4-102`) was built with the fp8 KV route compiled out (the fork's build recipe copied `STRATA_KV_FP8_BUILD=AUTO`; upstream always compiles it in), so it is NOT plain upstream as shipped; the fp8 route alone is worth +19.9% short and +26.0% edit decode on this card (T-2413). The label "our tuned table" overstates it for Qwen4: our 73-row table against the upstream nightly table is flat (prefill +0.02 / -0.05 / +0.30%, text 0 of 25 different, T-2411). The comparison against upstream `main` with its defaults is T-2414.**

| case | stock v0.2.29 (tok/s) | recipe (tok/s) | gain vs stock | gain vs stock with the new MTP runtime | null |
|---|---|---|---|---|---|
| short decode | 122.7 | 160.0 | **+30.40%** | +23.08% | 0.00% |
| edit decode | 188.4 | 305.4 | **+62.06%** | +57.50% | 0.80% |
| prefill, 3K prompt | 1,379.9 | 3,337.9 | **+141.89%** | +141.11% | 1.48% |
| prefill, 10K prompt | 1,556.0 | 3,729.7 | **+139.69%** | +139.76% | 0.34% |
| prefill, 64K prompt | 1,682.0 | 3,952.1 | **+134.95%** | +134.93% | 0.03% |

The stock numbers reproduce the earlier engine-speed review (short 122.7 vs 122.6, edit 188.4 vs 187.8, 3K 1,379.9 vs 1,369, 64K 1,682.0 vs 1,683; T-2389). Bridges from the same card: our previous delivered engine (v0.2.27 content, previous runtime) against stock was +5.99% / +7.67% / +30.40% / +63.39% / +81.16% (short / edit / 3K / 10K / 64K), and the recipe against it +23.03% / +50.52% / +85.49% / +46.70% / +29.70%; the new MTP runtime alone on stock gives short +5.95%, edit +2.89%, prefill +0.3% or less. Against the merged tree without K=4 the `--spec 4` step adds +3.57% (short) and +5.63% (edit) (T-2391).

Read these numbers with these limits:

- **The lead depends on the recipe.** It needs the fork's environment, `--spec 4`, the new MTP runtime and our table; none of it is a tier or a default (the tier data is unchanged and the tier screenshots below are unchanged). The numbers are not a claim for other cards, quants, PCIe generations or other models: Qwen3.6, Inkling and Flash-Next were not re-measured on v0.2.29.
- **The text is not identical.** Against our previous delivered engine 8 of 25 greedy requests differ (null 4 of 25, T-2391); between two starts of the same build about 4-5 of 25 differ (5 of 25 against a null of 5 of 25, T-2395). The task gate (100 code-edit tasks x 3 reps per arm, margin 5 pts) found the recipe not worse than 5 pts: 68.7% against 68.3%, +0.3 pts, 95% interval [-2.2, +2.7] (T-2392): non-inferior on that task type, not identical, and no other task type was gated.
- **The draft policy can start in a slow mode.** In some starts the draft-window policy settles on short lookup windows and the edit case runs at 172 instead of 210 tok/s (the same engine family, T-2399 .. T-2404); the main build was GOOD in 12 of 14 starts we tabulated (the two others are arms with the lookup windows switched off by design) and the dev build only in 3 of 18 (T-2402). The cause is read in source and a default-off fix exists, but its box card is PENDING (T-2406): the table above is the measured speed, not a guarantee for every start.
- **Intel / SYCL code.** The merge of the 62 upstream Intel Arc / SYCL commits is verified only for this card: builds, the test table and the speed card are identical to the tree without them (T-2394, T-2395); the SYCL code itself was never compiled or run here.
- Two starts per arm; the `ours` bridge arm had one start in the slow mode (null 19.7% on edit), so its edit ratio is not used above.

**Opt-in setting: a shorter MTP draft chain (off by default in the engine; not part of any tier, preset or of the recipe above; since 2026-12-11 the launcher sets it by default on one card, see the last sentence of this block).** Set both variables in the environment of the serve process, next to the recipe's environment; nothing else changes. If either is unset, the build behaves as the published build (MEASURED, T-2435):

```
STRATA_MTP_DROP_TAIL=1 STRATA_MTP_MIN_CUM_P=0.3
```

Exact by construction: only the MTP draft chain length changes, every draft is still verified. `STRATA_MTP_DROP_TAIL=1` drops the low-confidence tail of the chain; `STRATA_MTP_MIN_CUM_P` stops the chain when the running product of the draft probabilities falls below the value (0 = off). MEASURED on one card only: RX 7900 XT (gfx1100), ROCm 10.2, Qwen4-35B-A3B UD-IQ4_XS (q4_lite), the psync_k4 recipe (fork environment, K=4, mtp-rt-1207, `--prefill 8192`, tuned table, lookup 10,12,16), the published positives build as the reference, n=5 of 6 starts in the same draft band (edit >= 290 tok/s): short decode +10.3% (null 0.2%), edit decode +10.3% (null 0.4%), prefill 3K +0.3% (null 1.6%), 10K +0.1% (null 6.0%). One of the six starts landed in a slow draft mode (edit 223, short 158 tok/s); with that start included the plain means are short +8.4% and edit +4.1%. With both variables unset the new build equals the published build (short +0.0%, edit +0.0%, n=6 of 6). T-2435; the first card of the switch on the Waves build is T-2433. Other GPUs, quants and models are unmeasured, and the original author measured the switch negative on another model (tokens per round 2.47 -> 2.27), so do not set it elsewhere without measuring. Quality: token forcing (48 requests, margin 0.5 pt) PASSED on the Waves build: the three arms mismatch 12.763%, 12.806% and 12.816% against the two stock scorings 12.837% and 12.795%, differences -0.053 / -0.011 / -0.000 pt, 90% intervals about +-0.18 pt, 0 large-margin events (T-2434). The same gate on the positives build PASSED: switches unset +0.133 pt (90 % [-0.015, +0.286]), the pair +0.005 pt ([-0.113, +0.121]), 0 large-margin events (T-2438). With the small environment of the launcher (not the recipe's) the gain of lookup 16 + this pair is edit +17 % to +28 %, short about -1 %, prompt unchanged (T-2441, T-2443); with the recipe's environment edit +33.9 % (T-2439); without the lookup windows the pair gives nothing (T-2437). Greedy text is not bit-stable across engine starts (ref against ref2 differs in 5 of 25 requests), so token forcing is the exactness evidence, not a text diff. Since 2026-12-11 the launcher (not the engine) sets the pair together with the lookup windows `--lookup-max-t 16 --lookup-sizes 10,12,16` by default: `main` carries it (fork pull requests #16, #17 and #22, promoted by #23, commit `fa54cdc87`) for a Qwen4 UD-IQ4_XS start on the HIP program `strata` when every HIP card of the PC is a gfx1100, the draft layer is on, K is 3 or 4 and the engine is at least 0.1.79 (the gate version is a placeholder: open owner decision, MOD_PLAN.md section 0). Measured on one RX 7900 XT only (T-2441, T-2443). `STRATA_LOOKUP_DT_DEFAULT=0` turns it off; any `--lookup-max-t` or `--lookup-sizes` flag, or any of `STRATA_MTP_DROP_TAIL`, `STRATA_MTP_MIN_CUM_P`, `STRATA_LOOKUP_MAX_T` set by the person, stops it.

**Table 1. Default-safe wins** (exact, or text within the run-to-run null; on by default or one documented setting)

| model / pack | how | reference arm | result (MEASURED n=3) | text vs reference | source |
|---|---|---|---|---|---|
| Qwen4-35B-A3B UD-IQ4_XS (q4_lite) | `--kv fp8` code compiled out: dev default on gfx1100 | stock build | short decode 101.6 -> 124.3 tok/s (+22.4%); edit 135.6 -> 172.6 (+27.3%); 3K prefill flat (-0.4%) | within the null (4 vs 5 of 25 requests differ); bit-identity expected, not proven | q4dfp8c; T-2280, T-2298 |
| same | tuned hipBLASLt table (101 rows) | same binary, table not applied | prefill 1359.1 -> 1787.9 (+31.5%, 3K), 1551.6 -> 2025.9 (+30.6%, 10K); decode flat | within the null (5 vs 5 of 25) | q4dhlt, q4dhltq; T-2288 |
| same | `--prefill 8192` | stock build, default chunk | 64K prefill 1673.4 -> 2326.9 (+39.0% +-1.0%); short and 3K flat | identical on the compared cases | nbq4c1 |
| Flash-Next IQ2_XS | `STRATA_GDN_CHUNKED=1` | switch unset | 64K prefill 2296.8 -> 2411.8 (+5.0%) | token-forcing gate class A: diff -0.027 pt, 90% [-0.220, +0.184] | T-2207; nbgdnqg-iq2 |
| Qwen3.6 UD-Q4_K_XL, on top of the FA stack | `STRATA_Q36_FA_FAST=1` | FA stack without it (rc build) | prefill +1.8% (32K, 1302.2 -> 1325.3), +3.0% (64K, 1033.4 -> 1064.7) | identical to the plain flash kernel; **the FA stack itself is lossy** (Table 2) | nbfafast4 |

**Table 2. Lossy opt-ins** (default off; the measured quality cost is stated; KV-width opt-in reference KL 0.0009-0.0010)

| model / pack | how | reference arm | result | measured quality cost | source |
|---|---|---|---|---|---|
| Qwen4 KB env bundle (`STRATA_SH_STREAM=1`, `STRATA_SIDE_MIXER=2` + six names) on the Exact tier | env switches | exact tier | short decode +9.25%, edit +8.24%, 3K prefill -0.26%, 64K +0.11% (n=3); the pair alone +5.97% / +7.71% | text 7 of 25 vs null 8 of 25 (kbenv), 6 of 25 (pair): within the null; measured on the exact tier only | T-2356, T-2357 |
| Qwen4 final tiers as arms (nbq4n3, n=2, vs the DELIVERED Exact, NOT vs stock; the Exact-vs-stock gains still apply on top) | Exact + pair / Balanced / Max | delivered Exact | Exact: short +5.99%, edit +7.80%, 3K +0.82%, 64K -0.01%; Balanced: +9.24% / +9.93% / +1.15% / +0.71%; Max: +9.20% / +7.99% / +3.04% / +5.74% | text 6 / 7 / 7 of 25 differ vs a null of 9 of 25: within the null | T-2362 |
| Qwen4 full stack (nofp8 + table + pf8192 + `STRATA_PF_HCDOWN=1`) | all four | stock build | short decode +22.4%; prefill +32.2% (3K), +83.6% (64K); with `STRATA_GDN_CHUNKED=1`: +37.1% / +92.7% | text differs more than the null (7 vs 4 of 25 requests); no KL tool for Qwen4. The Qwen4 task gate tg31b PASSED (code-edit tasks; Balanced stack -0.3 pts [-3.3, +2.5], with `STRATA_GDN_CHUNKED=1` -1.0 pts [-3.5, +1.5]; margin 5 pts) | nbq4s1, nbq4t1; T-2317 |
| Qwen4 `STRATA_PF_HCDOWN=1`, `STRATA_GDN_CHUNKED=1` (each alone) | switch | stock build | hcdown prefill +11.7% (3K) / +14.7% (64K); gdnchunk +2.4% / +2.8%; 16K prefill +15.6% / +2.5% (one start) | each **lossy-small**: text differs in 6 of 25 (hcdown) and 5 of 25 (gdnchunk) requests against a null of 2 of 25 (one start per arm) | nbq4c1, nbq4g1 |
| Qwen3.6 dense MMQ (`-DSTRATA_MMQ=ON` build, `STRATA_DENSE_MMQ=1`) | build option + switch | switch unset | prefill +31.6% (32K), +17.7% (64K) | KL 0.0029, top-1 96.9% (n=1 run); 32K text diverges at token 0; text differs in 11 of 26 requests (null 0 of 26); decode after the 32K read +0.3% +-5.8% at n=3 (no loss resolved; the -4.9% of one start was noise) | nbmq-dense-confirm, pf27cmpd3, nbdense-dec, nbfdkl2 |
| Qwen3.6 FA stack (`ATT_GROUPED` + `FA` + `FA_HEAVY_FIRST`) | three switches | switch unset | prefill +25.3% (32K), +60.8% (64K); short decode +6.2% +-2.5% (117.1 tok/s, drafts accepted 0.76) | KL 0.0022 (n=1 run); text diverges at token 68 (16K) / 0 (32K); differs in 7 of 26 requests (null 0 of 26) | nbmq-dense-confirm; T-2268; nbfdkl2 |
| Qwen3.6 FA + dense | both | switch unset | prefill +78.1% (32K), +111.0% (64K) | KL 0.0034 (about 3.4x the KV-width opt-in); the KLs do not compound (0.0034 vs 0.0051 sum); differs in 10 of 26 requests. **Task gate tg31a: PASS** (code-edit tasks, 100 tasks x 3 reps per arm: 60.0% vs the base 59.3%, +0.7 pts, 95% interval [-1.7, +3.0], base run twice: null +0.0): not detectably worse than 5 pts on this task type, never proof of equal | nbmq-dense-confirm, nbfdkl, nbfdkl2, tg31a; T-2312, T-2313, T-2321 |
| Qwen3.6 W11 fused experts (`STRATA_Q36_FUSED_W11=1`) | switch | switch unset | prefill +7.3% (32K), +4.4% (64K); decode flat | **NOT exact:** KL 0.0018, top-1 95.4% (n=1 run); 5 of 24 prompts diverge | mqs1952w11, pf27cmpw3 |
| Inkling-2-Mini FAST bundle (`STRATA_INK_GFX11_FAST=1`) | switch | stock arm | prefill 1524.4 -> 2572.2 (+68.7%, 4K), 1218.3 -> 2216.1 (+81.9%, 32K), 1019.8 -> 1911.3 (+87.4%, 64K); decode +1.9% / -0.9% / -0.8% (n=3, spreads 0.02-0.36%) | **NOT bit-exact:** KL 0.00235, top-1 96.9%, dNLL -0.011 (class FAIL of the near-class KL gate); the smoke text differs (3K diverges after 1 token) | nbinkfast-conf2, nbinkfast-kl2, nbinkfast-sm2 |
| Inkling `STRATA_HIP_MOE_I8=1` | switch | stock arm | prefill +7.0% (4K), +6.1% (32K) | smoke differs (3K text diverges at the first token) | nbinkm8c2 |
| Inkling `STRATA_INK_GQA_SHARED` | switch | stock arm | SCREEN (n=1): decode +20.2% at 32K (+2.2% at 4K) | KL 4.4e-4 (earlier build); text differs (near class) | T-2278 |
| Inkling extras on the candidate build: `STRATA_INK_VERIFY_ECAP=2`, `STRATA_INK_DF2_KV_COST=0.54`, `STRATA_INK_SYNC_H2D`, `STRATA_INK_ROUTE_TRACE`, `STRATA_INK_LOOKUP=4` (the +20.2% above belongs to GQA_SHARED only, not to VERIFY_ECAP) | switches | stock arm | SCREEN (n=2): VERIFY_ECAP edit decode -3.50% (control spread 16.0%), 4K / 32K +0.07% / +0.06%: FLAT; DF2_KV_COST edit +4.62% (spread 16%), 4K -0.58%, 32K +2.05%: FLAT; SYNC_H2D decode -0.16% / -0.43%: FLAT; ROUTE_TRACE decode -1.07% / -1.08%: TOOL-OK; LOOKUP edit decode +17.25% (only just above the 16.0% spread), 32K decode -3.08%: PASS by the screen rule, confirm pending | text identical to stock on the edit (307 chars) and S4 (425 chars) prompts | T-2335 |
| Qwen3.6 `--max-context 81920` (ctx82k) | flag | 131K context | 32K decode 46.4 -> 51.1 (+10.2% +-4.8%); prefill flat | text differs; the cost is an 82K context instead of 131K | nbs1-q36res3 |
| Flash-Next IQ2_XS ECAP (`--profile pancake`, base v0.2.24) | profile | stock v0.2.24 tag | edit +92.1% cold / +39.6% warm, short +9.4% / +6.2%, 32K decode +12.1% (single starts, harness MUDDY) | lossy; history task gate on the v0.2.27 build -3.0 pts [-7.0, +0.7], inconclusive; **not re-measured on v0.2.27** | T-2007, T-2157 |
| Flash-Next Q2_0 ECAP (lowered gate, v0.2.27, n=4) | switch | harness base | edit decode 150.6 -> 192.8 (+27.6%); short and 64K decode no difference; a second run (n=3) edit +19.0%, short +7.9% | all three gates pass on this build: task gate +1.1 pts [-2.2, +6.7], history gate -0.3 pts [-3.7, +3.0], token forcing class A | T-2171, T-2197; T-2189, T-2190, T-2196 |
| Flash-Next IQ3_S arena + overlap (`--profile pancake-iq3`, experimental) | profile | **our resident stack, not stock** | edit 83.5 -> 177.7 / 83.1 -> 182.1 (n=2 pairs); the v0.2.27 trio against stock is MUDDY: no claim | exact placement, gates PASS (class A; history 204/300 vs 207/300) | T-2036, T-2072, T-2150 |

**Table 3. Tested and NOT confirmed** (so nobody repeats them)

| item | result | source |
|---|---|---|
| L11 raw buffer weights (`STRATA_HIP_RAW_BUFFER_WEIGHTS=2`), IQ2_XS stack | microbenchmark +9.4%; end to end +1.6% +-5.6% (32K decode), short +6.4% +-7.4%, edit -1.7% +-3.0% (n=3). It is on in three shipped presets by owner order and KEPT by the owner's decision of 2026-12-08 ('very small gain, we can keep it': within the noise) | T-2253; nbkn-rb2c; T-2348 |
| Qwen3.6 re-tuned hipBLASLt table (93 rows, 20 new for the 5 f16 shapes the FA + dense stack uses) | short decode -0.1% +-0.4%; 32K prefill +0.0%; 64K prefill -0.0% (n=3); text identical (0 of 26): the shapes missing from the table are not a bottleneck. **Dropped** | nbq36tune, nbq36tab, nbq36tabt |
| Qwen3.6 `--hybrid-rows 256`, `STRATA_RDNA_Q6K=1` (rq) | +0.7% +-9.7% / +0.9% +-6.5% at 32K decode (n=3); the earlier +7-8% / +6.2% were n=1 | nbs1-q36res3 |
| Qwen4 speculative draft K, min-p, PLE placement | K=3 is best (K=2 -3.9% short, -9.9% edit; K=4 +0.6% / -2.6%); min-p no signal (one start per arm); PLE mmap -1.8% / ram flat | q4dspec, q4dminp, q4dple |
| Inkling prefill chunk size; Q8 trunk | chunk 8192 / 4096 / 1024 flat to 0.3%; Q8 trunk +7.3% inside a wide spread (q8qkv +5.9% at 32K only) | T-2277; nbinkq8-screen2 |
| Qwen3.6 expert-MMQ part | never measured (the arm was inert; the expert MMQ code is dead in dev) | T-2291, T-2297 |
| Dense MMQ on Flash-Next IQ2_XS (`STRATA_DENSE_MMQ=1`, `-DSTRATA_MMQ=ON` build) | the switch applied (census: 111 dense GEMM calls per run served) and gave no gain: 10K prefill -1.85%, 32K prefill -1.97% (n=2, noisy: reference spreads 20-39%); short decode -14% unresolved (spread 44%). The dense weights are small (about 1.4 GiB in the Q2_0 pack); **dropped** | nbmmq-iq2; T-2322 |
| Dense MMQ on Qwen4 | **MEASURED NEGATIVE** (stage `nbmmq-q4b`, arm with a `STRATA_PF_PAD=0` control): dense vs the exact base prefill -4.55% at 3K and -9.27% at 64K, decode unchanged (122.5 vs 122.55 tok/s); `STRATA_PF_PAD=0` alone is neutral. Dense MMQ is a Max-tier member of the Qwen3.6 family only; Qwen4 gets none (the earlier arm was inert: T-2323) | nbmmq-q4b; T-2323 |
| Qwen3.6 decode after the 32K read with dense / FA | no loss at n=3 (dense +0.3% +-5.8%, FA -1.3% +-4.6%, FA + dense -1.6% +-3.8%); the -4.9% of an earlier one-start run was noise. A -5% loss cannot be excluded for FA + dense | nbdense-dec |

**What this does not show.** *Default-safe* means exact or text within the measured run-to-run null, with no case worse than -3%; it does not mean proven bit-identical. Every comparison in Tables 1-3 is against Strata v0.2.27 on this box (Table 0 is against stock v0.2.29) (the three Flash-Next profile rows are on the v0.2.24 base or against our own stack, as labelled): nothing here is compared with llama.cpp or any other engine (third-party comparison: not measured). The lossy rows have a KL or text measure only; the end-to-end task gate is still missing for the Qwen3.6, Qwen4 and Inkling stacks (a token-forcing gate cannot be built for Qwen3.6, which has no `STRATA_LOGPOS`), and Qwen4 has no KL tool. Text checks are one start per arm. Written 2026-12-07 from the box verdicts of T-2276 .. T-2301 and the stages named in the rows; other boxes, quants and PCIe generations are not covered. The earlier, longer tables are kept in the [appendix](#development-history-and-full-measured-tables).

## Install

**Status:** pancake-strata has no installer or release of its own yet. The installers and `curl | sh` lines in the upstream documentation fetch Niko1221/Strata releases, which do not contain pancake's engine changes. Pancake is installed from a source checkout of this repository; the install tiers below exist on the `dev-v0227` line.

**Linux (the measured platform), quick start**

```sh
git clone https://github.com/rocktboy1982/pancake-strata.git
cd pancake-strata && git checkout dev-v0227
./setup.sh                      # interactive setup: model, run config
./setup.sh --profile stock      # opt out of our default profile (plain upstream behaviour)
```

`./setup.sh` writes the exact `pancake-exact` profile by default, but only on one gfx1100 card, HIP, Flash-Next IQ2_XS; every other setup gets the config it always got. Lossy members are opt-in only (`--profile pancake`, `--profile pancake-iq3`). The HIP build needs ROCm; see [Build from source](#build-from-source).

**Windows:** `START-HERE.bat` runs the same setup (`terminal/setup.py`), so the same options and the same data file apply. The documented Windows path is a CUDA build; GPU numbers in this file all come from the Linux box. On an NVIDIA card every tier is Exact = upstream's behaviour and no pancake speed-up is claimed (the only Windows measurement is the GTX 1660 Ti row under [Supported hardware](#supported-hardware-and-models)).

**Tier choice, tune-up and the wizard.** Run setup without options and it asks which tier and which tune-up you want (a plain stdin/stdout wizard with a safe default on Enter). The non-interactive form:

```sh
python terminal/setup.py --install-tier exact|balanced|max --tune none|small|large --yes --model <model> [--dry-run] [--plan-json]
```

`STRATA_INSTALL_TIER` sets the tier from the environment. `--dry-run` prints the plan and changes nothing; `--plan-json` prints it as JSON for the Windows setup and the app. A small tune-up takes minutes and is exact; a large tune-up takes hours, is opt-in and is not fully shipped yet. The full description, the data file and a real wizard transcript follow.

### Install tiers: exact, balanced, max (and the tune-ups)

Optimised for AMD RDNA 3. The measured tiers target RDNA 3 (gfx1100: RX 7900 XT / XTX, the gfx11 family, ROCm 10.2 on Linux). RDNA 3 has wave32 matrix instructions (WMMA) but no FP8 matrix cores, and 20-24 GB on the 7900 cards. Why each speed-up is RDNA 3-specific, as far as the code and the evidence say: the Qwen4 `nofp8` build removes the compile-time FP8 KV code from the RDNA 3 build (measured +22% decode; the cause is inferred: that code only costs time on a chip without FP8 matrix cores); the Qwen3.6 FA stack uses a WMMA flash kernel for gfx11; W11 and the dense MMQ path are int8 WMMA / MMQ kernels with the RDNA 3 configurations; the Inkling FAST bundle is the gfx11 fast set; hipBLASLt tuning tables are per GPU and per library version. Every number below was measured on one RX 7900 XT (Linux box, 2026-12-07); the numbers are in `terminal/data/install-tiers.json` with their ledger source, and that file is the source of truth.

Choose with `python terminal/setup.py --install-tier exact|balanced|max` (also `STRATA_INSTALL_TIER`; an explicit setting of yours always wins over a tier member). The option is named `--install-tier` because `--tier` already means Ling's memory tier. Default `exact`. On a GPU the tiers were not measured on (NVIDIA / CUDA, RDNA 2, RDNA 4, CDNA, any other arch, two cards sharing a model) every tier changes nothing: exact is today's defaults, and the wizard says `optimised for AMD RDNA 3; nothing measured on <your GPU>: only Exact is offered`. To get tiers for another GPU, the tune-up measures your own card, and a contributor can add measured entries to `install-tiers.json`.

| Tier | What it contains | Cost in quality | Speed on the RX 7900 XT (stock Strata -> tier, tok/s) |
|---|---|---|---|
| Stock Strata (upstream v0.2.27) | the reference: upstream defaults | none (it is the reference) | Qwen4 decode 100.2, 3K prefill 1338.7, 64K prefill 1675.2; Qwen3.6 32K prefill 1040.7, 64K prefill 642.8; Inkling 4K prefill 1524.4, 32K decode 45.6 |
| Exact (ours, default) | upstream defaults plus our speed-ups that do not change the answers. Qwen4: nofp8 build default, tuned hipBLASLt table, `--prefill 8192`, `STRATA_SH_STREAM=1`, `STRATA_SIDE_MIXER=2`. Flash-Next IQ2_XS: `STRATA_GDN_CHUNKED=1`. Qwen3.6 and Inkling: nothing proven exact yet, so the tier is the defaults | none: same answers as upstream within the run-to-run noise | Qwen4 members: tuned table +31% 3K prefill, `--prefill 8192` +39% 64K prefill (the stack as one arm: weighted prompt rate 1.32x in a 25-request check, one start per arm); IQ2_XS +5.0% 64K prefill |
| Balanced | exact plus lossy members with a small measured cost (KL <= 0.0025). Qwen4: `STRATA_PF_HCDOWN` (no KL tool yet; task gate tg31b PASS) and the six env names of the KB bundle (`STRATA_HIP_QUEUE_PRIME`, `STRATA_EXP_MODE`, `STRATA_VERIFY_QDEDUP`, `STRATA_GR_Q8_DOWN_MODE`, `STRATA_GR_Q8_PFS`, `STRATA_QFUSE_HC_LOCAL`). Qwen3.6: the FA stack, FA_FAST (inside the FA stack: it needs it and costs no quality over it; +1.8% 32K / +3.0% 64K prefill), W11 (combined measurement unverified). Dense MMQ is not in Balanced. Inkling: `STRATA_INK_GQA_SHARED` (decode focus) | Qwen3.6 KL 0.0022 (FA stack), 0.0018 (W11); Inkling KL 4.4e-4 (screen n=1); Qwen4 text differs in 6 of 25 prompts against a null of 2, task gate PASS (-0.3 pts) | Qwen4 decode 100.2 -> 122.6, 64K prefill 1675.2 -> 3075.7; Qwen3.6 32K prefill 1040.7 -> 1304.0, 64K 642.8 -> 1033.6; Inkling 32K decode 45.6 -> 54.8 |
| Max | everything conflict-free that is faster. Qwen4: + `STRATA_GDN_CHUNKED` (task gate PASS, -1.0 pts; no dense MMQ on Qwen4: measured negative). Qwen3.6: + dense MMQ (Max only, RDNA 3 only: needs an engine built with `-DSTRATA_MMQ=ON`, otherwise skipped with a line; alone +31.6% 32K / +17.7% 64K prefill, no decode or short-prompt gain, largest KL of the Qwen3.6 parts) and `--max-context 81920`. Inkling: the FAST bundle (prefill focus; the engine refuses it together with GQA_SHARED) + `STRATA_HIP_MOE_I8` + `STRATA_INK_DEC_FUSE=31` | Qwen3.6 KL 0.0029 (dense MMQ), 0.0034 with the FA stack, plus 82K context instead of 131K; Inkling FAST KL 0.00235, MOE_I8 KL not measured | Qwen4 64K prefill 1675.2 -> 3228.1; Qwen3.6 32K prefill 1040.7 -> 1853.5, 64K 642.8 -> 1356.3; Inkling 32K prefill 1218.3 -> 2216.1 |

Status words in the data file: `measured` (the combination is covered by the evidence), `provisional` (members measured one by one or screened at n=1; the combined tier is not measured), `pending-gate` (waits for a task gate). Today the Qwen4 Exact tier is `measured` (the final Exact as an arm for speed and text, nbq4n3, T-2362); the Qwen4 Balanced and Max tiers are `measured` too (speed as arms and text within the null, T-2362; the task gate `nbtg-q4n`, T-2364, PASSED on the shipped env sets: +0.2 and +1.2 pts against 67.5%); every other tier is `provisional`. The Qwen4 Balanced and Max stacks have passed the task gate `tg31b` (code-edit tasks only; PASS means not detectably worse than 5 pts, not equal); the Qwen4 tuned table ships in the repo (`terminal/tools/hip/gfx1100-hipblaslt-100500-q4.txt`) and is applied. The Inkling task gate `tg31c` (arms fast-moe8 and gqa on the older dev27 Inkling binary, 100 tasks x 3 reps, code-edit tasks) PASSED: fast-moe8 65.7% vs base 64.7%, +1.0 pts [-1.3, +3.7]; gqa 64.3%, -0.3 pts [-2.3, +1.3] (T-2346; not the all-in stack); the Qwen3.6 Max tier has no pending gate (its combination was never gated as one arm, so it stays `provisional`). Exact means the same math and no measurable quality loss; it is not a promise of token-identical text, because greedy decoding can diverge after one different token. A tier prints one startup line (`tier: balanced (gfx1100, qwen36): N switches applied: ...; lossy members: ...`) and, for the lossy ones, a `LOSSY:` notice.

Tune-ups, `--tune none|small|large` (default none): `small` takes minutes and is exact: this PC's own hipBLASLt table where the tuner is shipped (AMD; a table only picks a GEMM algorithm), plus the cheap per-system picks setup already makes (MTP, hybrid rows, prefill chunk); on NVIDIA there is no GEMM tuner, so it only reports what setup picked. A user table overrides the shipped one. `large` is opt-in and takes hours: it refuses while an engine runs, runs the small tune-up, measures stock and the tiers (n=3 at short / 32K / 64K, plus a stock-vs-stock null), recommends a tier by the rules (exact always allowed; balanced only with KL <= 0.0025, at least 5% decode or 2% prefill and a task gate that is not REJECT; max only if you allow lossy) and can be resumed after an interrupt. Measured vs design: the recommendation logic, the resume state, the GPU guard and the small-tune plan are code with host tests; the per-tier measurement entry point is NOT shipped yet (a server start per tier plus the `terminal/strata_cli/bench.py` phases reduced to tok/s), so `--tune large` prints what is missing instead of running. No shape census file for a user model ships either, so the small tune-up skips the table step until one does.

Wizard (plain stdin/stdout, a safe default on Enter; `--yes`, `--no-interactive` or an explicit `--install-tier` skip it; `--dry-run` prints the plan and changes nothing; `--plan-json` prints it as JSON for the Windows setup and the app, which pass the same options to `setup.py`). A real transcript, generated from the code with scripted answers:

```text
This PC: gpu AMD Radeon RX 7900 XT, arch gfx1100, vram_gb 20.0, ram_gb 64.0, disk_gb 900.0, os linux, backend hip, runtime ROCm 10.2
Optimised for AMD RDNA 3 (gfx1100: RX 7900 XT / XTX; the gfx11 family; ROCm 10.2 on Linux). Every measured tier member below was measured on one RX 7900 XT.
Exact: same answers as upstream Strata, with our exact speed-ups  [measured]
  the defaults (nothing proven faster AND exact for this pack)
  speed: n/m (no measured gain for the tier as a whole)
  THIN: no exact speed-up has been found for Qwen3.6 yet beyond what the dev defaults already carry; the exact tier is the defaults (+ the hipBLASLt table mechanism where the engine package ships a table). Nothing was added to pad it.
Balanced: exact plus a few small, measured quality differences for more speed  [provisional]
  exact + the FA stack + FA_FAST + W11 (combined measurement UNVERIFIED)
  decode_short: 110.2 -> 117.0 tok/s (+6.2%)
  prefill_32k: 1040.7 -> 1304.0 tok/s (+25.3%)
  prefill_64k: 642.8 -> 1033.6 tok/s (+60.8%)
  (FA stack only (FA_FAST / W11 add +1.8..3.0% / +4.4..7.3% on their own; the three together are UNVERIFIED))
  FA_FAST runs inside the FA stack (it needs it) and adds no quality cost over it: identical to the plain flash kernel (+1.8% 32K / +3.0% 64K prefill). It is not in Exact because the FA stack itself is lossy (FP16 level) and it is off in a plain install.
  LOSSY: text differs from the default in some prompts (measured mean KL 0.0022 against the default): see the ledger rows of the FA stack and W11 (status: provisional)
Max: everything that is faster; larger quality cost, measured below  [provisional]
  balanced + dense MMQ (needs a build with -DSTRATA_MMQ=ON) + the 82K context
  prefill_32k: 1040.7 -> 1853.5 tok/s (+78.1%)
  prefill_64k: 642.8 -> 1356.3 tok/s (+111.0%)
  decode_32k: 47.2 -> 52.0 tok/s (+10.2%)
  (FA + dense MMQ prefill; decode_32k is the ctx82k gain)
  Dense MMQ is offered in Max only, on RDNA 3 with the Qwen3.6 engine: it has the largest KL of the Qwen3.6 parts (0.0029 alone, 0.0034 with the FA stack) and its gain is long-prompt prefill only (+31.6% at 32K, +17.7% at 64K alone), none on decode or short prompts. It needs an engine built with -DSTRATA_MMQ=ON (HIP): without it the member is skipped.
  LOSSY: text differs from the default in some prompts (measured mean KL 0.0034 against the default): plus a context trade: 82K context instead of 131K (status: provisional)
  skipped: STRATA_DENSE_MMQ skipped: the binary was not built with -DSTRATA_MMQ=ON
Which install tier? [exact/balanced/max] (Enter = exact) 
> max
  none: no measurement
  small (a few minutes): this PC's own hipBLASLt table where a tuner is shipped (AMD), the cheap per-system picks that already exist; exact
  large (hours, opt-in, can be resumed): runs the small tune-up, then measures the three tiers on this PC and recommends one
Tune-up for this PC? [none/small/large] (Enter = none) 
> small
Plan:
  Max: everything that is faster; larger quality cost, measured below  [provisional]
    balanced + dense MMQ (needs a build with -DSTRATA_MMQ=ON) + the 82K context
    prefill_32k: 1040.7 -> 1853.5 tok/s (+78.1%)
    prefill_64k: 642.8 -> 1356.3 tok/s (+111.0%)
    decode_32k: 47.2 -> 52.0 tok/s (+10.2%)
    (FA + dense MMQ prefill; decode_32k is the ctx82k gain)
    Dense MMQ is offered in Max only, on RDNA 3 with the Qwen3.6 engine: it has the largest KL of the Qwen3.6 parts (0.0029 alone, 0.0034 with the FA stack) and its gain is long-prompt prefill only (+31.6% at 32K, +17.7% at 64K alone), none on decode or short prompts. It needs an engine built with -DSTRATA_MMQ=ON (HIP): without it the member is skipped.
    LOSSY: text differs from the default in some prompts (measured mean KL 0.0034 against the default): plus a context trade: 82K context instead of 131K (status: provisional)
    skipped: STRATA_DENSE_MMQ skipped: the binary was not built with -DSTRATA_MMQ=ON
  needs a build with -DSTRATA_MMQ=ON (HIP): this install's engine lacks it, so that member is skipped until the engine is built with it
Build the engine with -DSTRATA_MMQ=ON (setup --build; takes a while)? [yes/no] (Enter = no) 
> yes
  noted: run the repeat command below; the build options are NOT passed on by setup yet (design), so the member stays skipped until they are
  env: {'STRATA_Q36_ATT_GROUPED': '1', 'STRATA_Q36_FA': '1', 'STRATA_Q36_FA_HEAVY_FIRST': '1', 'STRATA_Q36_FA_FAST': '1', 'STRATA_Q36_FUSED_W11': '1'}   options: --max-context 81920   build: none
  tune-up: small (a few minutes): this PC's own hipBLASLt table where a tuner is shipped (AMD), the cheap per-system picks that already exist; exact
to repeat this without questions: python setup.py --install-tier max --tune small --yes --model qwen3.6-35b-a3b-ud-q4_k_xl --build
Apply this plan? [yes/no] (Enter = yes) 
> yes
```

Flash-Next packs: IQ2_XS is in the data (exact: `STRATA_GDN_CHUNKED=1`, +5.0% 64K prefill, gate class A; nothing further measured); IQ3_S and Q2_0 tiers are ingested in the data file (status `provisional`; `exact_tier_depth` stays `pending-data` only because no stock reference run exists; `ingest_packs` in `install_tiers.py` reads the per-pack table). Dropped members are never offered: the IQ3_S ECAP profile was removed from the release candidate and IQ3_S was MUDDY in the rc receipt; the Q2_0 ECAP profile `pancake-q20` was written and merged into the delivery candidate on 2026-12-08 (with `pancake-q20-max`) and the IQ2_XS lookup-8 + suffix-6 option waits for its confirm. Qwen3.6 and Inkling have a thin Exact tier on purpose (nothing proven exact beyond today's defaults; nothing is padded).

Windows: the setup is the same `setup.py` (`START-HERE.bat`), so the same options and the same data file apply (caveat: the Windows package builder `package_windows.py` has a name pattern that does not match the `-q4` table file, so a Windows package build does not stage it into `tuning/`; the Linux path uses the file in the repo); on an NVIDIA card (for example a GTX 1660 Ti, CUDA) every tier is exact = today's defaults and the wizard offers only Exact. The members are HIP gfx11 kernels or build options (`-DSTRATA_MMQ=ON` is HIP only; nofp8 is gfx11-only AUTO); none was measured on CUDA, so none is claimed there. The desktop app's own installer screens are built from `app/desktop` and `app/host` and are not changed here; `--plan-json` is the surface they can call.

## Tune your system

Pancake's speed-ups are measured on one machine. This section shows how to get the part of them that fits yours, and how to measure your own gain. The method follows the repo skill [tools/skills/pancake-program/SKILL.md](tools/skills/pancake-program/SKILL.md): write down the machine, baseline stock against ours with drift control and fast-regime rows only, learn the noise floor, then screen, confirm and gate, with a quality gate for every lossy switch, and record every run.

### Quick path

```sh
# 1. Interactive: the wizard asks the tier and the tune-up (plain stdin/stdout, Enter = the safe default)
./setup.sh                                    # Windows: START-HERE.bat (same setup.py, same options)

# 2. Look first, change nothing
python terminal/setup.py --install-tier balanced --tune small --yes --model <model> --dry-run

# 3. Do it, without questions
python terminal/setup.py --install-tier balanced --tune small --yes --model <model>

# 4. The plan as JSON (for scripts, the Windows setup and the app)
python terminal/setup.py --install-tier max --yes --model <model> --plan-json

# 5. Back to Exact (the default); a profile of plain upstream behaviour is `--profile stock`
python terminal/setup.py --install-tier exact --tune none --yes --model <model>
```

`STRATA_INSTALL_TIER=exact|balanced|max` sets the tier from the environment. An explicit setting of yours (a `STRATA_*` variable or a server argument you gave) always wins over a tier member; setup prints a line for each member it kept out of the way.

Reading the output: setup prints one line such as `tier: balanced (gfx1100, qwen36): N switches applied: ...; lossy members: ...`. It names the tier, the GPU arch, the engine, what was applied and which members are lossy. A tier with lossy members also prints a `LOSSY:` notice that names the measured cost (for example a mean KL against the default). A member that cannot apply (a build option is missing, a table file is not shipped, another GPU) is listed as `skipped:` with the reason. No `LOSSY:` line means every applied member is exact.

### Which tier for me

- **Exact** if you want the same answers as upstream. It is stock Strata's defaults plus our exact speed-ups: the same math and no measurable quality loss. It is not a promise of token-identical text (see [Quality](#quality-what-exact-and-lossy-mean)). Stock Strata is only the reference every number is compared with.
- **Balanced** if you accept a small, measured quality change for more speed: exact plus the lossy members with mean KL <= 0.0025 against the default and, where a task gate exists, a verdict that is not REJECT.
- **Max** if you want everything that is faster and accept the larger measured quality cost (it can include a context trade, such as 82K instead of 131K on Qwen3.6). The wizard asks before it applies lossy members.
- **Another GPU** (NVIDIA, RDNA 2, RDNA 4, CDNA, other gfx11 cards): you get Exact, which is upstream's behaviour. Nothing was measured there. To get more, run the tune-up on your card or contribute measured entries (see [Report your results](#report-your-results)).

Why the gains are RDNA 3 specific: gfx11 has wave32 WMMA matrix instructions but no FP8 matrix cores (so dropping the compile-time FP8 KV code makes Qwen4 decode faster; the cause is inferred, not profiled), the Qwen3.6 flash kernel and the W11 / dense MMQ kernels are written for gfx11 WMMA, the Inkling FAST bundle is the gfx11 fast set, and hipBLASLt tuning tables are valid per GPU and per library version.

The measured gain per pack. The numbers are copied from the tier tables in [Pick your tier](#pick-your-tier), which are the source (they come from `terminal/data/install-tiers.json`); on any difference the tier tables win. Prefill is at 64K tokens, against stock, on the RX 7900 XT.

| pack | Balanced buys | Max buys | quality evidence | tables |
|---|---|---|---|---|
| Qwen4-35B-A3B (q4_lite) | decode +22.4% (build), 64K prefill +83.6% | 64K prefill +92.7% | task gate tg31b PASS (code-edit tasks) | [Qwen4](#qwen4-35b-a3b-q4_lite-engine) |
| Qwen3.6-35B-A3B | 64K prefill +60.8% | 64K prefill +111.0%, 82K context | KL 0.0022 / 0.0034; tg31a PASS for FA + dense | [Qwen3.6](#qwen36-35b-a3b-ud-q4_k_xl) |
| Inkling-2-Mini | decode +20.2% at 32K (screen) | 64K prefill +87.4% | KL 0.00044 / 0.00235 | [Inkling](#inkling-2-mini) |
| Flash-Next IQ2_XS | same as Exact in the tier table | same as Exact in the tier table | token-forcing gate class A | [Flash-Next](#flash-next-packs-iq2_xs-iq3_s-q2_0) |
| Flash-Next IQ3_S, Q2_0 | pending data | pending data | none yet | [Flash-Next](#flash-next-packs-iq2_xs-iq3_s-q2_0) |

Nothing that this README states is still running on the box; the final-head build check (`nbct`) is to run before the release. The Flash-Next confirm (nbai-iq2b), the Inkling cards and gate, and the Qwen4 text check are done (T-2342, T-2343 .. T-2346, T-2352).

### Small and large tune-up

**Small tune-up** (`--tune small`, minutes, exact). On AMD it builds this PC's own hipBLASLt table with the shipped tuner (`tune_hipblaslt`): a table only picks a GEMM algorithm and never changes what is computed. It also reports the cheap per-system picks that setup already makes (MTP, hybrid rows, resident experts, prefill chunk). A table you make overrides the shipped one. A step with a missing input is skipped with its reason: today the tuner step is skipped when the tuner binary is not in your install or when no shape census file (`shapes-canon.json`) ships for your model, and none ships for a user model yet, so in practice the small tune-up currently reports the per-system picks and writes a table only where those files exist. On NVIDIA there is no GEMM tuner. The Qwen4 table for gfx1100 and hipBLASLt 100500 already ships in the repo and is applied by the Exact tier without tuning.

**Large tune-up** (`--tune large`, hours, opt-in, resumable by design). The designed run: refuse while an engine uses the GPU, run the small tune-up, measure stock and each tier n=3 at short / 32K / 64K plus a stock-vs-stock null, then recommend a tier by rules (Exact always allowed; Balanced only with KL <= 0.0025, at least 5% decode or 2% prefill and a task gate that is not REJECT; Max only if you allow lossy). What is real today: the recommendation logic, the resume state and the busy-GPU guard are code with host tests. What is NOT shipped: the per-tier measurement entry point (a server start per tier plus the `terminal/strata_cli/bench.py` phases reduced to tok/s). So `--tune large` today runs the small tune-up and then prints what is missing instead of measuring; it recommends nothing. To measure by hand, use the next part.

### Advanced: measure and tune by hand

Different hardware wants different settings. This repo has the tools to find them. The method, in order (each step names a file in this tree):

1. **Write down the machine.** GPU arch and VRAM, CPU ISA and cores, RAM size and measured bandwidth, PCIe generation, ROCm version. `tools/pancake/pcie_link.py` (link), `tools/pancake/host_tune.sh --check` (read-only host report), `tools/pancake/flag_diag.sh` (per-flag diagnostics).
2. **Build** for your arch: `cmake -S . -B build-hip -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=<your gfx id>` (section 6). Run `ctest -L cpu` first.
3. **Baseline stock against ours on your machine** with `tools/pancake/abtest.py SPEC.json --out ...`: paired arms, a late repeat of the base arm to measure drift. Start from `bench/specs/1122-v24-iq3s-arena-confirm.json` or any spec in `bench/specs/`; run `python tools/pancake/spec_lint.py` first (it flags arm switches the engine does not read).
4. **Check the regime.** `abtest.py --regime-pause --regime-prefill-min N` discards starts whose cold prefill is below the fast-regime floor (the box uses 1780 tok/s at 32K); set your own floor from your slowest-normal start. Judge fast-regime rows only.
5. **Re-tune the GEMM table for your card.** Build `tune_hipblaslt` (`terminal/tools/hip/tune_hipblaslt.cpp`, steps in `docs/AMD_HIP.md`, "Tuning table"), run it with the ROCm you will use, and save the file as `terminal/tools/hip/<arch>-hipblaslt-<version>.txt` (or point `STRATA_HIPBLASLT_TUNING` at it). Compare prefill with and without it. On this box a retune took 205 s (T-2032).
6. **Screen, then confirm, then gate.** Screen each switch alone (one pair plus a late base), rescreen what looks good, then run the gates on lossy ones. The protocol is AGENTS.md "Flag testing protocol" (never batches, never one run). A single pair is a lead, not a result.
7. **Quality gates for lossy switches.** `tools/pancake/quality_gate.py` (token forcing, margin 0.5 pt) and `tools/pancake/task_gate.py` (task success, margin 5 pts; a history set for close variants). A gate shows "no measurable loss", not proof.
8. **Make a profile.** A profile is the delta between two preset files in `configs/pancake/` (`terminal/strata_control/pancake_profile.py`; `./setup.sh --profile NAME`). To support your card, add a preset and widen the `MEASURED` / `applies()` check; the default profile only acts where it was measured.
9. **Register the switches.** New `STRATA_*` names go into `terminal/data/settings-register.json` in sorted position (by hand, not regenerated), `python tools/settings_register.py --check` must exit 0, and classify the name in `conversation_disk_env.def`.
10. **Record every run** as a ledger row (`TEST_LEDGER.md`, next free `T-nnn`) in the same commit, with its raw output under `bench/results/<date>-<name>/`. `python tools/pancake/doc_check.py` must exit 0.

### How we decide

The evidence rules in one table (AGENTS.md rule 15 and the flag testing protocol; numbers are the owner's bars):

| rule | value |
|---|---|
| keep candidate | prefill >= +2% or decode >= +2% (decode bar lowered from +5% by the owner on 2026-12-10), and above the measured noise floor of that case |
| no case worse than | -3% |
| effort per feature | one screen, one confirm (n=3 paired), one quality check for a lossy switch; exact winners get a parity test once |
| rows that count | fast-regime rows only (a slow start is redone; fewer than 2 fast starts is MUDDY) |
| lossy members | need the KL gate and the task gate; Balanced needs KL <= 0.0025 and a task verdict that is not REJECT |
| stock vs ours | always paired (A-B-B-A) with a late repeat of the base to measure drift; a null run for text checks |
| what a gate means | PASS = not detectably worse than the margin (5 pts for task gates); never proof of equality |

### Use the skill: `pancake-program`

The repo ships a Claude Code skill: [tools/skills/pancake-program/SKILL.md](tools/skills/pancake-program/SKILL.md). It is a template and checklist for an **AI-assisted** analysis-and-enhancement program on a new model, quant or GPU, or for analysing a third-party field report. It is **not a one-click tuner**: it does not run benchmarks or change your settings by itself. It tells an agent (or you) what to do in what order and what evidence to demand.

- **Use it with Claude Code:** copy the folder to `~/.claude/skills/pancake-program` and run `/pancake-program` in the repo. Without Claude Code, read it as a checklist.
- **What it covers:** the intake sheet (target, hardware, goal, constraints), a baseline against stock with drift control, a limitations table (bytes per token, residency, launches, prefill paths), research workstreams (own history, fork notes, upstream issues, vendor material, papers, open exploration), idea triage with kill criteria, coding rules (default-off switches, register, parity tests), box stages and void-run checks, quality gates, and promotion and documentation rules.
- **Where it comes from:** it was distilled from this fork's IQ2_XS, IQ3_S, hipBLASLt, Inkling and Q2_0 programs.
- **Limits:** it assumes a box you can run benchmarks on, the harness of this repo, and an agent that can read the repo. Its owner rules (three documents only, positives hold verified winners only) are this fork's; adapt them if you fork the fork.

On your own card and model, with Claude Code: copy the skill folder, open the repo, run `/pancake-program` and give it the intake sheet (target model and quant, your GPU, CPU, RAM, PCIe, goal, constraints). It leads you through the same order as the manual method above: baseline of stock against ours with a late repeat, screen, confirm, gate, record. The agent proposes and writes the specs and rows; the measurements still run on a box you control, and the evidence rules in [How we decide](#how-we-decide) apply to what it reports.

### Report your results

- **A measurement:** add a row to `TEST_LEDGER.md` (next free `T-nnn` of its area table) in the same commit, with the raw output under `bench/results/<date>-<name>/`. Only three documents are maintained, `MOD_PLAN.md` (status and decisions), `TEST_LEDGER.md` (every test) and `LEADS.md` (unported ideas); do not create another one (AGENTS.md rules 1-3), and cite only those. Run `python tools/pancake/doc_check.py` before you commit.
- **A tier entry for another GPU:** `terminal/data/install-tiers.json` is the one data file for every tier member, its evidence and its status. Add the arch to the engine's `arches`, put each member under its tier with the evidence (numbers and ledger row), and set the status honestly (`provisional` until the combined tier is measured). A gain needs a reference value; a member moves between tiers only with a ledger row. Then run `python -m pytest terminal/tests/terminal/test_install_tiers.py terminal/tests/terminal/test_main_manifest.py -q` and regenerate the tier page with `python tools/pancake/gen_tier_page.py`.
- **A report from a card we do not have** is welcome: follow [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md), compare against a same-day run of stock, and say what you did not test.

## Supported hardware and models

**GPU families.** Pancake adds to upstream's support list; it does not remove from it. Upstream lists NVIDIA GeForce RTX 20 / 30 / 40 / 50, AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070 and AI PRO R9700 (RX 6800 / 6900 experimental), Intel Arc on Linux, Apple Silicon and AMD Strix Halo (THIRD-PARTY: upstream's hardware list, see [docs/INSTALL.md](docs/INSTALL.md)). What pancake itself measured or only compiled:

| GPU family | Pancake status |
|---|---|
| AMD RDNA 3, gfx1100 (RX 7900 XT 20 GB), Linux, ROCm 10.2 | **Measured: everything in this file.** The tiers apply here. ROCm 10.2 is the only version used for tests |
| AMD RDNA 3, other gfx11 cards (7900 XTX, 7800 / 7700) | Works as far as the engine goes (same arch family); **no pancake measurement**; the tiers are written for gfx1100 and not offered elsewhere |
| NVIDIA CUDA (GTX 1660 Ti 6 GB laptop, Windows, CUDA 12.8, sm_75) | Qwen4-35B-A3B Compact runs after three engine fixes (T-2295): decode 5.49 / 5.45 tok/s, a 2000-token prompt 24.9 / 24.4 tok/s (SSD-bound); random token ids, no pancake switches. Exact only |
| NVIDIA RTX 3060 (sm_86) | Removed from the test box on 2026-11-08 (AGENTS.md); CUDA stays buildable; no current measurement |
| AMD RDNA 2 / RDNA 4, CDNA, Intel Arc, Apple | **Untested** by pancake; Exact only |
| Anything with PCIe 3.0 or less than 62 GB RAM | Untested; the box numbers are at PCIe 4.0 and 64 GB |

**Models and packs.** Sizes are upstream's published figures (THIRD-PARTY, [docs/MODELS.md](docs/MODELS.md)); the VRAM figure is what the box has.

| model / pack | files and RAM | Pancake status | Where to get it |
|---|---|---|---|
| Qwen3.8-Flash-Next IQ2_XS | 39.2 GB file; experts about 35.5 GB must fit in RAM plus about 10 GB for the OS | measured: tuned stack, ECAP opt-in; IQ2_XS is the daily pack | ISTA-DASLab packs (via `strata launch` / setup) |
| Qwen3.8-Flash-Next IQ3_S | 54.8 GB file; experts 50 GB; the arena profile needs >= 62 GB RAM and a 58 GB memory scope | experimental profile; stock IQ3_S never measured | ISTA-DASLab packs |
| Qwen3.8-Flash-Next Q2_0 | 37.6 GB file; experts 34 GB | ECAP confirm n=4 (T-2171) | ISTA-DASLab packs |
| Qwen3.6-35B-A3B UD-Q4_K_XL | 22.9 GB; 32 GB RAM | measured: FA stack, dense MMQ, KV width options | Unsloth (MTP GGUF) |
| Qwen4-35B-A3B UD-IQ4_XS (q4_lite engine) | box pack; upstream lists a Compact quant | measured: nofp8, table, prefill chunk | upstream's setup |
| Qwen4-35B-A3B **Compact** (6 GB cards) | 23.0 GB on disk = 11.49 GB Compact + 11.52 GB PLE table; 13.9 GB RAM was enough with `--ram-budget-mib 2048`; the UD-IQ3_XXS GGUF route is about 30.6 GB (not tried) | GTX 1660 Ti: decode about 5.5 tok/s, SSD-bound (T-2295; MEASURED, n=2) | Strata's own Compact quant |
| Inkling-2-Mini SQ-10 / SQ-15 / SQ-20 (IQ3_S, UD-Q4_K_XL also offered) | 10.47 / 14.35 / 19.37 GB (IQ3_S 11.43 GB, UD-Q4_K_XL 17.63 GB); SQ-10 fits fully in the box's 20 GB | measured: FAST bundle, GQA_SHARED, MoE int8 | Strata packs on Hugging Face; GSQ-RCO; Unsloth |

## Build from source

Linux, HIP (the measured platform). The CMake root is `engine/` on the v0.2.27 lines:

```sh
cmake -S engine -B build-hip -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSTRATA_BUILD_TESTS=ON
cmake --build build-hip --target strata strata_tests -j2
ctest --test-dir build-hip -L cpu --output-on-failure     # also -L gpu (card alone), -L model
```

Never enable CUDA and HIP in one build. CUDA: `-DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86-real`. Keep the `build-hip` / `build-cuda` directory names (some scripts rewrite preset paths to them). For an offline build pass `-DSTRATA_GGML_DIR=<checkout>`.

| CMake option | Effect |
|---|---|
| `-DSTRATA_GEOMETRY=<name>` | model geometry of the build (for example `q4_lite` for the Qwen4 engine) |
| `-DSTRATA_ENABLE_HIP=ON` / `-DSTRATA_ENABLE_CUDA=ON` | GPU backend; exactly one |
| `-DSTRATA_MMQ=ON` | HIP only, default OFF: builds the restored dense MMQ path (llama.cpp kernels, MIT, vendored under `engine/third_party/strata-ggml`) so that `STRATA_DENSE_MMQ=1` works. Lossy, int8 activations, off at run time as well (T-2297). Only the Qwen3.6-family Max tier uses it |
| `-DSTRATA_KV_FP8_BUILD=AUTO\|ON\|OFF` | whether the compile-time `STRATA_KV_FP8` code is built. AUTO = OFF when every HIP arch is gfx1100 / 1101 / 1102 (no FP8 matrix cores; +18.8% short / +28.7% edit decode on Qwen4, T-2280); `ON` restores `--kv fp8` on RDNA 3 |

ROCm: tests and builds use ROCm 10.2 only (`/opt/rocm/core-10.2`). Windows recipes (CPU-only configure and the HIP gfx1100 configure with the ROCm 6.2 SDK) are in [AGENTS.md](AGENTS.md), rule 12 and the section "Build". The full historical build notes are in the appendix section "6. Build, run, test".

## Quality: what exact and lossy mean

Three classes, used for every switch in the registry (`terminal/data/settings-register.json`):

- **exact**: same math as upstream, by construction or parity test (bitwise ctests), or statistically indistinguishable from upstream at the run-to-run null: no measurable quality loss. It is NOT a guarantee of token-identical text: greedy decoding can diverge after one different token, and text identity alone cannot prove exactness on these models (two starts of one stock build differ in 13-16 of 29 replies, T-1750; in one Qwen4 check the exact recipe's replies differed from stock in 7 of 25 requests while a base repeat differed in 0 of 25).
- **near-equivalent**: the same math in another order; deterministic but not bit-identical.
- **lossy**: the output changes. A lossy switch is default off and needs gates before it can be proposed as a default (AGENTS.md rule 11).

How quality is measured:

1. **KL against the default** (mean KL divergence on a reference text; lower is closer). The KV-width option, already accepted as lossy, sits at 0.0009-0.0010. Balanced allows up to 0.0025.
2. **Text against the null:** how many prompts change text compared with a repeat of the default run itself (the null: 0 of 26 for Qwen3.6, 2-4 of 25 for Qwen4).
3. **Token-forcing gate** (`tools/pancake/quality_gate.py`): feeds the reference tokens and compares the probabilities; margin 0.5 pt, noise about 0.02 pt; class A = no measurable loss.
4. **Task gate** (`tools/pancake/task_gate.py`): task success on a fixed task set; 90-100 tasks, so its resolution is coarse (a 5-point margin): it shows "no measurable loss", not proof, and a reference that scores 90/90 sits at a ceiling that cannot show a small loss.

**What we cannot show yet.** No end-to-end task accuracy exists for the lossy Qwen3.6, Qwen4 and Inkling stacks: the task gate `tg31a` has run for Qwen3.6 FA + dense and PASSED (60.0% vs 59.3%, +0.7 pts [-1.7, +3.0], 100 tasks x 3 reps, code-edit tasks only; T-2321); `tg31b` (Qwen4) has run and PASSED (code-edit tasks, 100 tasks x 3 reps, margin 5 pts: Balanced stack 68.0% vs base 68.3%, -0.3 pts [-3.3, +2.5]; with `STRATA_GDN_CHUNKED=1` 67.3%, -1.0 [-3.5, +1.5]); `tg31c` (the Inkling task gate) PASSED for the fast-moe8 and gqa arms (older dev27 binary, not the all-in stack, code-edit tasks); no gate of the whole Qwen3.6 Max recipe exists (only its FA + dense part, tg31a). A token-forcing gate cannot be built for Qwen3.6 (no `STRATA_LOGPOS`), and Qwen4 has no KL tool. Until those land, the status word of the Qwen3.6 and Inkling Balanced and Max rows stays `provisional` (Qwen4: `measured`, gate PASS), and the quality column is the KL or text measure only.

## How we measure

All speed claims are paired A/B runs of one binary or two stock/dev builds on the same box, driven by `tools/pancake/abtest.py`: the reference arm and the candidate arm alternate (A-B-B-A), a late repeat of the reference measures drift, n = 3 engine starts per arm for a result (n = 1-2 is a SCREEN), 95% intervals, and only fast-regime starts count (a start is slow when the cold 32K prefill is below about 1780 tok/s or the model load rate is below 0.8 GiB/s; slow starts are redone). Reference arms are upstream Strata v0.2.27 with defaults, never an outside engine. The harness, the specs (`bench/specs/`), the gates and the box runbook are in the repository; the runbook is the section "HOW TO USE THE BOX" of [MOD_PLAN.md](MOD_PLAN.md). Rules: [AGENTS.md](AGENTS.md) (measurement rules, flag testing protocol, rule 15). To reproduce on your own machine, follow [Advanced: measure and tune by hand](#advanced-measure-and-tune-by-hand).

## Tested and not confirmed

Short list; the full table with numbers is Table 3 in [How fast is it compared to Strata](#how-fast-is-it-compared-to-strata), and every item has a ledger row.

- L11 raw buffer weights: microbenchmark +9.4%, end to end +1.6% +-5.6% (T-2253).
- Qwen3.6 re-tuned hipBLASLt table: +0.0% prefill, text identical (nbq36tab).
- Qwen3.6 hybrid rows and RDNA Q6K: +0.7% / +0.9% at n=3 (nbs1-q36res3).
- Qwen4 speculative K=2 / K=4, min-p, PLE placement: no gain.
- Dense MMQ on Flash-Next IQ2_XS: applied, no gain (-1.85% / -1.97% prefill, n=2; T-2322). Dense MMQ on Qwen4: measured negative, -4.55% (3K) / -9.27% (64K) prefill (stage nbmmq-q4b; T-2323).
- Inkling prefill chunk size and Q8 trunk: flat.
- GPU power profile COMPUTE: no lever (T-2186, T-2201); Flash-Next ECAP lookup windows: killed (T-2198, T-2199).

## Project documents

Only these documents are maintained (AGENTS.md rules 1-3):

| file | content |
|---|---|
| [MOD_PLAN.md](MOD_PLAN.md) | status, owner decisions, GPU queue, do-not-repeat list; section 0 STATE NOW is the current state, section 5 HOW TO USE THE BOX is the box runbook |
| [TEST_LEDGER.md](TEST_LEDGER.md) | every test ever run, one row per test, ids `T-nnn` |
| [LEADS.md](LEADS.md) | ideas not yet ported, with source and our status |
| [plan.html](plan.html) | generated board of plan items and tests (`tools/pancake/plan_page.py`) |
| [tier-chooser.html](tier-chooser.html) | generated interactive tier chooser (`tools/pancake/gen_tier_page.py`) |
| [AGENTS.md](AGENTS.md) | rules for agents and contributors: documentation, branches, testing |
| `docs/` | inherited upstream guides (install, models, AMD HIP, how it works) |

## Status and roadmap

- **Head of `main` read on 2026-12-13: `59ca97128` (fork PR #24; the promotion of DROP_TAIL, the probe fix and the gfx1100 launcher default is `fa54cdc87`, PR #23, 2026-12-11).** The line below is the state of 2026-12-09 and is kept as history.
- **Since 2026-12-09:** `main` (`b1027ef0a`) = `positives-v0229` (`d7fc6b6f5`), equal trees `5ec9aad5868596b4402acd8d66d4b4035ce98ec4`, published by a normal pull request (PR #10; `main` is protected by a ruleset that requires pull requests: T-2410); CI repairs and the known-red items of that PR are T-2407 and T-2408. Open: the card of the draft-policy fix (a default-off switch, branch `fix-draft-probe`, pushed to the fork 2026-12-11: T-2404 .. T-2406; the card ran: T-2442 .. T-2444), the proposal of the performance work to upstream Strata (gating of the default-path changes behind off-by-default switches is in progress; nothing opened upstream yet), and the dev line `dev-v0229`, which loses 17.8% edit decode against `main` with the new draft layer until the policy trap of T-2404 is fixed (T-2398 .. T-2403).
- **Done:** DELIVERED 2026-12-08 04:25 (box clock): `main` and `positives-v0227` carry the delivery (first head b2ddcfae4, built and tested on the box with ROCm 10.2, T-2354, T-2355); two normal follow-up pushes the same morning added the Qwen4 tier members (5a18259a6, T-2362) and the task-gate status words (360fc85a4, T-2364); every push was proven on the box first and `main` always has the same tree as `positives-v0227`. The work line `dev-v0227` carries everything coded (default off) on upstream v0.2.27; the release candidate `release/v0227-rc1` passed the box verification (host tests, no-regression receipt accepted by the owner, T-2262 .. T-2267). The install tiers, the wizard and the data file are on `dev-v0227`.
- **In flight:** the port to upstream v0.2.29 is DONE and pushed: `main` and `positives-v0229` are on the v0.2.29 base since 2026-12-08 (see the status line; T-2372 .. T-2388); the older v0.2.28 pilot (T-2363, T-2368) found the same: plain upstream is slower than our recipe on every measured Qwen4 case, equal with the same recipe, so ours stays. Box cards on v0.2.29 still PENDING in the ledger, not run (the box has been unreachable since 2026-12-11 evening): the upstream flag card and the Balanced-member bisect against the new Qwen4 draft layer (T-2386, T-2387); nothing of the new draft layer is in a tier yet. Also done since the delivery: the dev line was synced with the delivery and the merge compiled on the box (T-2369); KB round 1 found nothing worth shipping (T-2370). Task gates: `tg31a` PASSED for Qwen3.6 FA + dense, `tg31b` PASSED for Qwen4, `tg31c` PASSED for the Inkling arms. Next: the pilot port to upstream v0.2.28 and the KB branches `kbp-*` (default off, not measured).
- **Waiting for the owner:** the old `positives` branch (still the v0.2.24 line), the branch cleanup (scope chosen 2026-12-08: all branches except `main`, `positives-v0229` and `dev-v0229`, after `dev-v0227` is ported to v0.2.29 and a full backup exists; nothing deleted yet) and the Qwen4 Exact decision of 2026-12-08 (nbq4x: Exact keeps its members; coordinator's judgement, the owner may overrule). Decided 2026-12-08: L11 stays on in the three shipped presets; the Q2_0 profiles `pancake-q20` / `pancake-q20-max` are written and merged.
- **Not planned:** a comparison with llama.cpp or other engines, CUDA speed work, the expert MMQ path, a search for more exact speed-ups on Qwen3.6 and Inkling (owner decision 2026-12-07), and tests on Strata-rdna3 (paused).

## Licence, provenance and third-party notices

- **Licence:** MIT, as upstream. [LICENSE](LICENSE) reads "Copyright (c) 2026 Niko1221 and the Strata contributors". This fork's additions are distributed under the same licence. There is no warranty: the software is provided "as is", as the licence text says.
- **Vendored llama.cpp / ggml code:** `engine/third_party/strata-ggml/` holds ggml-base and ggml-cpu, and, restored for the optional dense MMQ path (`-DSTRATA_MMQ=ON`), the ggml-cuda MMQ kernels, byte for byte the files of the pinned llama.cpp commit. Licence: MIT, "Copyright (c) 2023-2026 The ggml authors" ([engine/third_party/strata-ggml/LICENSE](engine/third_party/strata-ggml/LICENSE), provenance in [UPSTREAM.md](engine/third_party/strata-ggml/UPSTREAM.md)). Other third-party notices are in `notices/` (drafter weights, model licences, Project Maya MIT).
- **What is upstream and what is ours:** the base is upstream Strata tag v0.2.29 (engine, terminal, app); the v0.2.27 release is kept as `positives-v0227`. Ours: the measured speed-ups, the install tiers and tune-ups, the measurement harness (`tools/pancake/`), the quality gates and the three-document system. Credits per idea or commit are in the appendix section "8. Credits" and in LEADS.md.
- **Branches:** `main` and `positives-v0229` (the release on the v0.2.29 base, equal trees), `dev-v0227` (work line until `dev-v0229` is pushed: everything coded, default off), `positives-v0227` (the v0.2.27 release), `release/v0227-rc1` (release candidate of that release), and the old `positives` (the v0.2.24 line).
- **Report an issue:** open a GitHub issue on this repository (title prefix `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]` or `[Other]`; rules in [.github/CONTRIBUTING.md](.github/CONTRIBUTING.md)). For a problem that also exists in plain upstream Strata, report it to Niko1221/Strata. Never submit measurements you did not produce.

---

## Development history and full measured tables

Everything below this line is the earlier README, kept verbatim and in its old order: the older long tables, the switch census, the research table, the validation status, and the upstream install text. Where it says v0.2.24, the measurement was made on that base. The sections above were written 2026-12-07 and take precedence where a number differs (the old "UPDATE 2026-12-07 evening" corrections stay intact in the text).

## pancake-strata: Strata tuned for one machine (RX 7900 XT + Ryzen 9 5950X)

## How fast is it compared to Strata (MEASURED on one box, 2026-12-07)

**"Strata" here is the reference arm, not an outside engine:** upstream Strata v0.2.27 with its defaults, run on the same box with the same harness. *Stock build* = a stock build of v0.2.27 (Qwen4: `build-q4l-102`, from the up27 tree). *Switch unset* = the same dev binary with the switch not set (the Qwen3.6 default arm, the Inkling stock arm, the Flash-Next default arm).
**Box:** Ryzen 9 5950X, RX 7900 XT (gfx1100, 20 GB), 64 GB RAM, PCIe 4.0 x16 (since 26 Nov 2026), ROCm 10.2, Linux.
**Method:** cold prefill = tok/s over a fresh prompt (no prefix reuse); decode = tok/s after the read; n = 3 engine starts per arm unless labelled; 95% intervals; A-B-B-A order; fast-regime starts only. SCREEN = n=1-2 starts, not a result by itself. Per-stage raw files are box only (ledger index row T-2301; the older rows T-2207, T-2268, T-2278, T-2288, T-2298 and T-2166 are cited where they exist).

**Table 1. Default-safe wins** (exact, or text within the run-to-run null; on by default or one documented setting)

| model / pack | how | reference arm | result (MEASURED n=3) | text vs reference | source |
|---|---|---|---|---|---|
| Qwen4-35B-A3B UD-IQ4_XS (q4_lite) | `--kv fp8` code compiled out: dev default on gfx1100 | stock build | short decode 101.6 -> 124.3 tok/s (+22.4%); edit 135.6 -> 172.6 (+27.3%); 3K prefill flat (-0.4%) | within the null (4 vs 5 of 25 requests differ); bit-identity expected, not proven | q4dfp8c; T-2280, T-2298 |
| same | tuned hipBLASLt table (101 rows) | same binary, table not applied | prefill 1359.1 -> 1787.9 (+31.5%, 3K), 1551.6 -> 2025.9 (+30.6%, 10K); decode flat | within the null (5 vs 5 of 25) | q4dhlt, q4dhltq; T-2288 |
| same | `--prefill 8192` | stock build, default chunk | 64K prefill 1673.4 -> 2326.9 (+39.0% +-1.0%); short and 3K flat | identical on the compared cases | nbq4c1 |
| Flash-Next IQ2_XS | `STRATA_GDN_CHUNKED=1` | switch unset | 64K prefill 2296.8 -> 2411.8 (+5.0%) | token-forcing gate class A: diff -0.027 pt, 90% [-0.220, +0.184] | T-2207; nbgdnqg-iq2 |
| Qwen3.6 UD-Q4_K_XL, on top of the FA stack | `STRATA_Q36_FA_FAST=1` | FA stack without it (rc build) | prefill +1.8% (32K, 1302.2 -> 1325.3), +3.0% (64K, 1033.4 -> 1064.7) | identical to the plain flash kernel; **the FA stack itself is lossy** (Table 2) | nbfafast4 |

**Table 2. Lossy opt-ins** (default off; the measured quality cost is stated; KV-width opt-in reference KL 0.0009-0.0010)

| model / pack | how | reference arm | result | measured quality cost | source |
|---|---|---|---|---|---|
| Qwen4 full stack (nofp8 + table + pf8192 + `STRATA_PF_HCDOWN=1`) | all four | stock build | short decode +22.4%; prefill +32.2% (3K), +83.6% (64K); with `STRATA_GDN_CHUNKED=1`: +37.1% / +92.7% | text differs more than the null (7 vs 4 of 25 requests); no KL tool for Qwen4. The exact stack without hcdown is NOT measured (card nbq4x1 proposed, not queued) | nbq4s1, nbq4t1 |
| Qwen3.6 dense MMQ (`-DSTRATA_MMQ=ON` build, `STRATA_DENSE_MMQ=1`) | build option + switch | switch unset | prefill +31.6% (32K), +17.7% (64K) | KL 0.0029, top-1 96.9% (n=1 run); 32K text diverges at token 0; decode after the 32K read x0.951 on one start (unconfirmed) | nbmq-dense-confirm, pf27cmpd3 |
| Qwen3.6 FA stack (`ATT_GROUPED` + `FA` + `FA_HEAVY_FIRST`) | three switches | switch unset | prefill +25.3% (32K), +60.8% (64K) | KL 0.0022 (n=1 run); text diverges at token 68 (16K) / 0 (32K) | nbmq-dense-confirm; T-2268 |
| Qwen3.6 FA + dense | both | switch unset | prefill +78.1% (32K), +111.0% (64K) | KL 0.0034 (about 3.4x the KV-width opt-in); the KLs do not compound (0.0034 vs 0.0051 sum) | nbmq-dense-confirm, nbfdkl |
| Qwen3.6 W11 fused experts (`STRATA_Q36_FUSED_W11=1`) | switch | switch unset | prefill +7.3% (32K), +4.4% (64K); decode flat | **NOT exact:** KL 0.0018, top-1 95.4% (n=1 run); 5 of 24 prompts diverge | mqs1952w11, pf27cmpw3 |
| Inkling-2-Mini FAST bundle (`STRATA_INK_GFX11_FAST=1`) | switch | stock arm | **SCREEN (n=2):** prefill 1524 -> 2572 (+69%, 4K), 1219 -> 2217 (+82%, 32K); decode -1.1% (the n=3 confirm nbinkfast-conf2 and the KL run nbinkfast-kl2 had not landed when this was written) | **NOT bit-exact:** KL ~0.0024 (T-2166, earlier ink-all build) | nbinkfast-screen2 |
| Inkling `STRATA_HIP_MOE_I8=1` | switch | stock arm | prefill +7.0% (4K), +6.1% (32K) | smoke differs (3K text diverges at the first token) | nbinkm8c2 |
| Inkling `STRATA_INK_GQA_SHARED` | switch | stock arm | SCREEN (n=1): decode +20.2% at 32K (+2.2% at 4K) | text differs (near class) | T-2278 |
| Qwen3.6 `--max-context 81920` (ctx82k) | flag | 131K context | 32K decode 46.4 -> 51.1 (+10.2% +-4.8%); prefill flat | text differs; the cost is an 82K context instead of 131K | nbs1-q36res3 |

**Table 3. Tested and NOT confirmed** (so nobody repeats them)

| item | result | source |
|---|---|---|
| L11 raw buffer weights (`STRATA_HIP_RAW_BUFFER_WEIGHTS=2`), IQ2_XS stack | microbenchmark +9.4%; end to end +1.6% +-5.6% (32K decode), short +6.4% +-7.4%, edit -1.7% +-3.0% (n=3). It is on in three shipped presets by owner order | T-2253; nbkn-rb2c |
| Qwen3.6 `--hybrid-rows 256`, `STRATA_RDNA_Q6K=1` (rq) | +0.7% +-9.7% / +0.9% +-6.5% at 32K decode (n=3); the earlier +7-8% / +6.2% were n=1 | nbs1-q36res3 |
| Qwen4 speculative draft K, min-p, PLE placement | K=3 is best (K=2 -3.9% short, -9.9% edit; K=4 +0.6% / -2.6%); min-p no signal (one start per arm); PLE mmap -1.8% / ram flat | q4dspec, q4dminp, q4dple |
| Inkling prefill chunk size; Q8 trunk | chunk 8192 / 4096 / 1024 flat to 0.3%; Q8 trunk +7.3% inside a wide spread (q8qkv +5.9% at 32K only) | T-2277; nbinkq8-screen2 |
| Qwen3.6 expert-MMQ part | never measured (the arm was inert; the expert MMQ code is dead in dev) | T-2291, T-2297 |

**What this does not show.** *Default-safe* means exact or text within the measured run-to-run null, with no case worse than -3%; it does not mean proven bit-identical. Every comparison above is against Strata v0.2.27 on this box: nothing here is compared with llama.cpp or any other engine (third-party comparison: not measured). The lossy rows have a KL or text measure only; the end-to-end task gate is still missing for the Qwen3.6 and Inkling stacks (a token-forcing gate cannot be built for Qwen3.6, which has no `STRATA_LOGPOS`), and Qwen4 has no KL tool. Text checks are one start per arm. Written 2026-12-07 from the box verdicts of T-2276 .. T-2301; other boxes, quants and PCIe generations are not covered.

> **Branch `positives-v0227` (2026-12-05): upstream Strata v0.2.27 merged into the positives line (merge commit, ours default-off). Most numbers below were measured on the v0.2.24 base, and some on older development binaries. They are NOT yet re-measured on v0.2.27 (box re-measurement is queued). Every row names its base build.**

<p align="center"><img src="docs/media/pancake-banner.svg" alt="pancake-strata: a stack of pancakes with butter and syrup" width="900"></p>

Fork of Niko1221/Strata (upstream front page: https://github.com/Niko1221/Strata#readme).
The upstream README text is in git history before this commit. Install and usage text of upstream is kept in section 7 below.

## Tuned for ONE machine: read this first

pancake-strata is a fork of Strata **tuned for one machine**:

| part | the tuning machine ("the box") |
|---|---|
| GPU | AMD Radeon RX 7900 XT, 20 GB, gfx1100 (RDNA3) |
| CPU | AMD Ryzen 9 5950X, 16 cores, AVX2, no AVX-512 |
| RAM | 64 GB DDR4 (63.6 GB usable) |
| link | PCIe 4.0 x16 (Gen4 since 26 Nov 2026; every number below was measured at Gen4) |
| software | Linux, ROCm. Two releases are installed on the box: 10.0 (the default) and 10.2. Each row below says which one it used; "10.0 (box default)" means the ledger row does not repeat the version and the box default was used |

**Every number in this file comes from this one machine.** A different GPU, CPU, RAM size or PCIe generation changes the answer. What depends on what:

- **VRAM size** decides how many experts stay resident on the card (Flash-Next IQ2_XS: about 44% of the experts on 20 GB, IQ3_S: 28%). A smaller card keeps fewer; a larger card keeps more and needs less of everything else.
- **RAM size and bandwidth, and CPU cores** decide the CPU expert pool (the experts the GPU lacks are computed on the CPU) and whether the RAM arena fits at all. The box measures 48.0 GB/s DRAM read (T-1986) and the arena profile needs >= 62 GB RAM.
- **PCIe generation** decides the cost of an expert swap (28.4 GB/s H2D measured at Gen4). At Gen3 the adaptive tier and the arena trade off differently.
- **The card's hipBLASLt tuning table** decides prefill GEMM speed (table: section "What this fork does better", row 7).
- **The model and the quant** decide everything above: the numbers for one pack do not transfer to another (IQ3_S behaved differently from IQ2_XS, Q2_0 differed again).

**Defaults.** Nothing is switched on unless you pick it. With no `STRATA_*` switch set, the engine takes upstream's code path, except the small unconditional fixes listed in section 1 below. One thing is automatic: this fork's `./setup.sh` writes the **exact** `pancake-exact` profile by default, but only on one gfx1100 card, HIP, Flash-Next IQ2_XS; every other setup gets the config it always got. `--profile stock` opts out. **Lossy members are opt-in only** (ECAP: `--profile pancake`, `pancake-iq3-ecap`, or the env switch); the Inkling profile is near-equivalent, not bit-exact. The register (`terminal/data/settings-register.json`) lists every name as `opt-in`.

**Labels used for numbers.** MEASURED = a box run with a row in [TEST_LEDGER.md](TEST_LEDGER.md) (id given). THIRD-PARTY = someone else's number, never ours. ESTIMATE = our model, not a run. The opening section and some rows below also carry SCREEN (n=1-2, not a result by itself) and UNVERIFIED labels; where a row does not exist yet it says "pending". "n" = engine starts per arm (a single run is one start). Stock = upstream Strata of the stated tag on the same box.

To tune for your own hardware, read the section [Tune your system](#tune-your-system): the quick path, the tune-ups, the method by hand, the tools of this repo and the AI-assisted skill `pancake-program`.

## What this fork does better than upstream Strata

Only members that are in this branch (`positives-v0227`). "On" says how to switch it on. Exactness: **exact** = same tokens by construction or parity test; **near-equivalent** = same math in another order, deterministic but not bit-identical; **lossy** = changes the output and needs gates.

| # | member | what it does (one line) | class | evidence (MEASURED) | on |
|---|---|---|---|---|---|
| 1 | resident RAM arena + overlap (IQ3_S) | pins all 46.9 GiB of experts in page-locked RAM and overlaps the swap copies with the next window | exact placement (gates PASS) | edit decode 177.7 / 182.1 vs 83.5 / 83.1 tok/s of our resident stack, n=2 pairs (T-2035, T-2036); exact arena alone: edit 100-110, 32K 71, 64K 74-76 (T-2047, T-2054); gates: token forcing class A (T-2070), history task gate 204/300 vs 207/300, PASS (T-2072) | `--profile pancake-iq3` (58G memory scope, >= 62 GB RAM) |
| 2 | ECAP lowered gate | caps the CPU experts a speculative draft row may add; rest skipped | **lossy** | IQ2_XS vs stock v0.2.24: edit +92% cold / +40% warm, long3k +28%, 32K +12% (T-2007); gates PASS on an earlier build (T-1889, T-1896), NOT rerun on v0.2.24; IQ3_S: token forcing class A (T-2070), history task gate -2.7 pts, 95% [-6.3, +1.0], inconclusive (T-2072). On the v0.2.27 positives build (ROCm 10.2) the history task gate gave IQ2_XS -3.0 pts [-7.0, +0.7], inconclusive (T-2157) and IQ3_S -4.7 pts [-8.7, -0.7], inconclusive with an all-negative interval: treat as a RISK (T-2158) | `--profile pancake` (IQ2_XS), `--profile pancake-iq3-ecap` (IQ3_S), or `STRATA_VERIFY_ECAP=0 STRATA_VERIFY_ECAP_MIN_ROWS=5` |
| 3 | `STRATA_PROMPT_TAIL=1` (+`_W=64`) | the last prompt chunk's routing counts as usage for the expert tier | exact placement | edit +4.2 +-3.6% (T-1746); gate PASS (T-1748) | in `pancake-exact` and every pancake profile |
| 4 | `STRATA_ADAPT_KMISS=2,4` | tier admits an expert after k misses in the last W rounds | exact placement | edit +4.1%, long decode 32K +2.3% (T-1951); first screen T-1950 | same profiles |
| 5 | `STRATA_ADAPT_SWAPS_AUTO=1` | swaps per round chosen online by a hill climb | exact placement | screens +4..+7% (T-1666, T-1669); no difference above noise in the final comparison (T-1746) | same profiles |
| 6 | adaptive cost guard `STRATA_ADAPT_COST_GUARD=1` | holds the tier's cost to its measured worth (IQ3_S resident RAM mode) | exact placement | short +19..35%, edit +50..72%, 32K +25..34% over six pairs, with the ECAP gate (T-2044, T-2045, T-2050, T-2054, T-2058); inert inside the arena (T-2121) | env only, no profile sets it |
| 7 | 73-row hipBLASLt table for gfx1100 (`terminal/tools/hip/gfx1100-hipblaslt-100500.txt`) | prefill GEMM solutions tuned on this card for ROCm 10.2 (stock ships a 32-row table for 10.2; the 10.0 table `-100401` is unchanged) | near-equivalent (other GEMM solutions; no on/off quality row cited here) | ROCm 10.2, 64K prefill 2573 tok/s with our table vs 1950 with no table and 1968 with stock's 32-row table (T-2033); vs the library's own heuristic +17% at 64K, +21% at 100K, vs the `hipblasGemmEx` fallback +31% / +36% (T-2091, n=1 + late repeat); on Q2_0 +14% over the heuristic at 64K (T-2127, n=1); 10.2 with the table equals 10.0 within about 1% (T-2033, T-2091). On the v0.2.27 positives build (ROCm 10.2): 64K prefill 1897.5 tok/s with the table vs 1562.1 with the fallback, about +21% (computed +21.5%; n=1 plus a late repeat 1891.2; the stage's own verdict parser was empty, numbers are from the harness summary), T-2154 | automatic by file name when hipBLASLt reports version 100500 (ROCm 10.2) |
| 8 | profiles | see the table below | per row | per row | `./setup.sh --profile NAME` |
| 9 | Inkling 2 Mini decode members (`STRATA_INK_GQA_SHARED`, `STRATA_INK_DEC_SPLITS=16`, `STRATA_INK_DEC_FUSE=31`) | shared K/V attention, 16-split decode attention, fused launches | FUSE=31 exact (ctx-hash parity, T-2116); GQA text identical on 357 of 357 chars (T-2116), SPLITS exactness not tested (T-2118): profile class near-equivalent | section "Numbers per model", Inkling table. Measured on an older binary; 0.2.27 re-verification queued (T-2140) | `--profile pancake-inkling-longctx` |

**Profiles** (`terminal/strata_control/pancake_profile.py`; the presets are `configs/pancake/*.json`; `./setup.sh --profile stock` undoes any of them):

| profile | where it applies | class | what it sets |
|---|---|---|---|
| `pancake-exact` (setup default there) | one gfx1100 card, HIP, Flash-Next IQ2_XS | exact | members 3, 4, 5 + `--adapt-every 1 --adapt-swaps 32` |
| `pancake` | same | **lossy** | `pancake-exact` + ECAP (member 2) |
| `pancake-iq3` (experimental) | gfx1100, HIP, Linux, Flash-Next IQ3_S, >= 62 GB RAM | exact placement | `pancake-exact` + arena (member 1); never the default |
| `pancake-iq3-ecap` (experimental) | same | **lossy-small**: about -3 pts on the history task gate, inconclusive (T-2072); on the v0.2.27 rebuild the history gate gave ecap 195/300 vs ref 209/300, -4.7 pts, interval [-8.7, -0.7], entirely negative (T-2158). The release-candidate branch `release/v0227-rc1` removes this profile (owner order, T-2242); it stays on `dev-v0227` | `pancake-iq3` + ECAP |
| `pancake-inkling-longctx` (explicit opt-in) | HIP, one card, gfx1100..gfx1103, Inkling 2 Mini | near-equivalent, not bit-exact | member 9 |

Everything else of ours is on the development line only (see the second table in the next section). A switch moves into this branch after a positive box verdict and, when lossy, both quality gates (AGENTS.md rules 10, 11, 14).

## Numbers per model

Harness for all rows: `tools/pancake/abtest.py` paired arms, fast-regime rows only (cold 32K prefill >= 1780 tok/s), decode tok/s unless a column says prefill; "ours" opt-ins are default off. Gain % is copied from the ledger row where it states one; "computed" is our division of two ledger cells.

### Main line (what `positives-v0227` contains)

Base build of every row below: **positives line on Strata v0.2.24 base** (not yet re-measured on v0.2.27). ROCm 10.0 (box default; the ledger rows say "box" and do not repeat the version) unless the row says 10.2. All MEASURED.

| model / pack | case | stock tok/s | ours tok/s | gain | ours = | ledger | notes |
|---|---|---|---|---|---|---|---|
| Flash-Next IQ2_XS | short, cold / warm | 114.7 / 116.8 (mean of 2 stock starts) | 125.5 / 124.1 (mean of 2 ECAP starts) | +9.4% / +6.2% | tuned stack + lossy ECAP | T-2007 | stock = upstream tag v0.2.24 (8 starts); harness verdict MUDDY (drift above 5% on small TTFT/prefill items); T-2007 says its raw stdout is not archived here and numbers were copied from box notes |
| Flash-Next IQ2_XS | edit, cold / warm | 87.95 / 141.4 | 168.95 / 197.45 | +92.1% / +39.6% | same | T-2007 | same; stack run T-2006: edit +124% / +41% against the port base mean (not the stock tree) |
| Flash-Next IQ2_XS | long3k decode | 51.25 | 65.6 | +28.0% | same | T-2007 | same |
| Flash-Next IQ2_XS | 32K decode | 70.5 | 79.0 (ECAP) / 89.4 (full stack, one start) | +12.1% / +27% | same | T-2007 | single starts |
| Flash-Next IQ2_XS | prefill (edit cold, long3k, 32K) | 939, 1048, 2448 | 955, 1060, 2443 | flat (+1.7%, +1.1%, -0.2%, computed) | same | T-2007 | prefill is not changed by the stack |
| Flash-Next IQ2_XS | nothing set | see T-2007 | within noise of stock | none | defaults | T-2007 | the default path is stock speed |
| Flash-Next IQ2_XS, build v0.2.27 trio of 2026-12-05 (stock v0.2.27 / positives-v0227 / dev-v0227, ROCm 10.2, tables 32 / 73 / 73 rows, nothing switched on) | short, edit, 32K decode (n=2, 32K n=1) | short 125.7, edit 111.1, 32K 69.6 | positives short 116.2 (-7.6% +-27.3%), edit +1.4%, 32K 66.4 (-4.6%); dev short 113.5, edit +1.5%, 32K 69.1 (-0.7%) | **no claim** | - | T-2172 | MUDDY / ORDER EFFECT (the same stock binary was 16.5% slower late in the run, base drift -12.8% / -21.0% / -30.3%): no regression found, no gain proven; the members are default off, so equal-to-stock is the expected result; the earlier void attempts are T-2151 |
| Flash-Next IQ3_S (arena) | short, cold / warm | 78.3 / 78.6 | 92.3 / 118.0 | +18% / +50% (computed) | arena + overlap, 58G cap | T-2036 (pair 1: T-2035) | **comparator = our resident stack, not the stock tree** (stock tree never run on IQ3_S; the stack is within +3..6% of the nothing-set base, T-2028); n=2 independent pairs |
| Flash-Next IQ3_S (arena) | edit, cold / warm | 83.5 / 83.1 | 177.7 / 182.1 | +113% / +119% | same | T-2036 | same |
| Flash-Next IQ3_S (arena) | 32K / 64K decode | 52.7 / 67.3 | 74.2 / 73.1 | +41% / +9% | same | T-2036 | same |
| Flash-Next IQ3_S (arena) | 64K / 32K prefill | 2380 / 2132 | 3128 / 1944 | +31% / -9% | same | T-2036 | 32K prefill is lower with the arena |
| Flash-Next IQ3_S, build v0.2.27 trio of 2026-12-05 (stock v0.2.27 / positives-v0227 / dev-v0227, ROCm 10.2, stock table 32 rows vs ours 73) | short, edit, 32K decode | short 83.2, edit 78.5, 32K 39.9 (n=1, slow first arm) | positives short -6.2% (+-72 tok/s), edit +0.1%, 32K 45.9; dev short +3.8%, edit +1.3% | **no claim** | - | T-2150 | MUDDY (n=2, order effect: the stock arm at 32K was slow, base drift +23.3%; intervals wider than the differences): no regression found, no gain proven |
| Flash-Next Q2_0 | edit, cold | 136.9 | 174.7 and 184.9 (two ECAP-stack starts) | +27.6% / +35.1% (computed) | tuned stack + ECAP | T-2121 | OPEN-NO-DECISION; stock = harness base on the positives build; edit warm was -5.5% / +24.7% (computed), 64K decode -13.5% / -17.2% (computed): no net claim |
| Flash-Next Q2_0 | exact stack | edit 156.7 +-260.6 | n/a | edit +4.8..+11.5%, short -2.5..-5.3% | exact stack + arena | T-2125 | INCONCLUSIVE-NEUTRAL (n=2, intervals huge): no proven effect |
| Flash-Next Q2_0, build v0.2.27 positives, ROCm 10.2, 73-row table (confirm tier, n=4 starts per arm, A B B A) | edit decode | ref 150.6 +-7.6 (ref-late 153.3) | ECAP lowered gate 192.8 +-9.3 (ecap-late 195.4); ECAP cap 1: 173.8 | **+27.6%** (ECAP) / +13.7% (cap 1) | lossy opt-in, default off (owner decision 2026-12-05: a documented opt-in on IQ2_XS, kept out of the IQ3_S profile) | T-2171 | short decode (127.2 vs 125.3) and 64K decode (90.5 vs 90.8) show NO difference; a second run (T-2197, n=3) gave edit +19.0% and short +7.9%; quality: ALL THREE gates pass on this build (task gate 90 runs +1.1 pts [-2.2, +6.7], history gate 300 runs -0.3 pts [-3.7, +3.0], token forcing diff -0.032 pt, class A; ECAP cap 1: +0.0 / -1.0 pts / +0.182 pt class B small): T-2189, T-2190, T-2196 |

**Inkling 2 Mini (opt-in profile `pancake-inkling-longctx`).** Numbers are from the older `ink-all` development binary (branch head a28e4c0e5), ROCm 10.0, 3 reps per cell (T-2117) or 2 (T-2118, T-2119). They are NOT yet re-measured on the 0.2.27 build (queued; T-2140 is the port, nothing measured). Stock = the same binary with the switch off. Decode tok/s at context 4K / 32K / 64K / 118K.

| mode | member | stock | ours | gain | ledger |
|---|---|---|---|---|---|
| plain decode, no drafter | `STRATA_INK_GQA_SHARED` | 71.0 / 54.2 / 42.9 / 32.1 | 72.6 / 65.1 / 57.8 / 48.6 | +2.3% / +20.1% / +34.7% / +51.4% | T-2117 |
| plain decode, no drafter | `STRATA_INK_DEC_SPLITS=16` | 70.9 / about 53 / 42.8 / 32.0 | 70.9 / 61.5 / 52.45 / 42.6 | 0% / +16% / +22.5% / +33% | T-2118 (n=2; overlaps GQA, GQA is better) |
| with the daily DFlash 2 drafter (HTTP) | `STRATA_INK_GQA_SHARED` | 86.4 / 60.6 / 53.5 / 43.8 | 86.5 / 62.9 / 57.4 / 46.4 | +0.1% / +3.8% / +7.3% / +5.9% (edit +5.8%: 82.4 -> 87.2) | T-2119 (n=2) |
| `STRATA_INK_DEC_FUSE` | 31 (bits 1-16) | - | - | exact; about +2..+4% at short context, about 0 at long (value 63 measured: +3.8 / -1.3 / +2.1 / +1.6%) | T-2116, T-2117 |
| the profile as a whole (GQA + SPLITS 16 + FUSE 31), with the drafter | - | pending | pending | pending (no ledger row for the combined arm in the tree; re-verification on the 0.2.27 build is queued) | pending |

Read it as: plain decode +20..+51% at 32K..118K, with the drafter only +4..+7% (the verify windows hide most of the attention cost, T-2119). Prefill is unchanged by these members. Not in the profile (default-off opt-ins in this tree, see the MAIN DELIVERY MANIFEST in MOD_PLAN.md): `STRATA_INK_GFX11_FAST` and its five `STRATA_INK_FAST_*` sub-switches (lossy, prefill +68.7 / +81.9 / +87.4% at 4K / 32K / 118K, n=3, KL 0.00235, T-2318). Carried default off with the box screen still pending (an earlier run measured no gain or a loss: T-2117, T-2119): none (the box screen is decided); the Q8 trunk (`STRATA_INK_Q8_TRUNK`) is screened borderline (T-2304).

### Development line (NOT in the main line; measured on dev builds; opt-in or lossy where stated)

These items are on `dev` / `dev-v0227` or on a branch only. Nothing here ships in `positives-v0227`, and nothing here is verified for promotion. Build and ROCm per row.

| model / pack | case | stock | ours | gain | status | ledger | build, ROCm |
|---|---|---|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-Q4_K_XL (q36 engine), KV width `--kv fp16` / `--kv fp8` | 32K decode (n=1), edit (n=2) | 47.7 (fp32 K/V default); edit 95.1 | fp16 65.1, fp8 84.1; edit 123.5 / 144.1 | +36.5% / +76.3% at 32K; edit +30% / +52% | CANDIDATE, lossy for fp8 (a real quantisation); text identical on short / edit cases only | T-2132 | build-p24, ROCm not stated in the row |
| Qwen3.6-35B-A3B UD-Q4_K_XL (q36 engine), KV width fp16 / int8 (`--kv fp16` / `--kv fp8`), n=3 starts per arm | 32K / 64K decode | 32K 46.0 +-3.0; 64K 18.7 +-0.1 (fp32 K/V) | fp16 65.2 / 47.7; int8 85.0 / 62.8 | fp16 +41.6% / +155.5%; int8 +84.6% / +236.6% at 32K / 64K | LOSSY opt-in (see gate row); 64K prefill unchanged (about 758) | T-2143 | OLD p24 build (v0.2.24 line), ROCm not stated in the row |
| Qwen3.6 UD-Q4_K_XL KV width quality gate (9 needle probes per arm; greedy 128 tokens against fp32) | needle at 10K / 32K / 64K; greedy equal prefix | fp32: needle 9/9 | fp16 needle 9/9, equal prefix 128 / 53 / 80 of 128 at 10K / 32K / 64K; int8 needle 9/9, 54 / 53 / 26 of 128 | text diverges from fp32 after 26-80 tokens at 32K / 64K; fp16 closer than int8 | no fail on retrieval, NOT bit-identical: lossy opt-in; the one allowed follow-up for this feature is used. The Q6 and Ornith confirms and gates ran later: see the next rows (T-2173, T-2193, T-2213) | T-2155 | positives-v0227, ROCm 10.2 |
| Qwen3.6 Q4_K_XL first run | short / edit / 32K decode, 64K prefill | MTP off: 93.7 / 68.4 / 44.6, prefill 815 | MTP on: 129.6 / 92.0 / 46.3, prefill 761 | MTP +38% short, +34.5% edit (computed); prefill is the weak point | INFO (baseline); n=2 short / edit, n=1 long | T-2131 | build-p24, ROCm not stated in the row |
| Ornith-1.5-35B Q4_K_M (q36 engine), 64K cold prefill | prefill | Qwen3.6 Q4: 761 tok/s (T-2131) | 72-74 tok/s on every start of an aborted screen (no arm finished; an earlier measurement gave 170 tok/s, row not in the tree) | Qwen3.6 Q4 about 10x faster at 64K | cause under analysis: the Q4_K down layers have no int8 prompt route on the q36 engine (source analysis and host tests, T-2141); `STRATA_Q36_PF_GROUPED` gives nothing on Qwen3.6 Q4 (T-2144); the default is CPU-pool bound (T-2200 prefill timing: about 94% CPU pool) and the route switches fix it in a screen: see the next rows | T-2145 (speed, stopped by the coordinator); T-2141 (cause); T-2200 | q36 engine, build-p24, ROCm not stated |
| Ornith-1.5-35B Q4_K_M (q36 engine) cold 32K / 64K prefill with the route switches `STRATA_Q36_REQUANT_DOWN=1` / `STRATA_Q36_PF_GROUPED=1` / both with the FA stack | 32K prefill (n=1 per arm); 64K (n=1, dev binary) | 32K 81.7 tok/s; 64K 76 | 32K: rq 704.6, pfg 901.0, rq + FA 1295.4; 64K: pfg 585.6, rq 571 | 32K 8.6x / 11.0x / 15.9x; 64K 7.7x / 7.5x; decode unchanged within noise | **SCREEN RESULT (n=1), superseded by the one-run comparison in the next row (T-2269): lossy-small opt-ins, default off** | T-2200 (pf27 branch binary, 32K), T-2214 (dev binary, 64K) | ROCm 10.2, build-pf27-102 / build-dev27-102, n=1 start per arm |
| Ornith-1.5-35B Q4_K_M (q36 engine), one-run comparison pf27cmpo3: `STRATA_Q36_PF_GROUPED=1` (orn-pfg) and `STRATA_Q36_REQUANT_DOWN=1` + the FA stack (orn-rq-fa) against the default | 16K / 32K cold prefill, median decode ratio over 24 prompts, KL | 16K 77.6 tok/s (same run); 32K 82.1 (the historic default) | orn-pfg: 16K 1084.9, 32K 903.9, decode ratio 0.919 [0.903, 0.926], KL mean 0.008232, top-1 0.9692, 16K text diverges at token 50; orn-rq-fa: 16K 1461.7, 32K 1285.8, decode ratio 0.881 [0.867, 0.893], KL mean 0.005778, top-1 0.9846, 16K text diverges at token 0 | prefill x13.98 / x18.84 at 16K, x11.0 / x15.66 at 32K; decode after the read -8% / -12% | **LOSSY-SMALL OPT-INS, default off** (owner decision 2026-12-07; the strict rule said DROP: decode slower and the KL not closer than the lossy KV references 0.0023-0.0027). `PF_GROUPED` is NOT bit-identical to the default path (reclassified from E0 exact); short prompts are slower with it (24-prompt prefill median ratio 0.695). The 100-task gate is needed before any default-on | T-2269, T-2273 | ROCm 10.2, build-pf27-102, one run per arm |
| Qwen3.6 UD-Q4_K_XL (q36 engine), one-run comparison pf27cmpq2: the FA stack (`STRATA_Q36_ATT_GROUPED=1` + `STRATA_Q36_FA=1` + `STRATA_Q36_FA_HEAVY_FIRST=1`) against the default | 16K / 32K cold prefill, median decode ratio, KL | 16K 1287.0 tok/s, 32K 1039.4 (same run) | 16K 1482.3, 32K 1305.0, decode ratio 0.997 [0.990, 1.004], KL mean 0.002196, top-1 0.9846, text diverges at token 68 (16K) / 0 (32K) | prefill x1.15 at 16K, x1.26 at 32K; decode flat | **LOSSY OPT-IN, default off** (owner decision 2026-12-07; the rule said NEEDS-MORE: KL not closer than the lossy KV references 0.0009-0.0010); 64K not read in this run; `FA_FAST` (exact) not isolated on the release candidate | T-2268 | ROCm 10.2, build-pf27-102, one run per arm |
| Release candidate 4cf97b940 against positives, DEFAULT paths (no-regression tests) | decode and prompt tok/s per case | build-pos27-102 | rcnr-q36 within -1.8% .. +2.6% (the six cases); rcnr-orn2 within -0.2% .. +0.4%; rcsm-iq2xs (L11 on) short +1.9% / edit +9.2% (n=2 per side); rcsm-iq3s short -1.6% / edit -2.4% (MUDDY, spreads 6-9%); host tests 433, 3 failed, all also failing on stock | | **No regression found**; the receipt (NOT-OK only for IQ3_S MUDDY and Q2_0 not run) was ACCEPTED by the owner 2026-12-07; the L11 gain on IQ2_XS is not attributed (n=2, UNVERIFIED) | T-2262 .. T-2267 | ROCm 10.2, build-rc27-102 vs build-pos27-102 |
| Qwen3.6-35B-A3B UD-Q4_K_XL (q36 engine) FA stack (`STRATA_Q36_ATT_GROUPED` + `STRATA_Q36_FA` + `STRATA_Q36_FA_HEAVY_FIRST`), cold prefill | 64K / 32K (n=1 per run) | 64K 641.3 / 641.0 (clean default; the 588.1 first read in T-2215 was a dirty start, T-2236); 32K 1035.9 | 64K 1049.7 / 1028.1; 32K 1312.1 | 64K +63.7% / +60.4% (computed against the clean 641.0; T-2215 first printed +74.8% against the dirty 588.1), 32K +26.7%; decode unchanged | **SCREEN RESULT; UPDATE 2026-12-07: the one-run comparison ran (T-2268, KL 0.0022) and the n=3 confirm nbmq-dense-confirm gives +25.3% / +60.8% (32K / 64K); FA_FAST is confirmed at +1.8% / +3.0% (nbfafast4); opening table 1 and 2** (the old text follows): FP16 attention, long-context text never compared; FA_FAST (+1.0% / +1.9%, exact) and FA_LAZY (+0.5% / +0.9%, lossy) on top of it give less than 3%: FA_FAST ships inside the FA stack as a default-off switch by owner order (enabled only if pf27cmpq shows it positive with an interval above zero), FA_LAZY stays out (T-2244) | T-2203, T-2215, T-2236, T-2202; earlier T-2146 (+56% at 64K, arm unproven) | ROCm 10.2, build-pf27-102 and build-dev27-102 |
| Qwen3.6 UD-Q6_K_XL KV width fp16 / int8 (`--kv fp16` / `--kv fp8`), confirm n=3 per arm | short / 32K / 100K decode | 77.4 / 32.0 / 11.7 | fp16 104.2 / 41.3 / 20.2; int8 104.8 / 47.2 / 36.9 | fp16 +34.6% / +29.2% / +72.9%; int8 +35.4% / +47.5% / +216.0% | LOSSY opt-in; KL vs fp32 K/V about 1e-3 (T-2192); needle 9/9, text diverges at 32K / 64K (T-2193); default unchanged | T-2173 | positives-v0227, ROCm 10.2 |
| Ornith-1.5-35B Q4_K_M KV width fp16 / int8, confirm n=3 per arm (lean, 100K case dropped) | short / 32K decode | 142.1 / 49.8 | fp16 166.3 / 65.1; int8 165.8 / 79.6 | fp16 +17.0% / +30.7%; int8 +16.7% / +59.8% | clearly LOSSY opt-in: KL fp16 2.3-2.7e-3, int8 7.8-9.6e-3 (T-2194); text diverges at token 1-47 even at 10K (T-2195); default unchanged | T-2213 | positives-v0227, ROCm 10.2 |
| Flash-Next IQ2_XS tail switches `STRATA_ROUTE_TAIL_SKIP` 4 / 7 and the renorm variants (block mode K=4) | edit / short decode | ref | tail4 +28.55% / +12.36%; tail4r +28.00% / +13.53%; tail7 +11.46% / +3.86%; tail7r +9.51% / +2.93% | speed only | **SCREEN RESULT, gates read, NOT promoted**: LOSSY by construction. Token forcing on ROCm 10.2 (margin 0.5 pt, noise 0.021 pt): tail7 PASS (+0.138 pt, [-0.035, +0.312]); tail7r INCONCLUSIVE (+0.319); tail4 INCONCLUSIVE (+0.361, [+0.165, +0.579], no large-margin events); tail4r INCONCLUSIVE (+0.691, worst) (T-2231). Task gate (90 tasks, the reference scored 90/90 = a ceiling that cannot show a small loss): tail4 PASS 89/90 (-1.1 pts [-4.4, 0.0]); tail4r PASS 90/90; tail7r INCONCLUSIVE 89/90 (T-2232). History task gate of plain tail4 / tail7 passed earlier (T-2157). Which variant, if any, becomes an opt-in profile is the owner's decision | T-2206, T-2231, T-2232, T-2157 | dev-v0227, ROCm 10.2 |
| Flash-Next IQ2_XS `STRATA_GDN_CHUNKED` prefill (confirm n=3) | 64K prefill | 2296.8 | 2411.8 | +5.0% | small repeatable gain on IQ2_XS (earlier IQ3_S results negative); UPDATE 2026-12-07 evening: token-forcing gate class A PASS (nbgdnqg-iq2) | T-2207 | dev-v0227, ROCm 10.2 |
| GPU power profile COMPUTE (root, amdgpu sysfs), two ABBA runs on IQ2_XS | edit / short / 32K decode | default profile | first run +7.6% / +13.3% / +12.9% with an unstable A arm; second run +1.5% / +0.9% / +2.5% with a stable A arm, cold 32K prompt -3.0% | **no lever** | measured dead end: keep the default profile | T-2186, T-2201 | dev-v0227, ROCm 10.2 |
| Flash-Next Q2_0 ECAP x wide lookup windows; Q2_0-built expert profile | edit decode | ECAP | lookup 8: -0.4%; lookup 12: -2.8%; Q2_0 profile +4.3% (late base +3.8%) | none | lookup windows: KILLED (screens, n=1-3); expert profile: first screen below the keep bar, but back to candidate by owner order 2026-12-07 with ONE confirm pending (not run, T-2244) | T-2198, T-2199 | positives-v0227, ROCm 10.2 |
| Qwen4-35B-A3B (generic engine) | decode, prefill, MTP acceptance | stock v0.2.27 baseline only (single noisy values, n=1 per arm and case): decode about 75-177 tok/s with MTP; prefill about 3.0-4.1K tok/s at 2K-31K (a first start 1307, three slower starts 2.6-3.1K); MTP drafts accepted 828 of 1073 = 77% in the proof run (T-2152) | **no pancake gain claimed in this row (stock baseline); the dev measurements are the next rows** | none | a different model from Qwen3.6 (our q36 engine cannot run it); runs on upstream's generic engine; no spec-width verdict | T-2152, T-2153 | stock v0.2.27 q4_lite, ROCm 10.2 |
| Qwen4-35B-A3B (q4_lite engine, IQ4_XS pack), build without the compile-time `STRATA_KV_FP8` code ('nofp8'), confirm n=3 per arm; BOTH arms ran `--kv int8` | short decode / edit decode / long3k prefill | 103.0 / 134.8 / 1367.2 tok/s | 122.4 / 173.6 / 1371.5 | +18.8% / +28.7% / +0.3% (flat) | CONFIRMED keep-candidate; the gain is code generation in the RDNA3 decode kernels (the never-taken fp8 branches removed; inferred from the sources, no profile), NOT a faster fp8 route; exactness E0 expected, not proven; UPDATE 2026-12-07 evening: the parity run q4dfp8par says WITHIN-NULL (4 vs 5 of 25 requests differ) and the dev-head confirm q4dfp8c gives +22.4% short / +27.3% edit (opening table 1); dev default for gfx1100 / 1101 / 1102 q4_lite since dbb0d1ede (`-DSTRATA_KV_FP8_BUILD`) | T-2280, T-2298 | dev-v0227, box build-q4l-nofp8-102, ROCm 10.2 |
| Qwen4-35B-A3B (q4_lite engine, nofp8 build), tuned hipBLASLt table (101 rows, 69 new) vs the stock table, confirm n=3 per arm | long3k / long10k prefill, short decode | 1359.1 / 1551.6 tok/s; 123.5 | 1787.9 / 2025.9; 123.5 | +31.5% / +30.6%; +0.0% | CONFIRMED keep-candidate (prefill); table proof applied in 3 of 3 starts; UPDATE 2026-12-07 evening: text check q4dhltq WITHIN-NULL (5 vs 5 of 25 requests differ; no KL tool for Qwen4); not shipped | T-2287, T-2288 | box results/q4d table, nofp8 build, ROCm 10.2 |
| Qwen4-35B-A3B (q4_lite engine, stock-fp8 build), prefill chunk 8192 and the hybrid-cache down projection, n=1 start per arm | long64k prefill; long3k / long64k prefill | 1672.4; 1344.8 / 1672.4 tok/s | `--prefill 8192`: 2331.1; `STRATA_PF_HCDOWN=1`: 1498.3 / 1914.5 | +39.4%; +11.4% / +14.5% | SCREEN only (n=1; floors 0.09-0.31%); UPDATE 2026-12-07 evening: the n=3 confirm nbq4c1 gives pf8192 +39.0% (64K, text identical), hcdown +11.7% / +14.7% (3K / 64K, text differs), gdnchunk +2.4% / +2.8% (text differs); opening tables 1 and 2; `--prefill 1024` / `2048` lost 33-57%; GDN chunked gave +2.6% on long64k only (the +7.7% long3k was a low base); spec K=3 stays best (K=2 -3.9% / -9.9%), PLE mmap / ram and min-p: no gain | T-2283, T-2284, T-2281, T-2282, T-2286 | dev-v0227, box build-q4l-102, ROCm 10.2 |
| Qwen3.6 UD-Q4_K_XL, dense MMQ (`STRATA_DENSE_MMQ=1`, llama.cpp MMQ int8 dense prompt projections) on the v0.2.15 ORACLE build, confirm n=3 per arm | long32k / long64k prefill, short decode | 1091.9 / 662.2 tok/s; 120.9 | 1450.2 / 780.8; 118.9 | +32.8% / +17.9%; -1.7% | CONFIRMED on the oracle; LOSSY (text differs; one-run pf27cmpm: long16k x1.46, long32k x1.33, text closer than the lossy KV references, KL step failed); the path is restored on `dev-v0227` default off (`-DSTRATA_MMQ=ON`, a47692c4e): UPDATE 2026-12-07 evening: the dev measurement nbmq-dense-confirm gives +31.6% / +17.7% (32K / 64K), the same as the oracle although the dev has no expert MMQ; KL 0.0029, top-1 96.9% (pf27cmpd3): LOSSY, default off (opening table 2) | T-2291, T-2292, T-2297 | v0.2.15 with MMQ, ROCm 10.2 |
| Qwen3.6 UD-Q4_K_XL, fused int8 WMMA prompt experts `STRATA_Q36_FUSED_W11=1`, n=1 start per arm | long32k / long64k prefill, short decode | 1038.2 (derived) / 641.6 (derived); not stated | 1115.0 / 671.1 | +7.4% / +4.6%; -0.4% | SCREEN at n=1; UPDATE 2026-12-07 evening: confirm mqs1952w11 n=3 gives +7.3% / +4.4% (32K / 64K) and the one-run KL pf27cmpw3 gives KL 0.0018, top-1 95.4%, so W11 is LOSSY-SMALL, NOT exact (an earlier reading "exact in practice" from the short / edit text identity was wrong; correction); LOSSY; kernel bitwise parity PASS (0 of 135168), layer parity PASS on the three model pairs; dev only | T-2290 | dev branch build-mq27w-102, ROCm 10.2 |
| Inkling-2-Mini (dev build), `STRATA_HIP_MOE_I8=1` prefill; `STRATA_INK_GQA_SHARED` and `STRATA_INK_DEC_FUSE=31` decode; n=1 start per arm | 4K / 32K prefill; 4K / 32K decode | 1525.0 / 1218.9 tok/s | moei8 1631.1 / 1292.7; gqa-ref and fuse31 below | +7.0% / +6.1% prefill; gqa-ref +2.2% / +20.2% decode, fuse31 +5.0% / +4.3% | SCREEN only (UPDATE 2026-12-07 evening: moei8 confirmed at n=3 by nbinkm8c2, +7.0% / +6.1% prefill, smoke differs: opening table 2): moei8 and gqa-ref keep-candidates (gqa-ref changes the text: near class), fuse31 exact; the prefill chunk size (8192 / 4096 / 1024) and the other switches are flat | T-2276, T-2277, T-2278 | dev-v0227, box ink-dev27-102, ROCm 10.2 |
| Qwen4-35B-A3B Compact on a GTX 1660 Ti 6 GB laptop (13.9 GB RAM), `--max-ctx 4096`, `--ram-budget-mib 2048`, no MTP | short decode; 2000-token prompt | n/a | 5.49 / 5.45 tok/s; prompt 24.9 / 24.4 tok/s (decode 4.1) | n/a | MEASURED, slow (SSD-bound, 41.6 GiB read for the 2000-token prompt); three engine defects found and fixed on dev (3662d7d00); random token ids, no pancake switches | T-2295 | dev-v0227, CUDA 12.8 sm_75, Windows |
| Flash-Next IQ2_XS / IQ3_S lossy caps `STRATA_VERIFY_ECAP_WBUDGET` (share 0.3) vs ECAP cap 1 | edit / 32K | ref | IQ2_XS wb30 +33.0% / +12.0%, ecap1 +13.6% / +14.1%; IQ3_S arena wb30 +21.0% / +14.5%, ecap1 +24.5% / +9.4% | speed only | CANDIDATE, lossy, NO quality gate has run for WBUDGET | T-2134, T-2135 | branch `q20-r2`, ROCm not stated in the row |
| Flash-Next IQ2_XS / Q2_0 `STRATA_GDN_CHUNKED` prefill | 64K prefill, n=1 | default 3074 (IQ2_XS) | +5.8% (IQ2_XS), +9..+12% (Q2_0); earlier runs -3.2% (Q2_0), -12.7% (IQ3_S) | not a three-pack result | OPEN; the IQ2_XS confirm of 2026-12-06 gave +5.0% at 64K (next rows, T-2207) | T-2133, T-2126 | dev, ROCm not stated in the row |
| Inkling 2 Mini `STRATA_INK_GFX11_FAST` | prefill 4K / 32K / 64K / 118K | 1884 / 1521 / 1270 / 1007 | 3035 / 2628 / 2282 / 1884 | +61% / +73% / +80% / +87% | CANDIDATE; documented NOT bit-exact; UPDATE 2026-12-07 evening: the gain is REPRODUCED on ROCm 10.2 on the dev build as a SCREEN (n=2: +69% / +82% at 4K / 32K, decode -1.1%, nbinkfast-screen2); the bundle KL is about 0.0024 (T-2166); the n=3 confirm and the KL run are queued (nbinkfast-conf2, nbinkfast-kl2); branch `ink-all` for the row above | T-2118 (n=2) | ink-all a28e4c0e5, ROCm 10.0 (T-2116) |

Qwen3.6 and Ornith run on the separate q36 engine, not on the Flash-Next path: the arena, ECAP, overlap and hipBLASLt work of the main line do not apply there.

### Not measured, unknown, failed

- **Not re-measured on v0.2.27:** every main-line row above except the hipBLASLt table row (T-2154); the IQ2_XS 0.2.27 trio (T-2172) and the IQ3_S trio (T-2150) are both MUDDY and claim nothing. The Q2_0 ECAP confirm on 0.2.27 is T-2171.
- **Host tests on v0.2.27 (ROCm 10.0, T-2149):** 430 ctest tests; positives-v0227 failed 3 (`batch_rows_parity`, `native_grouped_parity`, `ple_parity`), all three also fail on stock v0.2.27; `cvec_parity` hit the time limit on both trees (unverified pair). No ROCm 10.2 ctest run exists.
- **IQ3_S stock was never run on the stock tree:** the IQ3_S comparator is our own resident stack (T-2036); there is no stock-versus-ours IQ3_S number.
- **Q2_0 ECAP:** the n=4 confirm on 0.2.27 / ROCm 10.2 gives edit +27.6% and nothing on short or 64K decode (T-2171; the earlier warm and 64K rows of T-2121 do not reproduce); all three quality gates pass on that build (T-2189, T-2190, T-2196); no clean WBUDGET result exists and WBUDGET has no gate.
- **Host-flag build variants** (compile-time variants of the host side): expected flat. That is an expectation, not a result; no row is cited.
- **hipBLASLt table:** no heuristic-only versus table versus our dense kernel comparison per shape (not measured); a fair autotune check needs the full shape list (autotune without a table was -25.9% vs the heuristic, T-2127).
- **ECAP gates** were NOT rerun on v0.2.24 for IQ2_XS (they passed on an earlier build, T-1889 / T-1896); no KL or task-quality measurement of the IQ3_S pack beyond the IQ3_S gates (T-2070..T-2072); the Q2_0 ECAP gates are T-2189, T-2190, T-2196.
- **UPDATE 2026-12-07: the one-run comparisons of the next bullet ran (T-2268 FA stack, T-2269 Ornith routes); the text of this bullet is the state of 2026-12-06. Screen results of 2026-12-06 whose quality gates have not run** (the Ornith prefill route and the Qwen3.6 FA stack; their one-run comparison stages pf27cmpo / pf27cmpq are queued, no result): speed screens only, n=1-2 starts per arm, nothing is a promotion; the long-context text of the FA stack and the placement text of the Ornith route were not compared. The IQ2_XS tail switches now have their token-forcing and task gates (previous table, T-2231 / T-2232), still not promoted. The IQ2_XS decode flag screens of 2026-12-05 (T-2174 .. T-2185) found no confirmed gain.
- **Release candidate:** the branch `release/v0227-rc1` (box-verified head 4cf97b940, tree 1d158954233d; final head 3c6ccfbc5: positives-v0227 + the removal of the lossy `pancake-iq3-ecap` profile + the hunk-level port of six Qwen3.6 / Ornith prefill switches, all default off (PF_GROUPED, REQUANT_DOWN, ATT_GROUPED, FA, FA_HEAVY_FIRST, FA_FAST) + the raw-buffer weight loads L11, enabled `=2` in the three shipped presets by owner order) was verified on the box (2026-12-07): host tests PASS (433 tests, 3 failed, all also failing on stock, T-2262), no regression found on IQ2_XS (ok), IQ3_S (MUDDY, inside -3%), Qwen3.6 (ok) and Ornith (ok) default paths (T-2263 .. T-2266); the receipt was NOT-OK only for IQ3_S MUDDY and Q2_0 not run and was ACCEPTED by the owner (T-2267); Q2_0 and the IQ3_S rerun are untouched; L11 has a bitwise parity PASS and a microbench gain (best +9.4%), its end-to-end effect is unattributed (T-2253, T-2263); the six q36 / Ornith prefill switches are LOSSY OPT-INS, default off, with the measured trade (T-2268, T-2269); the final rc head is 3c6ccfbc5 (tree 4092f212addb), which differs from the box-verified 4cf97b940 by the JSON note text of terminal/data/settings-register.json only (T-2273); the release is on hold for the owner's final yes (MOD_PLAN.md 'STATUS 2026-12-07 EVENING'; the box runbook is its section 'HOW TO USE THE BOX'). Stale text in `terminal/strata_control/pancake_profile.py` (the Inkling description's KL range, the `pancake-q36` description's 'NOT yet gated at long context; Q6_K_XL and Ornith not measured', although rows T-2173, T-2193, T-2195, T-2213 exist) is listed as open in MOD_PLAN.md; it is code text with unit-test assertions, not README text.
- **Inkling:** the combined profile arm and its quality (KL) numbers have no ledger row yet; int8 KV, ECAP2 and `DF2_KV_COST` measured no gain or a loss on an earlier build (T-2117, T-2119). Re-screened on the candidate build, one switch against stock: `STRATA_INK_KV_INT8` NEGATIVE (32K prefill -1.86%, decode -3.25%, KL 0.005155, top-1 97.66%) and REMOVED from the tree; `STRATA_INK_SYNC_H2D` flat (within 0.5%); `STRATA_INK_ROUTE_TRACE` is a working tool (-1.1% decode, trace valid, text identical); `STRATA_INK_VERIFY_ECAP=2` and `STRATA_INK_DF2_KV_COST=0.54` flat (inside the 16% control spread, text identical to stock); `STRATA_INK_LOOKUP=4` (with `LOOKUP_MAX 6`) passes the screen (edit-case decode +17%, barely above the 16% control spread; 32K decode -3.08%, inside its noise; text identical). The flat and screened switches stay in the tree as default-off opt-ins and are not recommended by default.
- **Other GPUs, other CPUs, CUDA, RDNA2/RDNA4, Gen3 PCIe, less than 62 GB RAM:** no pancake measurement. Other models: only what the tables above show.
- **The Windows box** is code and docs only; every GPU number comes from the Linux box.

## 1. What this is (background)

The rest of this file is the earlier README, kept for reference and restructured only where a section moved to the top: switch census, validation status, build and run, credits and the research table. Where it says v0.2.24, the measurement was made on that base.


- A performance fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) **v0.2.24** (base: upstream tag `v0.2.24`, `70ac2f246`, engine 0.1.72; our additions are replayed on it, `git diff v0.2.24 HEAD`) for single-user agent serving on an RX 7900 XT 20 GB, Linux/ROCm. The previous base was v0.2.23 (snapshot `2ef633765`).
  CUDA stays buildable (compile-checked on the PC for sm_75; no CUDA speed work on this base). Upstream's front-page text (install, hardware, licence) is kept in section 7 below; the rest of the old upstream `README.md` is in git history.
- **Everything added is opt-in (default off) unless listed here.** With no switch set the engine takes upstream's code path. Defaults that differ from upstream v0.2.24 (the unconditional fixes of ours that v0.2.24 does not have; checked against the port tracker):

| default that differs | what changes |
|---|---|
| expert-arena THP request | `MADV_HUGEPAGE` only when free 2 MiB blocks hold the arena + 2 GiB (was half: engine killed by systemd-oomd while loading); `STRATA_ARENA_THP=1` still forces it |
| `--lookup-max-t` with `--draft dflash2` | clamped to the drafter's 8 rows (longer ended the request, T-1200..T-1204; v0.2.24 does not clamp) |
| sampler, `gdn_gate`, other engine fixes | greedy rule (NaN or tiny temperature = argmax); `gdn_gate` covers every token (T-576); `iq_embed_rows` past 65535 rows; KV-stream miss list bounded; `PleReader` re-open cannot hang; `ConversationCache::put` as one transaction (upstream PR #5530); KVA early exits (upstream PR #5273) |
| server | stdin writes under the write lock, gone pipe = `EngineDied`; engine log over `STRATA_LOG_ROTATE_MIB` (512 MiB) set aside before a start; `/status`, `/pancake`, `/status.json` page; Linux AMD telemetry |
| build | gfx11 DPP shuffles only with `-DSTRATA_HIP_DPP_SHFL=ON` (default OFF); the `strata_kernels_cpu` link fix is now upstream (v0.2.24 `15a3374a6`) |

(Port of the v0.2.23 positives line: 65 commits ported clean, 7 with a resolved conflict, 1 already upstream, 7 document commits dropped; MOD_PLAN.md top. Commits: `git diff v0.2.24 HEAD`.) No tuned-flags profile is shipped (`terminal/data/tuned-flags.json`: empty `profiles`): plain `strata` start-up arguments are upstream's.

## How does it work?

How pancake-strata works. Sources: `docs/HOW_IT_WORKS.md`, `docs/DETAILS.md`, `MOD_PLAN.md` section 10, `engine/`; "inferred" = our reading.

**Layout.** Qwen3.8-Flash-Next: 48 layers x 512 experts, 10 active = 24,576 experts of 1.408 MB (MOD_PLAN section 5 item 15). The IQ2_XS pack (ISTA-DASLab GSQ-RCO) takes about 36 GB of experts + 6 GB in RAM. The **GPU** holds the dense part (attention and DeltaNet mixers, routers, shared experts, head, MTP layer, int8 KV with a 32768-token resident ring) and an **expert cache** of about 44% of the experts (MOD_PLAN section 10; about 10.8k slots, about 14 GiB, inferred; its 32K prefill loan: 10,733 slots / 14.37 GiB). **RAM** pins all experts; the **CPU pool** computes the ones the GPU lacks, in place, at the same time as the GPU. The **SSD** holds the 28.8 GB PLE n-gram table, a few rows per token (`--ple-io direct`).

**Prompt.** The prompt is cut at turn boundaries and read in chunks (auto up to 32768 tokens); next-layer experts stream over PCIe into a ring while attention runs; GEMMs use hipBLASLt (upstream's gfx1100 table); 64 tokens or fewer use decode windows (`--short-read`).

**Measured bounds (5950X, 7900 XT; T-1986, T-1987, T-1996, T-2008).** DRAM read tops out at 48.0 GB/s (94% of 51.2), PCIe H2D at 28.4 GB/s; while the CPU pool streams and expert copies run, CPU reads lose 29-34% and copies 40-46% (host DRAM is shared); in decode the GPU is busy only about 52% of the wall, the idle time sits mostly between windows (CPU-expert wait, sync). **Clock:** under a full-load prefill the GPU holds a median 2400 MHz at the 257 W board cap (maximum allowed 290 W; T-1996, T-1997), so the dense kernel's 74 TFLOPS are 72% of the 103 TFLOPS peak at that clock (T-2010). **Per verify round (stack, T-2008):** period 22.0-22.5 ms = GPU wait 15.4 ms (69%) + exposed CPU pool 2.8 ms (12.4%) + stage 0.6 ms + draft 2.05 ms (9%, serial) + tier adapt (1-2% of the mean); the GPU path itself is the largest part.

**Decode.** Each step is a **verify window**: row 0 is the last committed token (always kept); rows 1..T-1 are draft tokens, committed only if the drafts before them are accepted. Drafts come from the MTP head, DFlash2 (8 rows) or prompt lookup. The GPU runs routers, dense layers and VRAM-hit experts while the CPU pool computes missed experts; the results combine and the agreeing prefix is committed. Lossy switches act on draft rows: ECAP drops CPU experts only a draft row needs; deferral lets CPU rows join half a layer late.

**Adaptive tier.** Routing statistics move experts into VRAM: a learned start profile, `--adapt-swaps` per round, `ADAPT_KMISS`, `ADAPT_SWAPS_AUTO`, `PROMPT_TAIL` (the last prompt chunk counts as usage).

**Conversation cache.** GDN state cannot be rolled back, so reuse needs checkpoints (113-118 MiB, at turn boundaries and every 16K tokens). A parked conversation is a host-RAM snapshot (111 MiB + 14.9 KiB/token + checkpoints), restored when a request extends it; `MSG_CKPT_TAIL` adds a checkpoint before the last message.

**Harness.** `abtest.py`: paired arms, fast-regime rows only (regime check: cold 32K prefill >= 1780 tok/s); `quality_gate.py` (token forcing) and `task_gate.py` gate lossy arms; `replay_turns.py` replays an agent session.

```
prompt: chunks -> GPU attention/GDN + routers -> experts: VRAM hit | PCIe ring
decode: draft -> window [row 0 | drafts] -> GPU dense + VRAM experts || CPU pool (RAM) -> combine -> commit
```

## Where the documents live

Only these exist (`AGENTS.md`); the same files are on `main` and `positives` (base Strata v0.2.24).

| path | content |
|---|---|
| `README.md` | this file (front page); `README-PANCAKE.md` is a 3-line stub that points here |
| `README-7900XTX.md` | the performance fork of AlligatorDan (Strata-7900XTX, MIT) whose engine work this line carries since the `perf-v0229` merge: his own front page, kept as he wrote it (an allowed exception to the three-document rule, a third-party document) |
| `AGENTS.md` | rules: documentation rules, test protocol, branch model |
| `MOD_PLAN.md` | status, owner decisions, GPU queue, do-not-repeat, architecture facts; section 5 'HOW TO USE THE BOX' = the Linux-box runbook (access, waiter, queue, reading results, release steps) |
| `TEST_LEDGER.md` | every test, `T-nnn` (rows to T-2301) |
| `LEADS.md` | ideas not ported, with source and our status |
| `tools/skills/pancake-program/SKILL.md` | the `pancake-program` skill (template for tuning on your hardware; an allowed exception to the three-document rule, owner decision 2026-12-05) |
| `plan.html` | generated board (`tools/pancake/plan_page.py`) |
| `docs/` | upstream guides: `HOW_IT_WORKS.md` (tour), `DETAILS.md` (engine, server), `AMD_HIP.md`, `AMD_HIP_PERFORMANCE.md` (HIP, gfx1100), `QUANTS.md` (Unsloth K-quants), `MODELS.md`, `INSTALL.md`, `SETTINGS.md` (switch list), `KVA.md`, `PROMPT_CACHE_TAIL.md`, `MESSAGE_BOUNDARY_CACHE.md`, `BATCHING.md`, `TROUBLESHOOTING.md`, `TERMINAL*.md`, platform pages, `release-notes-*.md`; folders `bench-results/` (community runs), `benchmarks/`, `data/`, `history/` (finished campaigns), `paper/`, `media/`, `lang/`, `monitoring/`, `work/` |
| `terminal/data/settings-register.json` | switch registry; `docs/SETTINGS.md` is generated from it |
| `bench/specs/` | A/B specs (151 here; 314 on `dev`, which also has the specs of the dev-only switches); `bench/quality/`, `bench/tasks/` gate sets |
| `bench/results/` | raw run output: NOT in this tree; it lives on `dev` (`2026-12-02-box`, `-arch`, `-cmp`, ...) and in the `archive/*` tags |
| `tools/pancake/`, `configs/pancake/` | harness tools; presets (`*v0223*` names, measured on v0.2.23 with ROCm 10.0; this tree has no `v0224` variants yet, a to-do; the files are not renamed) |
| `.github/CONTRIBUTING.md`, `.github/pull_request_template.md` | contribution rules, PR template |

Branches: `main` = `positives` (same tree: Strata v0.2.24 plus the positives, all default off; since 2026-12-02 night, the earlier v0.2.23 line stays reachable in the history and by the tag `archive/main-backup-2026-12-02h`); `dev` = everything coded, untested or negative and its results, still on the v0.2.23 lineage until the dev cutover (`dev24`, pending); a switch moves to `positives` only after a positive box verdict; `archive/*` tags keep every retired branch.

## Research and ideas behind it

Citations are only those written in the repo or checked on arXiv / the venue page ("web-checked"). LEADS.md marks paper numbers `[paper]` (abstract read, authors' hardware); none is a target here, only paired box runs count. **pos** applied, positive; **flat** applied, no gain; **rej** rejected by measurement; **np** not ported; ids are TEST_LEDGER.md rows.

| idea | source | in the build | our result |
|---|---|---|---|
| verify drafts in one pass | Leviathan, Kalman, Matias, "Fast Inference from Transformers via Speculative Decoding", ICML 2023, arXiv 2211.17192 (web-checked) | verify window (`engine/src/core/verify.cpp`), `--spec 4` | pos, upstream depth; spec 2 -5%, 5/6 flat (T-118, T-149, old base) |
| block drafter on target features (DFlash) | arXiv 2602.06036 as cited in LEADS Z3 (title, authors not in repo); drafter tjm8874, weights Inco AI | DFlash2 (`engine/src/core/dflash2.cpp`) | vs MTP: MTP +4..+8% long decode, -8% warm edit (T-1878); ring f16 flat (T-1936) |
| MTP head | the model, upstream; no paper cited | `--mtp`, `--mtp-draft-vocab` | vocabulary beats an MTP control, not DFlash2 (T-1720, T-1722) |
| EAGLE; Medusa | Li, Wei, Zhang, Zhang, arXiv 2401.15077, 2024; Cai et al., arXiv 2401.10774, 2024 (web-checked) | none (DFlash2 reuses target features; both need training); typical acceptance only as `STRATA_TYPICAL_THINK` (dev) | np |
| prompt lookup | no paper cited; kindi (LEADS Part J) | `--lookup-max-t` | pos on edits +8.8% +-6.8 (T-126, old base) |
| suffix index; draft trees (Hydra, SpecInfer, Lookahead, Sequoia) | named in LEADS A24, Parts E, F; no ids | `suffix_drafter.hpp`; `STRATA_HYDRA_TOP2` (dev only) | trees np by reasoning (GDN state forks per branch, wider expert union); suffix: replay +2.0% accepted, no box row |
| utility-gated speculation | Cascade, arXiv 2506.20675 (LEADS Z3) | `STRATA_SPEC_ADAPT` (dev only) | rej, section 4 |
| expert deferral | KTransformers: Hongtao Chen et al. (first author per BibTeX), "KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models", SOSP '25, doi 10.1145/3731569.3764843 (web-checked); lask3802 PR #2689 | `VERIFY_DEFER_CPU` (lossy) | pos alone: warm edit +8.4%, longdec32k +10.8% (T-1874); nothing on ECAP (T-1927); |
| CPU/GPU hybrid experts | Fiddler: Kamahori, Tang, Gu, Zhu, Kasikci, ICLR 2025, arXiv 2402.07033 (web-checked); our CPU pool is upstream's (link inferred) | CPU pool; Fiddler's latency gate = `PREFILL_CPU_SHARE` (off on gfx11) | share in prefill -5..-30%, dropped (LEADS A30) |
| hot / cold split | PowerInfer: Song, Mi, Xie, Chen, SOSP 2024, arXiv 2312.12456 (web-checked); our usage-ranked VRAM tier is an analogue (inferred) | tier; `STRATA_DOWN_T` (its transposed layout, dev only) | layout np |
| cache replacement: LeCaR, OLeCaR, CACHEUS, ARC; ClassLRU | Vietri et al. HotStorage 2018; arXiv 2009.11330; FAST 2021; Megiddo and Modha FAST 2003 (as in LEADS Part G); llama.cpp `c4fb57969` | offline `tier_laws.py` (dev only) | our tier beats LRU-class policies by about a hit point (T-669); ClassLRU 0.8950 hit at 199 swaps per window vs ours 0.8831 at 116 (T-452): rej |
| tier control: k-miss, hill climb, prompt tail | ours; HotRod (sangharshadhyeta) for PROMPT_TAIL | `ADAPT_KMISS`, `ADAPT_SWAPS_AUTO`, `PROMPT_TAIL` | pos small: edit +4.1% (T-1951), +4.2% (T-1746) |
| routing-aware prefetch | FATE, arXiv 2502.12224 (LEADS Part I; our `RouterLookahead`, same predictor); ProMoE, HOBBIT (LEADS B12, B13) | `expert_source.cpp`; `LOOKAHEAD_GPU` | on by default, +10% (T-192, old base); next-layer recall only 19-29%, copy side -3..-4% (T-528); foresight swap 0.97x (T-190); ProMoE +4.6% modelled (T-427) |
| cache-aware routing, budgets | Cache-Prior (LEADS A1), MoE-Spec arXiv 2602.16052, AcceptMoE arXiv 2608.02989 (LEADS Z3, abstracts) | `STRATA_ROUTE_PRIOR`; budgets on dev | rej: mismatch 2.89% (T-294); top-1 agreement 92.0% (T-961) |
| **ECAP** | jmnargi (upstream PR #3545 "relaxed MTP"); MoE-Spec is the nearest published relative, not a source. Ours: per draft row, CPU-missed only, lowered gate, gates | `VERIFY_ECAP`, `verify_ecap.hpp` | pos, lossy: edit +45%, short +8.3% (T-1927); token forcing PASS, 9410 tokens (T-1889); task gate 36/36 (T-1896). A gate shows "no measurable loss", not proof |
| quantisation | ISTA-DASLab GSQ-RCO packs, taken as given, no paper cited; `docs/QUANTS.md` covers Unsloth K-quants; EXL3 / QTIP arXiv 2406.11235 (LEADS Part R); FloE arXiv 2505.05950 | model files | Q2_0 80.6% top-1 vs Q8_0 (T-377); EXL3, FloE np (pack fixed) |
| BitDecoding-style WMMA attention | LEADS B48 | `STRATA_ATTN_WMMA` (dev only) | flat: kernel 1.7x in micro-benchmark (T-031), end to end neutral, attention about 3% of decode (T-017, T-019). KV: int8 daily; k8v4 (KIVI-class, NeurIPS26 "Length, not bit width") not adopted, prompt -26% (T-1740) |
| kernel ideas from other projects | nicejunjie (Strata-rdna3); miskahm's hipBLASLt table; hipfire Redline PM4 replay (LEADS Part P) | `COMBINE_CPU`, `WAIT_FUSE`, `ROUTE_PUBLISH`, `PCIE_OFF`, `RDNA_MMVQ_WAVE` | not measured on this base; old base: bundle 87-101 to about 112 tok/s (T-009), table prompt 1,345 to 1,850-1,920 (T-096); Redline np; `strata-poly`, MMQ left out (section 4) |
| checkpoint caches for hybrid models | Marconi, vLLM, SGLang (LEADS Z3.1, no ids); `MSG_CKPT_TAIL` Xananthium | `MSG_CKPT_TAIL`, snapshot / park | pos: -37% prompt time on reuse (T-1747); `SNAPSHOT_PIN` inert (T-1954) |
| grammar; loop guard | basalt (jesdga95); Project Maya (PR #613) | `--grammar on`; `STRATA_LOOP_GUARD` | host tests only; early PLE rows (ours, dev only) rej, section 4 |
| A/B with regime canary; token-forcing and task gates | ours; "SpecPilot" rate and event rules (`quality_gate.py`); kindi near-tie; "Displacement Is Not Direction", arXiv 2606.19558 (`task_gate.py`) | `abtest.py`, `quality_gate.py`, `task_gate.py` | drift up to 15% between sessions; the 20-request set is INCONCLUSIVE 22% for an identical arm; text identity cannot judge exactness (T-1750) |

| expert redundancy (delta / shared-base storage of experts) | ours, offline on Qwen3.6 Q4 experts (layers 3, 20, 37) | none | rej: cosines about 0, a delta never beats an independent copy at 8 / 6 / 5 / 4 / 3 bits; transcode 8 to 4 bits error 0.083, to 3 bits 0.171 (T-2014) |
| more expert slots (residency simulation) | ours, offline on recorded routing | none (model, not a build) | +25% slots -37% misses, +50% -64%; with ECAP +5..+14% decode (factor 2 uncertain); two experts per slot needs 1.146 bits per weight: out (T-2013) |
| mixed precision per expert | LEADS AC52 | none | only after a gate-weight trace; the transcode ladder above is the cost side (T-2014) |
| dense / expert kernel variants, AMD material | GPUOpen, AITER, CK read; wave-quantization table | dev only | AMD material thin for gfx1100; wave quantization closed; no external kernel to import (T-2010, T-2011) |

Split: verify, offload, deferral, prefetch and cache policies are other people's ideas, re-measured here; ECAP's per-row form and lowered gate, the tier variants, the gates and the harness are ours and unpublished. LEADS.md finds no paper on CPU-expert offload for AMD / ROCm, 512 experts and a GDN hybrid: outside numbers are upper bounds.

## 2. What is in the build

Registry: `terminal/data/settings-register.json` (32 names added against upstream v0.2.24 (29 + the three cost-guard names of 2026-12-03), rows in `docs/SETTINGS.md`; `python tools/settings_register.py --check` passes). **exact** = same tokens by construction or parity test; **lossy** = changes the output. "Not measured" = no row on this base (older-base rows do not transfer and are not quoted); "dev only" = the name is not in this tree.
All default off (`ECAP_MIN_ROWS` code default 2, `DEFER_CPU_BELOW` 0.1 when deferral is on). "host tests" = unit tests without GPU.

### Speculative verify and the decode window

| switch | what it does | class | evidence |
|---|---|---|---|
| `STRATA_VERIFY_ECAP=n` | each draft row of a verify window (rows 1..T-1, never row 0) may add at most n CPU experts nobody read yet; the rest are skipped (no renormalisation); not in prompt reads, enforced grammar spans, batch or pipelined windows | lossy | v0.2.24: edit +92% cold / +40% warm, long3k decode +28%, 32K decode +12% against stock v0.2.24 (T-2007); v0.2.23: edit +45%, longdec32k +5.9%, short +8.3% T-1927; token-forcing gate PASS T-1889 (9410 tokens) and task gate 36/36 in every arm T-1896, both on build `1d6c0aeec` (NOT rerun on v0.2.24) |
| `STRATA_VERIFY_ECAP_MIN_ROWS=N` | the cap acts only in windows of N rows or more (code default 2) | lossy | arm of the rows above (`plus-ecap0-from5`); MIN_ROWS 4 / 3 are leads, within noise and need gates (T-2006) |
| `STRATA_VERIFY_DEFER_CPU=1` | CPU rows of layer l join the residual one half-layer late (expert deferral) | lossy | A-B-A-B fast rows: cold edit +12.7%, warm edit +8.4%, longdec32k +10.8% T-1874; gates T-1879, T-1880; nothing on top of ECAP T-1927 |
| `STRATA_VERIFY_DEFER_CPU_BELOW=w` | deferred layer waits for CPU rows of routing weight >= w (default 0.1 when deferral is on) | lossy | T-1865, T-1874 (default form); all-late loses 9% on longdec32k (MOD_PLAN.md section 'Update 2026-12-02') |
| `STRATA_VERIFY_DEFER_CPU_TOP=n`, `_FOLD=n` | rank guard (top-n entries stay on time); fold light jobs into one pool pass | lossy | TOP=2 alone passes the gate; TOP=2+FOLD=1 gate INCONCLUSIVE, best warm edit (+15%) T-1881..T-1883 |
| `STRATA_COMBINE_CPU=1`, `WAIT_FUSE=1`, `ROUTE_PUBLISH=1`, `PCIE_OFF=1`, `LOOKAHEAD_GPU=1` | CPU rows and GPU hit rows combined in one launch with a shared router gate; host-plan wait + copy in one launch; router top-10 and doorbell publish in one launch; with `--pcie-frac 0` the window graph leaves the PCIe path out; next-layer prefetch router on the GPU | exact (COMBINE_CPU by construction) | not measured on this base |
| `STRATA_MMVF_EXACT78=1` | exact 7/8-row BF16 multi-row GEMV instances | exact | not measured on this base; inert under `STRATA_MMVF_ROWS=1` |
| `STRATA_RDNA_MMVQ_WAVE=3` | wave32 one-wave-per-row MMVQ for decode GEMVs the packed layouts leave | exact (`rdna_wave_parity`) | not measured on this base |
| `STRATA_GR_DOWN_PF=2` (or 3) | staged hyper-connection down projection keeps 2/3 weight tiles in flight | exact (bitwise, parity ctests `gr_parity_down_pf2/3`) | longdec64k +3..+6% in screens T-1702; no difference above noise in the final comparison T-1746 (`=3` unconfirmed) |
| `STRATA_DQ_FAST=1` | Q6_K / IQ4_XS prompt dequant to FP16/BF16 with 16-byte stores | exact (parity `dequant_wide_parity --fast`) | no speed result |

### CPU adaptive tier, prompt and cache

| switch | what it does | class | evidence |
|---|---|---|---|
| `STRATA_PROMPT_TAIL=1` (+`_W`, `_MIN`, `_MAX`, `_RANKS`) | last prompt chunk's routing joins the tier's usage; one tier round before the first window; W 16, MIN 256, RANKS 2 | exact (placement) | edit +4.2 +-3.6% T-1746; decode at 32K +3..+5% in lead tests T-1688, T-1691; gate PASS (all-on arm, +0.069 pt) T-1748 |
| `STRATA_ADAPT_KMISS=k,W` | tier admits an expert after k misses in the last W rounds (W<=8), evicts the least recently routed | exact (text identical) | two runs, same sign: edit +4.1%, longdec32k +2.3% (T-1951); first screen edit +7%/-2%, longdec32k +11.7% (T-1950); both dev ledger; the adapt arguments alone: edit +14%/+9.5% (T-1962) |
| `STRATA_ADAPT_SWAPS_AUTO=1` | swaps per round chosen online by a hill climb on window time, [8,192] | exact (placement) | screens edit/longdec32k +4..+7%, short about -2% T-1666, T-1669; no difference above noise in the final comparison T-1746 |
| `STRATA_ADAPT_PERSIST=1` | the serve loop's adaptive round runs on one persistent worker | exact | not measured |
| `STRATA_IDLE_ADAPT_DRAIN=1` | lands the in-flight tier round while idle after DONE | exact | host tests T-1884; no speed row |
| `STRATA_MSG_CKPT_TAIL=N` | prompt read also checkpoints before its last message when it has <= N tokens and the prefix >= 8192 | exact by design; engine check not run (T-1751, T-1750) | replay: -37% prompt time on reusing requests T-1747 |
| `STRATA_CACHE_STATS=1` | park/restore log lines add bytes and GB/s | exact (log only) | works, no cost T-1734 |
| `STRATA_SNAPSHOT_PIN=1` (DEV ONLY, not in this tree) | page-locks host segments of a conversation snapshot | exact | forced-arm replay INERT/MUDDY T-1954 |
| `STRATA_HIPBLASLT_DESC_CACHE=1` | keeps hipBLASLt launch descriptors per prompt-GEMM shape | exact | not measured |
| `STRATA_Q36_REQUANT_DOWN=1` (default off; on `dev-v0227` and in the release candidate `release/v0227-rc1`, not in `positives-v0227`) | Qwen3.6 engine only: IQ4_XS down experts to IQ4_NL (lossy, tiny), Q4_K to Q5_K at load | LOSSY-SMALL opt-in (owner decision 2026-12-07) | Ornith with the FA stack: prefill x18.84 at 16K, decode ratio 0.881, KL 0.005778, T-2269 (the old MUDDY T-1953 screen is superseded) |
| `STRATA_Q36_PF_GROUPED=1` (default off; dev and release candidate) | Qwen3.6 engine only: prompt chunks of layers without a faster route run on the grouped native kernels | LOSSY-SMALL opt-in (reclassified from E0 exact 2026-12-07: not bit-identical) | Ornith: prefill x13.98 at 16K, decode ratio 0.919, KL 0.008232, top-1 0.9692, T-2269 |
| `STRATA_Q36_ATT_GROUPED=1` + `STRATA_Q36_FA=1` (+ `STRATA_Q36_FA_HEAVY_FIRST=1`, `STRATA_Q36_FA_FAST=1`) (default off; dev and release candidate) | Qwen3.6 engine only: grouped prompt attention + WMMA flash attention (HEAVY_FIRST walks the grid longest block first, exact; FA_FAST is bit-identical to FA) | LOSSY opt-in (FP16-level; the stack is lossy) | Qwen3.6 Q4_K_XL: prefill x1.15 at 16K, x1.26 at 32K, decode 0.997, KL 0.002196, T-2268; FA_FAST not measured on the release candidate |
| `--mtp-draft-vocab` + `terminal/data/draft_vocab_en_code.bin` | code/tool-call draft vocabulary for the MTP drafter; builder `terminal/tools/vocab_corpus.py` | exact | beats an MTP control in two runs, not the DFlash2 preset T-1720, T-1722 |

### Server and harness

| switch | what it does | class | evidence |
|---|---|---|---|
| `--grammar on` | grammar-constrained tool-call/JSON replies (engine + three API routes) | exact to the grammar | host tests; ECAP is not applied inside enforced spans |
| `STRATA_LOOP_GUARD=1` | repeat-loop guard (Project Maya port); config `reasoning_budget_grace` (0) | changes replies when it fires | host tests only |
| `STRATA_REQ_TIMELINE=1` | one engine timeline line per request (`tools/pancake/req_timeline.py` joins server and engine) | log only | T-1832, T-1884 |
| `STRATA_TURN_LOG` (config `turn_log`), `STRATA_AGENT_COUNTERS=1` | per-request JSONL log with agent-loop counters | log only | host tests |
| `STRATA_SERVER_CPUS=off\|auto\|list` | moves the server's threads off the engine's host cores (Linux) | exact | T-1852 host tests; no speed row |

Rows marked "not measured on this base" stay default off and carry no claimed gain (also `STRATA_GEN_LINE_CACHE`, the loop guard and the grammar path). Registry notes saying "default on in the fork" describe the old line; here they are off (checked in code).

## 3. Recommended daily settings (Qwen3.8-Flash-Next IQ2_XS, RX 7900 XT)

Base: preset `configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json` (upstream's arguments: `--spec 4 --spec-min-p 0.5 --mtp`, int8 KV, `--kv-resident 32768`,
`STRATA_HIPBLASLT_TUNING` = upstream's gfx1100 table; the file name still says v0223; the presets were measured on v0.2.23 / v0.2.24 with ROCm 10.0, `lib_dirs` core-10.0). Measured opt-ins, set as environment variables:

| opt-in | effect (fast-regime rows, box) | class |
|---|---|---|
| `STRATA_VERIFY_ECAP=0 STRATA_VERIFY_ECAP_MIN_ROWS=5` | edit cold about +100%, warm +33..+41%, longdec32k +19..+22%, short +10..+13% (T-1962, T-1963 stack arms; T-1927 alone: edit +45%, longdec32k +5.9%, short +8.3%). Long decode at 64K: no loss; the single -9% of T-1963 (n=1) was not reproduced (T-1975..T-1977): base at 64K ranges 63.3..83.1 tok/s across sessions, the stack 71.1..78.5, same-session pairs about +6% and +13% (n=2). Single runs; gates ran on the consolidated build, not on `positives` | lossy; token-forcing and task gates PASS (T-1889, T-1896) |
| `STRATA_PROMPT_TAIL=1 STRATA_PROMPT_TAIL_W=64`; `STRATA_ADAPT_KMISS=2,4 --adapt-every 1 --adapt-swaps 32`; `STRATA_GR_DOWN_PF=2` | numbers in section 2 (PROMPT_TAIL +4.2 +-3.6%, KMISS +2..+5% over two runs, the adapt arguments alone edit +14%/+9.5% T-1962; GR_DOWN_PF no gain above noise T-1746) | exact; add +2..7% at most, single runs |

**Tuned stack measured on v0.2.24 (tune24, T-2006):** `STRATA_VERIFY_ECAP=0 STRATA_VERIFY_ECAP_MIN_ROWS=5 STRATA_ADAPT_SWAPS_AUTO=1 STRATA_PROMPT_TAIL=1 STRATA_PROMPT_TAIL_W=64 STRATA_ADAPT_KMISS=2,4` with `--adapt-every 1 --adapt-swaps 32`: against the base mean edit +124% cold / +41% warm, 32K decode +22%, 64K +6% (single runs, stack spread at 64K 88-96 tok/s); the v0.2.23 stack carries over unchanged. Leads, not settings: ECAP `MIN_ROWS` 4 / 3 (32K +6% / +3%, within 1-2x noise, lossy, gates needed); removing `SWAPS_AUTO` (fixswaps16) is worse on edit (-19%). The ECAP quality and task gates were NOT rerun on v0.2.24.

**Setup profiles (owner decision 2026-12-02: this fork's `./setup.sh` applies the exact pancake profile by default; `--profile stock` opts out).** Presets made from the base above, measured on v0.2.24, ROCm 10.0, RX 7900 XT, not yet run end to end through setup:

| command | what it writes |
|---|---|
| `./setup.sh --profile pancake` (Windows: `START-HERE.bat --profile pancake`) | the tuned stack (`flashnext-iq2_xs-v0224-pancake-hip.json`): the exact members below plus the **lossy** speculative-window cap `STRATA_VERIFY_ECAP=0`, `MIN_ROWS=5` (edit about +92% cold / +40% warm; gates not rerun on v0.2.24) |
| `./setup.sh` / `./setup.sh --profile pancake-exact` (default) | `flashnext-iq2_xs-v0224-pancake-exact-hip.json`: `STRATA_ADAPT_SWAPS_AUTO=1`, `STRATA_PROMPT_TAIL=1` `_W=64`, `STRATA_ADAPT_KMISS=2,4`, `--adapt-every 1 --adapt-swaps 32`; exact (output as stock), `STRATA_GR_DOWN_PF` left out (flat) |
| `./setup.sh --profile stock` | the run config exactly as before (plain upstream setup) |

The default acts only where it was measured: HIP, one gfx1100 card, Qwen3.8-Flash-Next IQ2_XS. Every other setup (NVIDIA, other AMD arches, other models or sizes, a layer split, a non-HIP backend) gets exactly the config it got before, silently (checked byte-identical against the previous commit). Where it acts, setup prints `profile pancake-exact (default): ...` with the switches (`--profile stock`, `--profile pancake`). An explicit `--profile pancake-exact|pancake` needs only HIP (another backend keeps stock with one warning). **Why the lossy ECAP stays opt-in:** `--profile pancake` adds `STRATA_VERIFY_ECAP`, which changes the output; its quality and task gates (stages qg/tg) were not rerun on v0.2.24, so it becomes a default only after they pass. A re-run without `--profile` writes the default again (ECAP is taken out again); a re-run with `--profile stock` goes back to stock. The profile is what the preset has beyond the stock preset (one source). Without setup: `python terminal/setup.py --profile stock|pancake-exact|pancake` (the old root-level runner `run-pancake-v0224.sh` was removed). `--no-tuned-flags` / `STRATA_TUNED_FLAGS=0` belong to the server's per-hardware file and are untouched.

**`--profile pancake-iq3` (EXPERIMENTAL, opt-in only, never the default): the EXACT arena recipe.** For the **IQ3_S** pack on one gfx1100 card (HIP, Linux): `./setup.sh --model IQ3_S --profile pancake-iq3`. It writes `flashnext-iq3_s-v0224-pancake-iq3-hip.json`: the exact tier stack (`STRATA_ADAPT_SWAPS_AUTO=1`, `STRATA_PROMPT_TAIL=1` `_W=64`, `STRATA_ADAPT_KMISS=2,4`, `--adapt-every 1 --adapt-swaps 32`) plus the IQ3_S **arena mode**: `STRATA_RAM_KEEP_GIB=2` lets the engine pin the whole 46.9 GiB expert arena in page-locked RAM (the plain stack runs the resident RAM mode: 36.85 GiB in RAM, synchronous swaps) and `STRATA_ADAPT_OVERLAP=1` (valid in arena mode only). **No lossy switch** (owner decision 2026-12-03: before this the profile carried the lossy ECAP pair; that variant is now `--profile pancake-iq3-ecap`, below). **Label: gates passed (token forcing class A, history task gate PASS); experimental until a second pair.** Speed (decode tok/s, fast rows, exact arena + overlap, spec 1123 and T-2047 / T-2054): short 96-109, edit 100-110, 32K 71, 64K 74-76, 64K prefill 3,140, against stock IQ3_S short 82, edit 81, 32K 51.0, 64K 57.7, prefill 2,356 (T-2028); the exact stack alone is about stock. Gates on the IQ3_S pack, history task gate on IQ3_S (300 runs per arm): reference 207/300; ECAP resident 199/300 (-2.7 pts, 95% [-6.3, +1.0], inconclusive); EXACT arena 204/300 (-1.0 pts, [-3.0, +0.7], PASS); arena+ECAP 197/300 (-3.3 pts, [-6.7, -0.0], inconclusive); standard task gate 90/90 for the reference, ECAP resident and the exact arena, 88/90 for arena+ECAP; token forcing gate: all three candidates class A (ECAP +0.027 pt [-0.131, +0.195]; exact arena -0.027 [-0.220, +0.157]; arena+ECAP -0.027 [-0.187, +0.129]; noise 0.011 pt); the exact arena is the candidate that passes the history task gate. **`--profile pancake-iq3-ecap` (EXPERIMENTAL, LOSSY, opt-in only):** the same plus the lossy speculative-window cap (`STRATA_VERIFY_ECAP=0`, `STRATA_VERIFY_ECAP_MIN_ROWS=5`; preset `flashnext-iq3_s-v0224-pancake-iq3-ecap-hip.json`, the arena arm of specs 1121 / 1122, T-2035 / T-2036): edit 177.7 / 182.1 against 83.5 / 83.1 tok/s (+113..119%), short +18..50%, 32K decode +41%, 64K decode +9..42% (T-2054); label **lossy-small, about -3 points on the history task gate (197/300 against 207/300, inconclusive)**; setup prints the lossy warning. The box smoke of the profile script itself (stage `setupiq3`, T-2068) ran once, n=1, with the earlier (ECAP) recipe: the profile as rendered by setup starts under the 58G cap, loads the arena and gives edit 157.4 / 157.7 tok/s against 80.9 / 82.9 for the stack (short row noisy; mixed memory tiers; the first attempt failed through our own packaging error, not the profile). Read the sizes as a range: the box's base drifted between arms. The gate rows follow in the next docs pass (the numbers above are from the gate runs of 2026-12-03, `TEST_LEDGER.md` T-2069 names the decision).

- Requirements: **>= 62 GB RAM** (the box has 63.6 GB) and a **58 GB memory scope**: setup writes the run script so that the server starts under `systemd-run --user --scope -p MemoryMax=58G -p MemorySwapMax=0` (the scope `tools/pancake/capped.sh` makes with `CAP=58G`; its default is 54G). Without `systemd-run` the script refuses to start the arena (`PANCAKE_IQ3_NOCAP=1` overrides) and setup prints the exact command. `python terminal/setup.py --profile pancake-iq3` (exact) is the supported start (the old root-level runner was removed).
- Below 62 GB RAM, or with a low-RAM mode in the config, setup warns and falls back to the plain stack (no arena, no cap). On NVIDIA, another AMD arch, a layer split, another size or Windows, `--profile pancake-iq3` and `--profile pancake-iq3-ecap` warn once and keeps the stock config; the default never selects it.
- Desktop impact: the scope leaves about 5.6 GB of the box's RAM to the OS, and the arena takes the page-locked RAM for the whole run; close memory-heavy programs first. If the arena does not load the log says "resident RAM mode" instead of the arena line and the arm is inert; if the scope is out of memory the engine is killed, not the desktop.
- Undo: `./setup.sh --model IQ3_S --profile stock` rewrites the config and the start script as plain upstream (the arena entries and, for the ecap variant, the ECAP pair are removed).

Exact members add little on top of ECAP (T-1962: edit +3% cold / -6% warm, longdec32k +2.7%) and are optional. Deferral is +8..+13% alone (T-1874) and adds nothing on top of ECAP (T-1927).

## 4. Measured findings (condensed)

**Worked:** ECAP lowered gate (the one large gain); deferral alone; small exact members; MSG_CKPT_TAIL.
**Did not work (tested; the code of the `STRATA_*` names below is on `dev` only, not in this tree; default off, not promoted):**

| item | verdict | rows |
|---|---|---|
| `STRATA_PLE_EARLY` | no gain: short -2.6%, long32k -0.9%; replay prompt time worse | T-1928..T-1931 |
| `STRATA_DF2_RING_F16` (lossy), `STRATA_SPEC_ADAPT`, hybrid MTP prefix 1 | no gain (ring f16 longdec32k -6.2%; SPEC_ADAPT edit -1.7%; prefix edit -3%) | T-1935, T-1936, T-1932, T-1938 |
| `STRATA_PREFILL_RESTORE=2` (restore-2) | MIXED (short +3.2%, long64k -3.9%), dropped | T-1939 |
| `STRATA_KTUNE_TOPK` / `_SCORES` | below the 3% lossy bar / no gain | T-1940, T-1947 |
| CPU kernel variants (iq2xs-sctab, iq2xs-gupair, silu-vexp) | flat inside noise | T-1948, T-1949 |
| `STRATA_CPU_REDUCE_MISS` (X16) | flat on HIP (earlier hung its host test) | T-1952, T-1744 |
| bandit (`STRATA_BANDIT`) | all arms within +-5%, flat (the static TOP=2 is flat too) | T-1964 |
| `STRATA_POOL_STATIC_ROWS`, `STRATA_L3_PF` (dev only) | static rows flat; L3 prefetch flat / negative (64K -5..-8%) | T-1991, T-1992 |
| dual drafter / MTP with a real lookup-12 (dev only, kept by owner decision) | no gain over the stack (edit within +-4%, 64K -1..-3%) | T-1990 |
| MTP drafter on this setup (m974) and dual drafter on the plain base | MTP alone -13% warm edit, no long-decode gain; dual-learn = base (longdec64k +1.6%); dual size prior MUDDY; see T-1990 (tune3) for the repeat on the fixed build | T-1961; earlier MTP +4..+8% long decode, -8% warm edit T-1878 |
| `strata-poly` | left out (CUDA-only, not built for gfx1100) | T-376, T-786, T-787, T-794, T-867 |
| llama.cpp MMQ kernels | left out (upstream removed MMQ in v0.2.16, `3e26b4e15`); EXCEPT the dense path, restored on `dev-v0227` only, default off, build option `-DSTRATA_MMQ=ON` (HIP), lossy; the expert MMQ code stays out | decision of 2026-12-02, T-1942; owner re-decision for the dense path 2026-12-07, T-2297 |

**Measurement rules (AGENTS.md):** paired A/B, never one run; **fast-regime rows only** (cold 32K prefill >= 1780 tok/s); verdict lines are untrusted when a base start was slow; text identity cannot judge exactness on this model (two starts of one build differ in 13..16 of 29 replies, T-1750), so exactness rests on parity ctests and the token-forcing / task gates; base drift up to 15% between sessions; every lossy arm needs a passing gate.

## Model lineup (from upstream Strata v0.2.27)

The Inkling 2 Mini builds below are upstream's lineup (sizes from upstream's model guide, `docs/MODELS.md`); nothing in this block is a pancake measurement.

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

## Performance vs stock Strata (measured)

Moved to the top of this file: section "Numbers per model" (main-line table, Inkling table, development-line table and the list of what is not measured). The v0.2.24 comparison with its raw cells is in section 4b below.


## 4b Compared with stock Strata v0.2.24

Source: bench spec 1080, stage cmp24, box 2026-12-02 (ledger T-2007; tuning screen T-2006). Raw stdout is NOT archived in the repo yet (box results folder `cmp24`); the numbers below are copied from the box run.

Setup: stock = upstream tag `v0.2.24` (tree `aa8263b9`, built as `build-p24s`, prints `strata 0.1.72`); port = this tree (`port/v0224` `ac2797d7d`, `build-p24`). Same box (RX 7900 XT, Ryzen 9 5950X, PCIe 4.0), same preset, decode tok/s, fast-regime starts only, 8 engine starts, single runs. Cells are cold / warm where two numbers are given. The harness verdict was MUDDY (drift above 5% on the small TTFT and prefill items); the text comparison is unusable (even stock against its own repeat differs), so speed, not text, validates the default path.

| arm | short | edit | long3k decode | 32K decode |
|---|---|---|---|---|
| stock v0.2.24 | 110.8 / 114.3 | 89.5 / 143.9 | 52.3 | 70.4 |
| stock v0.2.24, late repeat | 118.6 / 119.3 | 86.4 / 138.9 | 50.2 | 70.6 |
| port, defaults (nothing set) | 117.5 / 111.1 | 87.5 / 143.0 | 54.4 | 72.8 |
| port, exact members | 106.8 / 117.0 | 89.9 / 143.3 | 55.7 | 74.1 |
| port, ECAP lowered gate | 126.5 / 118.9 | 173.3 / 203.8 | 67.1 | 78.3 |
| port, ECAP, late repeat | 124.5 / 129.3 | 164.6 / 191.1 | 64.1 | 79.7 |
| port, full stack (section 3) | 119.6 / 126.4 | 170.3 / 190.2 | 67.0 | 89.4 |

Stock mean against ECAP mean: short cold +9.4%, short warm +6.2%, **edit cold +92.1%, edit warm +39.6%**, long3k decode +28.0%, 32K decode +12.1%; the full stack at 32K +27% (single run). The port with nothing set equals stock within noise (no regression of the default path).

TTFT and prefill (tok/s / ms): warm-edit TTFT 95 ms (stock) against 62 ms (ECAP) (+34.7%); prefill and cold TTFT are unchanged: edit cold prefill 939 (stock) against 955, long3k 1048 against 1060, 32K 2448 against 2443.

## 4c Earlier measurements on Strata v0.2.23 (kept for reference; the base is v0.2.24 now)

Source: bench specs 1010 / 1011, stages cmp1 and cmp2, box 2026-12-02 (ledger T-1982, T-1983; raw stdout not archived). Stock = the v0.2.23 tree (hash `4fb29329`, prints `strata 0.1.70`) against the then `positives` build.

**Table A, cmp1** (lowered ECAP gate, PROMPT_TAIL etc.; lossy):

| arm | short | edit | long3k decode |
|---|---|---|---|
| stock v0.2.23 | 90.9 / 97.5 | 72.6 / 122.7 | 47.5 |
| pancake | 104.8 / 106.0 | 141.2 / 163.4 | 62.3 |
| pancake-late | 110.0 / 103.3 | 138.3 / 166.3 | 55.9 |

**Table B, cmp2** (exact members only, ECAP off):

| arm | short | edit | long3k decode |
|---|---|---|---|
| stock v0.2.23 | 95.8 / 82.6 | 69.8 / 110.3 | 49.9 |
| pancake-exact | 98.9 / 95.7 | 75.5 / 124.7 | 47.4 |
| pancake-exact-late | 97.9 / 99.8 | 77.6 / 127.2 | 48.5 |

Reading: with ECAP edit +95% cold and +33% warm; exact members only edit +8..+15%, long3k flat; prefill unchanged (993 / 994 tok/s). Stock warm edit swings 82..123 between starts. Single runs.

## 4d IQ3_S pack (opt-in, measured 2026-12-02 / 03; not the default)

Source: bench specs 1092, 1121, 1122, 1120, 1123, 1130, 1140, 1150, ledger T-2028 and T-2035 .. T-2058, raw stdout archived in `bench/results/2026-12-03-box/`. Same box (RX 7900 XT, Ryzen 9 5950X, 63.6 GB RAM, ROCm 10.0), this port, per-layer mixed IQ3_S pack of the same model (46.84 GiB of experts, 6,919 GPU slots = 28% of the experts, against 44% for IQ2_XS). Decode tok/s, fast-regime starts, single runs per arm; the harness verdict lines were not used (base drift, slow first starts).

| evidence level | claim | numbers |
|---|---|---|
| measured, single run | IQ3_S is slower than IQ2_XS at equal settings, and the tuned stack barely helps it in the default resident RAM mode | short -25%, edit -13..-20%, 32K -25%, 64K prefill -22.8% against IQ2_XS; the stack adds +3..6% on IQ3_S (T-2028) |
| measured, cause | the adaptive tier is synchronous in the resident mode | adapt wait 6.6-26.6 ms + join 0.6-5.9 ms per 33-72 ms window against 0.3-0.5 ms with the IQ2_XS arena (T-2029) |
| **confirmed, n=2 independent pairs** | arena + overlap (`STRATA_RAM_KEEP_GIB=2`, `STRATA_ADAPT_OVERLAP=1`, 58G scope cap) | edit 177.7 / 182.1 against 83.5 / 83.1 (+113..119%), short +18..50%, 32K decode +41%, 64K decode +9%, 64K prefill +31% (T-2035, T-2036) |
| measured, single run, inflated base mean | fixed swap budgets 8 / 16 in the resident mode | short +25..28%, edit +82..85%, 32K +34..45%; 64K decode does NOT gain (T-2037, T-2044); superseded by the cost guard |
| **confirmed, six pairs, with the ECAP gate** | the **cost guard** `STRATA_ADAPT_COST_GUARD=1` in the resident RAM mode (default off; in this build) | short +19..35%, edit +50..72%, 32K +25..34%, 64K decode up to +34% (iq3ctl 84.1 vs 60.3); on the positives binary +33% short, +70% edit, +34% 32K; proof line 'adaptive tier: budget 8-13, every 1, cost 1.07-1.38 ms/window = 3.9-4.2%' (T-2044, T-2045, T-2050, T-2054, T-2058) |
| measured, one noisy pair | the cost guard WITHOUT the ECAP gate (exact guard vs exact stack, same build) | modest +7% short, +22% edit, +15% 32K, +34% 64K decode; the exact stack arm had slow starts, so read it as +7..34% and not as a result (T-2058) |
| **confirmed, n=4 pairs (2 exact)** | arena + overlap against the exact stack and against the ECAP stack | exact: edit 100-110 vs 44-66, 32K 71 vs 39-47, 64K 74-76 vs 41-56 (T-2047, T-2054) |
| measured, no gain | everything else that was coded and screened on IQ3_S: clean RAM duplicates and spare slots at 1-3 GiB, placement filter (inert), THP, commit threads, CPU pinning, non-temporal and other GPU kernel variants (bit-exact), the write-behind cleaner and the profile prior (not separable from the guard) | flat within noise (T-2045 .. T-2052, T-2054); the PLE page-cache replay is no clear gain (T-2055) |
| measured, no-go | Q4-like repack of the CPU IQ3_S rows (`STRATA_CPU_Q4REPACK`, bit-exact) | engaged on 60% of CPU evaluations but decode slower (short -20..-30%, 32K -27%): a 3.2x PC microbench did not transfer to the box (T-2051) |

What this is NOT: the generated text of the arena arms differs from the stack's; the gates `quality_gate.py` (token forcing, class A) and `task_gate.py` (history task gate, PASS for the exact arena: 204/300 against 207/300) ran on the IQ3_S pack on 2026-12-03, so the EXACT arena recipe is opt-in and experimental until a second pair (`./setup.sh --model IQ3_S --profile pancake-iq3`, section 3; never the default; no lossy switch); the lossy variant is `--profile pancake-iq3-ecap` (about -3 points on the history task gate, inconclusive); the box smoke of the profile ran once, n=1, T-2068). It needs a 58G scope cap (the default cap is 54G), 62+ GB of RAM (about 5.6 GB are left for the OS on the box) and free 2 MiB-block RAM (a fragmented box loads slowly). Our own quality measurement of the pack does not exist; the author card lists KLD 0.144 for the IQ3_S pack against 0.117 for the IQ2_XS pack (author numbers, lower is better). The cost guard (`STRATA_ADAPT_COST_GUARD`, `STRATA_ADAPT_COST_SHARE`, `STRATA_SWAP_BUDGET_FIX`) is in this build, default off (box build and full ctest 419 of 422, T-2057); the other resident-mode leads (clean duplicates, placement, spare slots, cleaner) were tested without gain and are not in this build (they stay on local dev branches).

## 4e Roadmap (pointers only; no claims: status and numbers live in MOD_PLAN.md and TEST_LEDGER.md)

Programs scheduled on the box as of 2026-12-03 (MOD_PLAN.md 'PROGRAMS AND SCHEDULE'): the IQ3_S async-in-arena confirmation and the IQ2_XS flag screen; the hipBLASLt tuning-table program (first measurement: what the table is worth over the library's own heuristic; MOD_PLAN.md 'hipBLASLt TABLE PROGRAM'); the Inkling 2 Mini program (stock baseline first, then new technologies; MOD_PLAN.md 'INKLING PROGRAM'); the Q2_0 program (baseline, flag triage, gates; MOD_PLAN.md 'Q2_0 PROGRAM'). Ideas not yet coded are listed with their switch names and evidence level in LEADS.md Part AE. Round-2 research and code for Inkling and Q2_0 sits on separate dev-based branches (MOD_PLAN.md); the hipBLASLt table, health-report and startup-autotune code is on dev and default off. Nothing in this paragraph is a result. State of 2026-12-04: the Inkling and Q2_0 programs and the first transfer stages have box results (TEST_LEDGER.md T-2110 .. T-2139); their status, the candidates that still need gates and the owner decisions are in MOD_PLAN.md 'STATUS 2026-12-04 MORNING'; new leads are LEADS.md Part AF. No candidate is promoted.

## 5. Validation status of this build

- **Port of the positives line to Strata v0.2.24 (this tree).** Box (RX 7900 XT, ROCm 10.0): HIP gfx1100 build OK, 2.5 min, 0 failed targets (T-2003); `ctest` 418 of 421 (T-2004). The three failures: `native_grouped_parity` (known, T-1185) and `ple_parity` (known, environment): both also fail on the previous line; `batch_rows_parity` (**upstream failure**: 'sync: unspecified launch failure', a GPU launch failure; it fails identically on this port (two runs) and on the old v0.2.23-era dev build (T-2005), and the control on STOCK upstream v0.2.24 (box 2026-12-02 19:46, stage p24sctl, T-2025) fails the same three tests in two runs, so it is not a regression of the port; the previous positives build passed it).
- Comparison with stock v0.2.24 (section 4b, T-2007) and the tuned stack (T-2006) were run on this port. NOT re-run on v0.2.24: the ECAP quality and task gates (they passed on build `1d6c0aeec`, T-1889 / T-1896; rerun is LEADS AC29) and the 5-rep final with gates (pending).
- Setup default (T-2026, DECISION/CHANGE row, no box run): `./setup.sh` writes the pancake-exact profile on HIP / gfx1100 / Flash-Next IQ2_XS; unit tests and a byte-identical comparison of every other setup only. Its box smoke stage (the default against stock, short and edit, with the root-level v0.2.24 runner since removed) is queued.
- ROCm 10.2 (v0.2.24 port, ledger T-2031 .. T-2034, T-2002; not the default, ROCm 10.0 stays): it builds and runs, and with a RETUNED hipBLASLt table it equals 10.0 on prefill within about 1% (64K 2573 against 2544 tok/s, 100K 3038 against 3018) with unchanged decode; without a table prefill is -23% (1950) and the repo's shipped nightly table is no better; the retune takes 205 s on the box. One numerics difference exists on 10.2 only: `hip_prefill_gr_write_norm_parity` differs at odd leading dimensions (production strides are aligned and identical). Single runs.
- IQ3_S cost guard build (2026-12-03): box build of the positives line with the guard rc 0 (55 s); full `ctest` 419 of 422, the same three failures (`native_grouped_parity`, `ple_parity`, `batch_rows_parity`; T-2057).
- Previous line (v0.2.23 `positives` b22caf3a4): build rc=0 and `ctest` 402 of 404 (T-1973), same two known failures.
- Architecture review 2026-12-02 (T-1984 analysis, T-1986 bandwidth kit, T-1987 decode census, T-2008 per-round split): edit is at its CPU-free bound; the old "33 GB/s CPU bound" was the Ryzen 7 5700G, the 5950X measures 48.0 GB/s DRAM read (94% of 51.2) and PCIe 28.4 GB/s; the GPU is busy about 52% of the decode wall; 69% of a verify round is the GPU path.
- Never run on a GPU on this base: the switches marked "not measured"; loop guard and grammar beyond host tests.

## 6. Build, run, test

```sh
cmake -S . -B build-hip -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSTRATA_BUILD_TESTS=ON
cmake --build build-hip --target strata strata_tests -j2
ctest --test-dir build-hip -L cpu --output-on-failure      # also -L gpu (card alone), -L model; python tests: python -m pytest -q tools/pancake/test_<name>.py
```

CUDA: `-DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86-real` (never HIP and CUDA in one build). Start: `./setup.sh` (or `python terminal/setup.py ...`, or `strata launch`; see the Install section), which renders the preset for your machine (`STRATA_DATA`, `MODELS` set the paths). Full suite: `ctest --test-dir build-hip --output-on-failure --timeout 60 -E '^(ple_parity|platform_memory_test)$'`.

## 7. Install and run (from upstream)

Kept from the upstream front page (Strata v0.2.29; installers `Strata-0.2.29-windows-x64-setup.exe`, `Strata-0.2.29-linux-x86_64.AppImage`, `Strata-0.2.28-macos-arm64.dmg`). It describes upstream's release binaries, not the pancake build; the pancake build is built from source (section 6).

- **Desktop app:** [download Strata for Windows, Linux or Mac](https://github.com/Niko1221/Strata/releases/latest), install, choose a model, chat. On first start the app downloads the engine for your graphics card. [Installer help](docs/INSTALL.md#the-app).
- **Terminal app:** install, then run `strata launch` (follow the prompts to download and start a model); `strata connect` shows setup for Claude Code, Codex CLI, OpenCode, Hermes Agent, OpenClaw and others (OpenAI- and Anthropic-compatible APIs). [Terminal guide](docs/TERMINAL_LAUNCH.md).

```sh
# Linux / Mac
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
# Windows PowerShell (open a new terminal afterwards)
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

- **Hardware:** NVIDIA GeForce RTX 20 / 30 / 40 / 50 ([setup](docs/INSTALL.md#what-you-need)); AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700 ([setup](docs/AMD_HIP.md)); RX 6800 / 6900 experimental ([setup](docs/AMD_HIP.md#rdna2-gfx1030)); Intel Arc on Linux ([setup](docs/INTEL_ARC.md)); Apple Silicon M1+ ([setup](docs/MAC.md)); AMD Strix Halo ([setup](docs/STRIX_HALO.md)); NVIDIA DGX Spark on Linux ([setup](docs/DGX_SPARK_LINUX.md)).
- **Models in v0.2.24:** Qwen3.8-Flash-Next, Tencent Hy4-Flash, Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B, Inkling 2 Mini; upstream recommends ISTA-DASLab packs first, then Unsloth ([model guide](docs/MODELS.md)). The pancake numbers are per model in section "Numbers per model" near the top (Flash-Next IQ2_XS, IQ3_S, Q2_0; Inkling 2 Mini; development-line models).
- **Models and guides:** [choose a model for your computer](docs/MODELS.md#pick-by-memory) · [build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [full install guide](docs/INSTALL.md) · [all guides](docs) · [troubleshooting](docs/TROUBLESHOOTING.md) · [benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [how it works](docs/HOW_IT_WORKS.md) · [contribute](.github/CONTRIBUTING.md).
- **Upstream support:** [Strata on GitHub Sponsors](https://github.com/sponsors/Niko1221), [Buy Me a Coffee](https://buymeacoffee.com/strataengine); supporters: [SUPPORTERS.md](SUPPORTERS.md). Sponsorships or collaborations with upstream: niko.veit@outlook.com. Translations of the upstream front page: `docs/lang/README.*.md`.
- **Licence:** MIT, like upstream ([LICENSE](LICENSE)). [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md). For AI tools: [AGENTS.md](AGENTS.md) (technical reference), [docs/AI_SETUP.md](docs/AI_SETUP.md).

## 8. Credits

Licence: MIT, like upstream (`LICENSE`). Credits cover code or ideas in this build or measured here; author numbers per lead are in LEADS.md. Items marked dev-only are credited for ideas measured or coded on `dev`; their code is not in this tree.

**Outside sources (this build)**

| who | what | licence / form |
|---|---|---|
| **Niko1221** and the Strata contributors | engine, terminal, app (base v0.2.24); upstream files credit their own contributors (e.g. `amd_community.hpp`: Keoian #4855, elightcap #3343, schmittcn #3924, Vop3p #3073) | MIT |
| llama.cpp / ggml | fetched at build as upstream pins it | MIT |
| **nicejunjie** (Junjie Li, Strata-rdna3) | design of `COMBINE_CPU` (`2745ea818`), `WAIT_FUSE` (`297243a5e`), `ROUTE_PUBLISH` (`50ec2ade3`), `PCIE_OFF` (`89da64b93`), `RDNA_MMVQ_WAVE`; re-applied by hand | MIT as a fork of MIT Strata; the fork's licence file not re-checked |
| **jmnargi** (Strata-V100; PR 3545) | expert cap behind `STRATA_VERIFY_ECAP` (`24894e676b`, `7c5041c358`, `376355453f`) | MIT; per-draft-row CPU-missed form and lowered gate are ours |
| **lask3802** (PR #2689), KTransformers; **sangharshadhyeta** (HotRod, `fd41f7174`) | ideas of `DEFER_CPU`; `PROMPT_TAIL` | ideas, written fresh |
| **Xananthium** (Strata-Concurrent, `f86b18302c`; via **havok2-htwo** `88f62d4cf5`) | `STRATA_MSG_CKPT_TAIL`; `STRATA_GR_DOWN_PF` | MIT |
| **liedwardtw** (`74fd8f4b00`, `8d05f651cc`); **ILG2021** (`3f2818332f`); **KhaledElzarw** (`b81206d6b9`) | ideas of `CACHE_STATS`, `SNAPSHOT_PIN`; `Q36_REQUANT_DOWN`; the draft vocabulary and builder | MIT (liedwardtw: no code copied) |
| **android-imdad** (`caa9b00115`) | `STRATA_DQ_FAST` dequant stores | licence not recorded in this tree |
| **Project Maya** (mw00, Peasant Smith and contributors; PR #613) | loop guard, thinking-budget grace (`notices/PROJECT-MAYA-MIT.txt`) | MIT |
| **jesdga95** (basalt, `edd09ff3f`, `011e13d72`) | grammar path of `terminal/serve/grammar.py`, `PleReader` re-open fix | MIT |
| **kllmagn** (`e3056ec81b`), **aktalascloud** (PR #5530, `d2fb1b9e4c`), upstream PR #5273 | KV-stream miss bound, `ConversationCache::put` transaction, KVA early-exit fix | as submitted to MIT Strata |
| **bramvanoploo** (strata-performance-setup) | the list of host settings read for `host_tune.sh` | MIT; no code copied |
| **miskahm** (upstream `7984688e3`) | the gfx1100 hipBLASLt table the preset uses | upstream |
| jdominick05/caminus | ideas read only, nothing copied or built | AGPL-3.0-or-later |

Left out: FastStrata / strata-poly, llama.cpp MMQ except the dense path restored default-off on `dev-v0227` (section 4). Credits for code only on `dev` (HotRod, tka3220, QuinnData, TwoAnts, hipfire/warpfront Apache-2.0 and others): LEADS.md Part X.

**Original to this fork (pancake-strata, rocktboy1982; some commits under the owner's local identity `iancu`; Claude as co-author, trailer `Co-Authored-By: Claude`)**

- ECAP per-draft-row adaptation (CPU-missed experts only), the lowered gate and its method: token-forcing quality gate then task gate (`quality_gate.py`, `task_gate.py`).
- Measurement harness and rules: `abtest.py`, `spec_lint.py`, `replay_turns.py`, fast-regime judging, shared engine start, `flag_diag`, `host_tune.sh`, `pcie_link.py`, `os_tune.sh`, `proof_check.py`.
- Adaptive tier: `ADAPT_SWAPS_AUTO`, `ADAPT_KMISS`, `PROMPT_TAIL`, `ADAPT_PERSIST`, `IDLE_ADAPT_DRAIN`, `REQ_TIMELINE`.
- On `dev`, not in this build: dual drafter launcher and route rule, context-length gates (`ctx_gate.hpp`), the window-split instrument (`STRATA_WINDOW_SPLIT`, `window_split.py`), the bandwidth kit and the decode census analyzers, the ROCm 10.2 A/B kit.
- Settings register and docs tooling, the three-document system and `plan.html`, test fixes, consolidation tooling (`positives_check.py`, `dev_merge.py`, `branch_cleanup.py`, `drafter_probe.py`), status page, tuned-flags loader, per-turn log.

**Model and pack sources used for the tests:** ISTA-DASLab Qwen3.8-Flash-Next GSQ-RCO IQ2_XS GGUF packs (the provider upstream's README recommends first), with upstream's MTP drafter weights.

