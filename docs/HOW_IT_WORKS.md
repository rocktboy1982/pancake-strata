# How does Strata work?

Models like Qwen3.8-Flash-Next normally run on servers with hundreds of gigabytes of graphics memory. Your graphics
card has 12-24 GB. Strata makes it fit by **sharing the work across your whole PC** - the same idea as a kitchen, where
the things you use all the time stay on the counter and the rest waits in the pantry. Back to the
[README](../README.md#how-does-it-work).

## Who does what

<p align="center"><img src="media/how-it-works.svg" width="860" alt="The model's 24,576 experts: the busiest on the graphics card, all of them in RAM, a lookup table on the SSD"></p>

- **The model is a team of 24,576 small specialists ("experts"),** and each word it writes needs only 10 of them.
  So it doesn't have to have all of them on the graphics card at once.
- **Your graphics card** does the part of the work needed for every word, and keeps the few thousand experts that
  are asked most often. It keeps learning which ones those are while you use it.
- **Your RAM** holds every expert. When a word needs one the card doesn't have, **your processor** works on it -
  at the same time as the graphics card, so neither waits for the other.
- **Your SSD** holds a big lookup table; the model only reads a few small rows of it per word.

The same in technical terms:

- **GPU (VRAM):** attention and DeltaNet mixers, the gated-residual weights, routers, shared experts, output head, the
  MTP draft layer, the KV cache (from 64K: only its most-read part, the rest streams from RAM), and an **expert
  cache** that fills the rest of VRAM with the most-used experts (it adapts to the conversation while you chat).
  More VRAM matters more than a faster GPU: every extra GB holds ~700 more experts, and every expert on the GPU is one
  the CPU does not have to compute.
- **RAM:** all 24,576 experts, pinned. The CPU computes the experts that are not on the GPU **in place**, at the same
  time as the GPU works on the cached ones (AVX-512 / AVX2 kernels, ggml's for the i-quants). On a PC with little RAM
  and a big card, the [low-RAM mode](MODELS.md#a-big-graphics-card-and-little-ram) keeps in RAM only what the GPU does
  not hold.
- **SSD:** the 28.8 GB n-gram table, read a few rows per token through the OS cache.

This works the same on NVIDIA (CUDA) and AMD (HIP) cards: the same engine, compiled for each.

## Guess, then check

<p align="center"><img src="media/guess-and-check.svg" width="860" alt="A small helper guesses the next words; the big model checks them all at once and keeps the right ones"></p>

- **Guess, then check.** A small, fast helper built into the model guesses the next few words, and the big model
  checks all the guesses in one go. It keeps the ones it agrees with and writes the next word itself - so one step
  often produces several words. The helper only guesses - the big model decides every word - so you get the same
  quality answer, 1.6-1.8x sooner.
- In technical terms: the model's own MTP layer drafts up to 3 tokens; one pass over all 48 layers checks them, 2.4-3.2
  tokens per pass on average. When the reply repeats the context (code edits, quoted text), **prompt lookup** drafts
  up to 5 tokens from the earlier copy, but only where its measured acceptance and cost say it pays: code edits 6-11%
  faster, other text unchanged. The drafts are checked like the MTP's, so the output is the same.

## Reading long texts

**Long texts are read in big pieces** (up to 8,192 tokens - pieces of words - at a time), which is why a long
document or code base is read at over 1,000 tokens per second. The experts of the next layer stream to the GPU over
PCIe while the current layer's attention runs. After the first message, Strata keeps the conversation and reads only
what is new, so follow-ups start in seconds.

## More

The [details](DETAILS.md#how-it-works) explain every part and its numbers, and the
[paper](paper/Strata-Paper.pdf) tells the whole story, with the measurements behind it.

## Credits

- Model: [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by the Qwen team; compressed versions by
  [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF);
  [Swift 1.5](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF) by UkisAI; the experimental
  [UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) by Unsloth (its support follows
  [eddoursul/Strata](https://github.com/eddoursul/Strata)). Their licenses apply to the model files.
- Built with parts of [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT). Ideas from
  [Splash](https://github.com/incoai/splash), [ninfer](https://github.com/Neroued/ninfer) and
  [HyperQwen](https://github.com/syv-ai/HyperQwen). More in the [details](DETAILS.md#credits-and-licenses).
- Foresight ring (`STRATA_FS_RING`, off by default): copying a layer's predicted experts while the link is idle follows
  Apex ([arXiv 2610.23006](https://arxiv.org/abs/2610.23006)) and Speculating Experts
  ([arXiv 2603.19289](https://arxiv.org/abs/2603.19289)); holding copies back when too few are used follows
  [radiance](https://codeberg.org/StillDeadcode/radiance) (Apache-2.0). Ideas only, no code was copied.
- The AMD (HIP) backend: [AMD_HIP.md](AMD_HIP.md) names the contributors and the machines it was validated on.
- `STRATA_HIP_LEVELS`, `STRATA_GDN_PP=3` and `STRATA_SELECT_PICK` (AMD, off by default): the independent programs of a window side by side,
  the prompt's GDN recurrence in one program and the block selection with an error bound are by
  [6Xkljk8Vj7Tk1k4](https://github.com/6Xkljk8Vj7Tk1k4/Strata), commits f6e1f23dd, 877522f35 and 08c5a6abc (MIT).
- Q4_K output projection on the gfx11 F16 expert kernel: the gating follows
  [android-imdad/Carnelian](https://github.com/android-imdad/Carnelian) (commit `3f5d75803`) by Imdad Ismail.
- `STRATA_VERIFY_ECAP` (off by default, changes the output): the idea is from upstream PR #3545 and
  [jmnargi/Strata-V100](https://github.com/jmnargi/Strata-V100).
- `STRATA_XTX_Q4_PF`, a prompt's experts on the matrix cores of the RX 7900 XTX and RX 7900 XT: from
  [6Xkljk8Vj7Tk1k4/Strata](https://github.com/6Xkljk8Vj7Tk1k4/Strata) (commit `752237e19`, MIT).
- `STRATA_PA_PAIRS` (off by default, changes the output): the prompt attention for two queries at a time is by
  [6Xkljk8Vj7Tk1k4](https://github.com/6Xkljk8Vj7Tk1k4/Strata), commit 0ee261839 (MIT).
- `STRATA_GR_DOWN_HIP` and `STRATA_GR_UP_HIP` (AMD gfx11, off by default): the Q8_0 hyper-connection kernels are by
  [AlligatorDan](https://github.com/AlligatorDan/Strata-7900XTX) (Patrick), commit b0c441354 (MIT).
- `STRATA_GDN_FUSE_GFX11` (AMD gfx11, off by default, changes the output): the chunked recurrence on FP16 convolution rows is by
  [AlligatorDan](https://github.com/AlligatorDan/Strata-7900XTX) (Patrick).
- `STRATA_BOUNDARY_SUPERSEDE` (off by default) extends the cache rule of upstream pull request #7037 by
  [mnott](https://github.com/mnott).
- The bit-exact fixes of the fused expert kernel and the CPU quantizers are from upstream pull request #12694 by
  [likemusic](https://github.com/likemusic) (Valery Ivashchanka).
- `STRATA_DF2_GEMM_WMMA` (AMD gfx11, off by default, changes the output): the DFlash2 drafter's matrix-core GEMM is by
  [AlligatorDan](https://github.com/AlligatorDan/Strata-7900XTX) (Patrick), commits ec5ae7951 and dd0b97614 (MIT).
- Coupled sampling of the DFlash2 drafts (`STRATA_DF2_COUPLED`, `STRATA_DF2_COUPLED_MIN_P`; off by default) is adapted from
  [AlligatorDan](https://github.com/AlligatorDan/Strata-7900XTX) (Patrick), commits 7f141d17a and e9eb8256f (MIT).
- The loop guard of the server (`STRATA_LOOP_GUARD`, `STRATA_LOOP_GUARD_COLLAPSE_MAX`, `STRATA_PROMPT_MEMO`; off by default,
  changes the output when a reply loops) is ported from [Project Maya](https://github.com/mw00/project-maya), v1.1.56, commit
  7bf15ac (MIT, Peasant Smith and the Project Maya contributors); licence text: `notices/PROJECT-MAYA-MIT.txt`.
- The joined decode and draft launches for AMD RDNA3 (`STRATA_XTX_FUSE`, `STRATA_GUMBEL_FAST`) are ported from
  [routhjim/Strata](https://github.com/routhjim/Strata), branch `xtx-qwen4` (MIT).
- `STRATA_MTP_LOOKUP_SKIP`, no MTP draft before a prompt-lookup window: the idea is from
  [ExLlamaV3](https://github.com/turboderp-org/exllamav3/pull/856) (MIT), no code taken.
- `STRATA_SH_Q8_REUSE` on HIP: from [Alon-W/Strata](https://github.com/Alon-W/Strata) (commit `6a705feba`, MIT).
- Saving a checkpoint where a prompt leaves a kept conversation (`STRATA_FORK_CKPT`) follows
  [vLLM](https://github.com/vllm-project/vllm) and [SGLang](https://github.com/sgl-project/sglang) (both Apache-2.0). No
  code was taken.
- `STRATA_MMVF_ROWS_EXACT`, kernels of the window's own size for verify windows of 5, 6 and 16 tokens: the idea is from
  [ExLlamaV3](https://github.com/turboderp-org/exllamav3/pull/834) (MIT), no code taken.
- The opt-in read-ahead of the next layer on AMD cards (`STRATA_L2_PF`,
  [AMD_HIP.md](AMD_HIP.md#opt-in-read-ahead-of-the-next-layer-strata_l2_pf)) follows the MALL read-ahead of
  [Gufo](https://github.com/gufo-org/gufo) (MIT, Copyright (c) 2026 gufo contributors); the code is Strata's own.
- `STRATA_SUFFIX_KEEP`, a prompt-lookup index kept across requests: the idea is from [QEngine](https://github.com/bpx03/QEngine) (MIT) and
  [Kinetic](https://github.com/Veloresearch/kinetic) (Apache-2.0), no code taken.
- Locking the experts' memory before it is registered with an AMD GPU (`STRATA_ARENA_LOCK_FIRST`), and the finding that the kernel moving
  registered memory pauses the GPU, come from [LMCache](https://github.com/LMCache/LMCache/pull/5710) (Apache-2.0). No code was taken.
- `STRATA_PCIE_RECALIB`, the CPU / PCIe share measured again when the CPU gets slower: the idea is from
  [Kinetic](https://github.com/Veloresearch/kinetic) (Apache-2.0), no code taken.
- The opt-in count of the whole card's free VRAM on Linux (`STRATA_VRAM_FREE=device`, `STRATA_VRAM_LIMIT_MIB`) is from
  [carrotciallo/strata-gfx1100](https://github.com/carrotciallo/strata-gfx1100) (commit `2e4feca98`, MIT).
- The opt-in `STRATA_WARM_JOIN=1`, which joins the engine's library warm-up thread before `main()` returns (a hang at exit), follows
  [android-imdad/Carnelian](https://github.com/android-imdad/Carnelian) (commit `5bdd64306`, MIT).
- The packed CPU rows of `STRATA_IQ256_GEMM` (`engine/src/kernels/cpu/iq_avx2_gemm.inl`) follow the idea of the repacked matrix products in
  [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) (MIT); the code and the layout are Strata's own.
- `STRATA_GDN_REC_XOR` (AMD, off by default): the row-group sum of the prompt's GDN recurrence by XOR shuffles is from
  [Alon-W/Strata](https://github.com/Alon-W/Strata) (commit `f27fbe690`, MIT).
- `STRATA_WMMA_SMALL_T` (AMD, off by default): that prompt products of 9 to 14 tokens are worth a kernel of their own is an observation of
  [llama.cpp PR 34229](https://github.com/ggml-org/llama.cpp/pull/34229) (MIT). No code was taken; the kernel is Strata's.
- `STRATA_PF_CVEC_FUSE_TOK` (off by default): the control vector inside the one-program hyper-connection write is from
  [Alon-W/Strata](https://github.com/Alon-W/Strata) (commit `8d9635474`, MIT).
- Options carried over from pancake's older branches, all off by default. Code of others, MIT unless stated:
  - `STRATA_ROUTE_PRIOR_PROTECT`: [mandoof1/Strata](https://github.com/mandoof1/Strata), commit 3e0489e118. `STRATA_ROUTE_PRIOR_KEEP_P` and
    `STRATA_ROUTE_PRIOR_SCOPE`: [zsariboga/Strata](https://github.com/zsariboga/Strata), commit 8d7042ad97.
  - `STRATA_PREFILL_STANDIN` and the estimate of `STRATA_STANDIN_LEARN`:
    [sangharshadhyeta/Strata-HotRod](https://github.com/sangharshadhyeta/Strata-HotRod), commits 4e0b5d18dd and 7cf5e8d715.
  - `STRATA_CAPTURE_BEAT`: [0FL01/Strata](https://github.com/0FL01/Strata), commit d3a7502d. `STRATA_CLASS_POLICY`:
    [TwoAnts/Strata](https://github.com/TwoAnts/Strata), commit ab6e6edfe8. `STRATA_SESSION_STREAMED` and `STRATA_SESSION_TWO_PASS`:
    [ElXreno/Strata](https://github.com/ElXreno/Strata), commits 9c18aed118, e7d05ec08, 7efef35d0d and c56e9138e.
  - `STRATA_Q4_GU_RPW`, `STRATA_Q4_SWIGLU_NOH` and `STRATA_Q4_GU_IQ4XS`: MoFaye, upstream PR #8603.
  - `STRATA_Q5K_HEAD` and `STRATA_MTP_PROXY`: [basalt](https://github.com/jesdga95/basalt), commit a9468e5c, Copyright (c) 2026 Jesus Gulfo;
    licence text: `notices/BASALT-MIT.txt`.
  - The table of `STRATA_MMVQ_WAVE_ROWS`: [phoenixclyde/Strata](https://github.com/phoenixclyde/Strata), commit 5a76830ebd.
  - `STRATA_REFILL_OVERLAP`, `STRATA_REFILL_TRANCHES`, `STRATA_REFILL_HEAD` and `STRATA_REFILL_HEAD_MIN`:
    [nicejunjie/Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3) (Junjie Li), commits 866c154465, 29ab49484c and 5077ba8861.
  - `STRATA_REFILL_SDMA` and `STRATA_REFILL_SDMA_ENGINE` (`sdma_copy.hpp`): the same fork, commit 6d1baae137.
  - `STRATA_CPU_IQ_EXACT1_DOWN` and `STRATA_CPU_IQ_EXACT1_TYPES`: Skyrion9, upstream PR #10568, commits 7e7554095b and 9c1088a9fb.
  - `STRATA_TUNE`, `STRATA_CONV_ROUTE` and `STRATA_THINKING_POLICY`: rwkeyes, upstream PRs #5516 and #5512.
  - `STRATA_CONTEXT_DEDUP`: ContextPilot (University of Edinburgh), commit b4c80327, Apache-2.0; licence text:
    `notices/CONTEXTPILOT-APACHE-2.0.txt`.
  - `STRATA_DENSE_MMQ` (only with `-DSTRATA_MMQ=ON`): the MMQ kernels of [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp), commit
    3cf03257f2, Copyright (c) 2023-2026 The ggml authors, unchanged in `engine/third_party/strata-ggml/ggml/src/ggml-cuda`; licence text:
    `engine/third_party/strata-ggml/LICENSE`. The code that calls them (`moe_mmq.cu`, `ggml_cuda_host.cu`) is from Strata v0.2.15.
- Sources named in pancake's feature list ([bench/pancake/README.md](../bench/pancake/README.md)):
  - `STRATA_GDN_AB_HIP`: [AlligatorDan](https://github.com/AlligatorDan/Strata-7900XTX), commit b0c441354 (MIT).
  - `--grammar on`: written for Strata; the request format and the server side follow [basalt](https://github.com/jesdga95/basalt),
    commits d64768699, 02e1006fe and 011e13d72 (`notices/BASALT-MIT.txt`).
  - `STRATA_PROMPT_TAIL`: the idea is from [Strata-HotRod](https://github.com/sangharshadhyeta/Strata-HotRod), commit fd41f7174 (MIT),
    written fresh. `STRATA_ADAPT_SWAPS_AUTO`: the idea is from Pie (UC Berkeley).
  - `STRATA_Q36_EXPERTS_USED`: serboox/strata, commits f8fb28ca1f08 and 0f040ef5e8c8. `STRATA_Q36_SPEC_SAMPLE`: the storm-ace fork,
    commit f74984a171.
  - `STRATA_Q36_REQUANT_DOWN`: the idea is from ILG2021, commit 3f2818332f. `STRATA_INK_Q8_TRUNK`: upstream's Strix Halo kernels;
    the idea is from pengin0503, commit 87e51ded2. `STRATA_TOOL_STEP_SPLIT`: the idea and first form are from DevDock-AI/Speedy. `STRATA_TRAILING_REMINDER`: adapted from Ben1078/Strata, commit 8b90ab8077 (MIT).
- Fixes carried over from pancake's older branches, each from a fork of Strata:
  - The token of a logits row that is all NaN, and the lower bound of `--hybrid-rows`, in `strata-q36`:
    [DamirLukina88/Strata](https://github.com/DamirLukina88/Strata), commit d5ba8b3333.
  - Freeing the verify graphs of more than 8 rows when VRAM runs out (8-row builds):
    [ElXreno/Strata](https://github.com/ElXreno/Strata), commit 20e3ea4b79.
  - The sum of squares of the prompt's hyper-connection write where the row is not aligned, and the explicit `fmaf` in the MoE combine:
    [bsorensen110/Strata](https://github.com/bsorensen110/Strata), commits c0d54e3aa3 and ce16a1c5f2.
  - The idle unload's thread ends at shutdown: [chynggi/Strata](https://github.com/chynggi/Strata), commit b72271d574.
  - The stage counters of pipelined windows on a layer split: [svgop/Strata](https://github.com/svgop/Strata), commit c45eeb2a17.
  - The pipelined prompt read on a layer split, which allocated and unpinned memory under windows in flight:
    [rpcribari/Strata](https://github.com/rpcribari/Strata), commit 7293b8590d.
- Ideas only in the same set, no code taken: `STRATA_TIER_MISS_BUDGET` from HOBBIT ([arXiv 2411.01433](https://arxiv.org/abs/2411.01433)),
  `STRATA_XATTN` from [arXiv 2503.16428](https://arxiv.org/abs/2503.16428), `STRATA_IQ_LUT_DUP` from FLUTE
  ([arXiv 2407.10960](https://arxiv.org/abs/2407.10960)), `STRATA_PARK_TTL_S` from Continuum
  ([arXiv 2511.02230](https://arxiv.org/abs/2511.02230)), `STRATA_ASYNC_COMPACT` from Slipstream, `STRATA_TOOL_SNIP` from ContextSniper,
  `STRATA_CPU_UNROLL_HINTS` from qwertie/Strataq, `STRATA_DF2_SELQ_REUSE` and `STRATA_DF2_TOPK_REG` from bsorensen110/Strata,
  `STRATA_HIP_GLOBAL_WEIGHTS` from Lamina, `STRATA_PSI_PARK_PCT` from Speedy C4, `STRATA_SNAP_STATE_F16_DISK` from radiance,
  `STRATA_PREFILL_TYPING` from Strata-HotRod and `STRATA_INK_DSPARK` from liedwardtw.

## License

Strata is open source under the [MIT License](../LICENSE). A few parts carry their own licenses: `engine/third_party/ggml`
and `engine/third_party/strata-ggml` (MIT, llama.cpp / ggml), the web app's font (SIL Open Font License 1.1) and the experimental speed projection's
vector in `terminal/data/experimental-speed-projection` (Qwen Community License 1.0, from the model's activations). The
models are not part of this repository; each model's own license applies to its files.
