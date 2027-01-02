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
  [AlligatorDan](https://github.com/AlligatorDan/Strata-7900XTX) (Patrick), commit b0c441354 (MIT).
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
    [sangharshadhyeta/Strata-HotRod](https://github.com/sangharshadhyeta/Strata-HotRod), commits 4e0b5d18dd and 7cf5e8d715,
    Copyright (c) 2026 Sangharsh Adhyeta and Strata-HotRod contributors.
  - `STRATA_CAPTURE_BEAT`: [0FL01/Strata](https://github.com/0FL01/Strata), commit d3a7502d. `STRATA_CLASS_POLICY`:
    [TwoAnts/Strata](https://github.com/TwoAnts/Strata), commit ab6e6edfe8. `STRATA_SESSION_STREAMED` and `STRATA_SESSION_TWO_PASS`:
    written anew after [ElXreno/Strata](https://github.com/ElXreno/Strata), commits 9c18aed118 (by pspranger-throw) and 7efef35d0d (by ElXreno).
  - `STRATA_Q36_FA`, `STRATA_Q36_FA_FAST`, `STRATA_Q36_FA_HEAVY_FIRST` and `STRATA_Q36_ATT_GROUPED`: copied and adapted from
    [storm-ace/Strata](https://github.com/storm-ace/Strata), commits e4fc07ee57, f74984a171 and 161309c707. The flash-attention kernel is
    storm-ace's work.
  - `STRATA_SELECT_WMMA_F16`: moro-mugi's kernel, adapted from [moro-mugi/Strata](https://github.com/moro-mugi/Strata), commit a5a971236f
    (upstream PR #8433).
  - `-DSTRATA_HIP_DPP_SHFL=ON`: the two shuffle functions are by [nicejunjie](https://github.com/nicejunjie/Strata) (Junjie Li), commit 89da64b939.
  - `-DSTRATA_CPU_GRID_GPR=ON`: the helper is from [qwertie/Strataq](https://github.com/qwertie/Strataq), commit b5060a89f5.
  - `STRATA_DF2_TOPK_REG`: adapted from [bsorensen110/Strata](https://github.com/bsorensen110/Strata), commit 13989903e8.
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
  - `--grammar on`: the automaton was written for Strata. The guard around it, the redraw of a row (`resample_row`), the request format and the
    server side are adapted from [basalt](https://github.com/jesdga95/basalt), commits d64768699, 02e1006fe, 011e13d72 and c7813a6c3 (MIT,
    `notices/BASALT-MIT.txt`).
  - `STRATA_PROMPT_TAIL`: the idea is from [Strata-HotRod](https://github.com/sangharshadhyeta/Strata-HotRod), commit fd41f7174 (MIT),
    written fresh. `STRATA_ADAPT_SWAPS_AUTO`: the idea is from Pie (UC Berkeley).
  - `STRATA_Q36_EXPERTS_USED`: ported from serboox/strata, commits f8fb28ca1f08 and 0f040ef5e8c8; licence not verified, the repository and both
    commits are gone from GitHub. `STRATA_Q36_SPEC_SAMPLE`: copied and adapted from storm-ace/Strata, commit f74984a171 (MIT).
  - `STRATA_Q36_REQUANT_DOWN`: the idea is from ILG2021, commit 3f2818332f. `STRATA_INK_Q8_TRUNK`: upstream's Strix Halo kernels;
    the idea is from pengin0503, commit 87e51ded2. `STRATA_TOOL_STEP_SPLIT`: the idea and first form are from DevDock-AI/Speedy. `STRATA_TRAILING_REMINDER`: adapted from Ben1078/Strata, commit 8b90ab8077 (MIT).
- Fixes carried over from pancake's older branches, each from a fork of Strata:
  - The token of a logits row that is all NaN, and the lower bound of `--hybrid-rows`, in `strata-q36`:
    [D.L. AI - Strata](https://github.com/DamirLukina88/D.L.-AI---Strata) by Damir Lukina, commit d5ba8b3333, under the "MIT License with
    Attribution Requirement". Credit as it asks: [Strata](https://github.com/Niko1221/Strata) and its contributors for the core engine,
    server, and architecture development; D.L. AI - Strata and Damir Lukina for the fork development, features, and modifications. Licence
    text: `notices/DL-AI-STRATA-MIT-ATTRIBUTION.txt`.
  - Freeing the verify graphs of more than 8 rows when VRAM runs out (8-row builds):
    [ElXreno/Strata](https://github.com/ElXreno/Strata), commit 20e3ea4b79.
  - The sum of squares of the prompt's hyper-connection write where the row is not aligned, and the explicit `fmaf` in the MoE combine:
    [bsorensen110/Strata](https://github.com/bsorensen110/Strata), commits c0d54e3aa3 and ce16a1c5f2.
  - The idle unload's thread ends at shutdown: [chynggi/Strata](https://github.com/chynggi/Strata), commit b72271d574 (by VecSzn).
  - The stage counters of pipelined windows on a layer split: [svgop/Strata](https://github.com/svgop/Strata), commit c45eeb2a17.
  - The pipelined prompt read on a layer split, which allocated and unpinned memory under windows in flight:
    [rpcribari/Strata](https://github.com/rpcribari/Strata), commit 7293b8590d (by freapsy).
  - A client that closes right after a JSON answer is not counted as disconnected: adapted from
    [aktalascloud/strata-legacy-gpu](https://github.com/aktalascloud/strata-legacy-gpu), commit 3da17a80fe.
  - The lock in `test_vision_workdir.py`: Skyrion9, upstream PR #11035.
- Ideas only in the same set, no code taken: `STRATA_TIER_MISS_BUDGET` from HOBBIT ([arXiv 2411.01433](https://arxiv.org/abs/2411.01433)),
  `STRATA_XATTN` from [arXiv 2503.16428](https://arxiv.org/abs/2503.16428), `STRATA_IQ_LUT_DUP` from FLUTE
  ([arXiv 2407.10960](https://arxiv.org/abs/2407.10960)), `STRATA_PARK_TTL_S` from Continuum
  ([arXiv 2511.02230](https://arxiv.org/abs/2511.02230)), `STRATA_ASYNC_COMPACT` from Slipstream, `STRATA_TOOL_SNIP` from ContextSniper,
  `STRATA_CPU_UNROLL_HINTS` from qwertie/Strataq, `STRATA_DF2_SELQ_REUSE` from bsorensen110/Strata,
  `STRATA_HIP_GLOBAL_WEIGHTS` from Lamina, `STRATA_PSI_SHED` from Speedy C4 after basalt PR #113, `STRATA_SNAP_STATE_F16_DISK` from radiance,
  `STRATA_PREFILL_TYPING` from Strata-HotRod (after Stream2LLM), `STRATA_INK_DSPARK` from liedwardtw, `STRATA_HIP_IQ_DOWN_SUB8` from
  AlligatorDan, `STRATA_HIP_RAW_BUFFER_WEIGHTS` from [llama.cpp-rdna3-int4](https://github.com/SILVERTHRONE32/llama.cpp-rdna3-int4)
  (SILVERTHRONE32, MIT), `STRATA_FS_AFFINITY` from ExFlow, `STRATA_PCIE_SKIP_EMPTY` from Junjie Li's Strata-rdna3 (commit 89da64b939),
  `STRATA_Q36_ATTN_WINDOW` from Asofwar/Strata-Turbo (commit 6ebe841e2e), `STRATA_SIDE_QUERY_ONESHOT` from ElXreno/Strata (commit 4373596a),
  `STRATA_INK_DEC_SPLITS` from schmittcn (commit 25184b85a, on maakiopus's fork) and pengin0503 (commit 085f72582), and
  `STRATA_INK_GFX11_FAST` with its parts `STRATA_INK_FAST_*` from pengin0503 (commit 83d04b4e3).
- `STRATA_DRAFT_UFAC`: the idea, a cost term for the distinct experts that a draft window reads, is from
  [kindi](https://github.com/ahtx/kindi) (AGPL-3.0). It was read there, in the source file `kindi/dsv41.py` (commit dce89df). By our notes no code
  was taken; the two were not compared line by line.
- One file of the frozen benchmark text, `bench/corpus/src/spec/copy_lane_test.cpp`, rewrites tests of
  [hipfire](https://github.com/warpfront/hipfire) (Apache-2.0, Copyright (c) 2026 Kaden Schutt); licence text and notice:
  `notices/HIPFIRE-APACHE-2.0.txt`.

## License

Strata is open source under the [MIT License](../LICENSE). A few parts carry their own licenses: `engine/third_party/ggml`
and `engine/third_party/strata-ggml` (MIT, llama.cpp / ggml), the web app's font (SIL Open Font License 1.1) and the experimental speed projection's
vector in `terminal/data/experimental-speed-projection` (Qwen Community License 1.0, from the model's activations). The
models are not part of this repository; each model's own license applies to its files.
