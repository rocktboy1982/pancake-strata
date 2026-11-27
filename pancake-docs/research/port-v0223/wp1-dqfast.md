# WP1: STRATA_DQ_FAST on upstream v0.2.23

Worktree `/home/dan/port-v0223-wt/dqfast`, branch `wp1/dqfast`, commit `a3c5b0305` (parent: v0.2.23 snapshot
`2ef633765`). Not pushed. Code only: **nothing was compiled or run on a GPU. There is no speed or exactness result.**

## 1. Does Qwen3.8-Flash-Next IQ2_XS reach the changed dequant? YES

By headers and source. No engine log was observed.

**Model headers** (headers only, both shards of `/home/dan/clone-of-d/Strata-data/models/IQ2_XS`). The engine uploads
300 dense projections natively (the suffixes in `eligible()`, `engine/src/core/native_dense.cpp:180`; PLE key apart):

| GGUF type | tensors | share of their elements |
|---|---|---|
| 23 IQ4_XS | 179 | 80.3% |
| 14 Q6_K | 29 | 4.0% |
| 21 | 44 | 13.1% |
| 20 / 8 / 42 | 36 / 7 / 5 | 2.7% together |

Types 14 + 23: **208 of 300 tensors, 84.2% of elements**.

| projection (types 14 or 23 / total) | |
|---|---|
| attn_qkv | 35/36 |
| attn_gate | 25/36 |
| ssm_out | 30/36 |
| attn_q | 11/12 |
| attn_k | 11/12 |
| attn_v | 12/12 |
| attn_output | 11/12 |
| ffn_gate_shexp | 39/48 |
| ffn_up_shexp | 34/48 |
| ffn_down_shexp | 0/48 |

`output.weight` and `token_embd.weight` are also type 23. They are not part of this claim.

**Pack** (`/home/dan/clone-of-d/Strata-data/packs/iq2_xs`): the sampled index rows for these projections hold 0 bytes in
the pack, and `conversions.json` lists no converted tensors. They are served from the GGUF through `--native`, and the
loader sets `native_type` to the GGUF type (`native_dense.cpp`, in `load()`).

**v0.2.23 call path:** `native_proj` (`prefill.cpp:3967`; GDN, QSA and shared-expert calls) -> `Gemm::native`
(`gemm.cu`) -> `dequant_f16_ld` (padded; STRATA_PF_PAD with PF_GEMM, both gfx11 defaults) or `dequant_f16` ->
`launch<H16>`. On gfx1100 the wide kernels are off by the code's capability test, so the baseline is the per-group
kernel. The FP16 weight cache is compiled out on HIP, so the dequant repeats. STRATA_DENSE_MMQ is off by default.

Only the batched prompt path uses it. Pieces of at most `--short-read` tokens (default 64) go through the verify
windows. Not checked: the Q2_0 pack and Qwen3.6.

## 2. What was ported

| file | change |
|---|---|
| `engine/src/kernels/cuda/dequant_bf16.cu` | two kernels, `dq_fast()`, dispatch before the wide block, `<cstring>`. Kernel arithmetic is that of pancake `0ee5dd387`. New: one stderr line on first use, a launch counter, a test override |
| `engine/include/strata/kernels/dequant_bf16.hpp` | `dequant_set_fast(int)`, `dequant_fast_launches()` |
| `engine/src/kernels/dequant_wide_parity.cpp` | both arms set both switches explicitly; launch count asserted per case; `--fast` mode; guard bytes in every case; three-way `--bench` |
| `engine/cmake/strata_gpu_engine.cmake` | parity moved from CUDA-only to CUDA or HIP; new test `dequant_fast_parity`; timeout 900 s on both |
| `terminal/data/settings-register.json` | new `STRATA_DQ_FAST`, status `research`; one moved line number for `STRATA_DEQUANT_WIDE` |

- **Unset = plain v0.2.23 (by reading the diff, not by a build):** the new dispatch needs `dq_fast()`, true only when the
  variable starts with `1`. No existing branch changed.
- **Old problem fixed:** before, `STRATA_DQ_FAST=1` in the environment would have made the parity reference use the new
  kernels too (a vacuous pass).
- **Exact by source:** group32's expressions and byte positions for types 14 and 23 were re-checked by hand. No wave
  intrinsics. The parity run below is the proof, and it has not run.
- **Name:** unchanged, no rename. No collision seen. No `conversation_disk_env.def` was found in v0.2.23.
- **Register:** edited by hand. A fresh scan differs from the committed file in many unrelated derived fields, so it was
  not regenerated. `settings_register.py --check` exits 0; its 8 unit tests pass. With status `research`,
  `docs/SETTINGS.md` stays as is. If kept: set `opt-in` and run `--docs`.
- No other engine file was edited. PF_LEAN_ISSUE, PF_COPY2 and EXPERT_SLOTS_MAX were left out.

## 3. Test plan (stop at the first failure)

Run at night on a quiet machine with no other engine. Stop `pancake.service` only when no client is connected, and
restart it afterwards.

### 3.1 Build and parity

Put the build off the root disk. D was 97% full on 11-11, so check free space first. For an offline build add
`-DSTRATA_GGML_DIR=<checkout>`.

```sh
B=/home/dan/clone-of-d/src/build-v0223-dqfast
cmake -S /home/dan/port-v0223-wt/dqfast/engine -B $B -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSTRATA_BUILD_TESTS=ON
cmake --build $B --target strata dequant_wide_parity -j2

HIP_VISIBLE_DEVICES=0 $B/dequant_wide_parity --fast
HIP_VISIBLE_DEVICES=0 STRATA_DQ_FAST=1 STRATA_DEQUANT_WIDE=1 $B/dequant_wide_parity --fast
HIP_VISIBLE_DEVICES=0 $B/dequant_wide_parity
HIP_VISIBLE_DEVICES=0 ctest --test-dir $B -R 'dequant_(wide|fast)_parity' --output-on-failure
HIP_VISIBLE_DEVICES=0 $B/dequant_wide_parity --fast --bench | tee $B/dq-fast-bench.txt
```

Required:
- Both `--fast` runs exit 0 and end `640 cases (240 on the fast kernels), OK (bitwise)`. Stderr shows
  `dequant: STRATA_DQ_FAST path in use`.
- The wide run ends `400 cases (0 on the fast kernels), OK (bitwise)`. It is new on HIP. If only this one fails, it is a
  wide-kernel finding, not a DQ_FAST failure; the `--fast` result stands alone.
- The case counts are derived from the loops, not observed.
- `--bench`: `fast` is quicker than `per-group` for types 14 and 23 on the prompt shapes. Read the `ld+64` lines first
  (the padded prompt path).
- Any mismatch, wrong launch count or no kernel speed gain: drop.

### 3.2 Harness prerequisite (not part of this commit)

`tools/pancake/{abtest.py,quality_gate.py,capped.sh}` and `bench/quality/set-v2.json` are not in this tree. When they
are ported:
- `abtest.py` reads `ROOT/src` and `ROOT/src/spec` for its prompt texts; here these are `engine/src` and
  `engine/src/spec`.
- `quality_gate.py` calls `tools/force_check.py`; here it is `terminal/tools/force_check.py`. Its `score` and `check`
  arguments and the `load_arm` row shape match what the gate uses without `--ear` (read, not run).
- The long* texts change with the tree, so do not compare tok/s with T-846.

### 3.3 A/B spec

Proposed file `bench/specs/<next-id>-v0223-dq-fast.json`. `<PRESET>` is the agreed v0.2.23 preset after the config
pass. It must not set `STRATA_DQ_FAST` or `STRATA_DEQUANT_WIDE`; also unset both in the shell. Both arms use the same
binary.

```json
{
  "base": "<PRESET>",
  "lossy": true,
  "prefill": true,
  "cases": ["long1k", "long3k", "short", "edit"],
  "reps": 5,
  "arms": {
    "base":    {"exe": "/home/dan/clone-of-d/src/build-v0223-dqfast/strata"},
    "dq-fast": {"exe": "/home/dan/clone-of-d/src/build-v0223-dqfast/strata", "env": {"STRATA_DQ_FAST": "1"}}
  }
}
```

Check the binary's actual path after the build. `"prefill": true` matters: without it a screen drops long1k and long3k.

```sh
python3 tools/pancake/spec_lint.py            # if ported
python3 tools/pancake/abtest.py <spec> --tier confirm --block 3 --warmup 1 --outlier robust \
  --reclaim-max 3 --reps 5 --no-early-stop --out bench/results/<day>-v0223-dq-fast.jsonl
grep -c 'STRATA_DQ_FAST path in use' bench/results/<day>-v0223-dq-fast/*.engine.log
```

- **Activation:** every `dq-fast-*` engine log has the line; no `base-*` log has it. Otherwise the run is void.
- **Cases:** long1k and long3k are the measured cases (prompt tok/s). `edit` reads its prompt batched and is judged on
  decode tok/s. `short` should stay under `--short-read`, so it is a control that DQ_FAST cannot affect.
- **OK (owner's bar):** at least +3% on long1k or long3k, and no case below -3%. I would also require the gain to be
  outside its 95% interval (my proposal).
- **Noise:** `edit` had +-8.4% in T-846. If only its mean is below -3% and the interval includes 0, I propose more reps
  for both arms before deciding. This is not in the owner's rule, so confirm it first.
- Optional arm `dq-wide` (`STRATA_DEQUANT_WIDE=1`, DQ_FAST unset) in a separate run. With both set, DQ_FAST wins for
  types 14 and 23.
- Old reference only (old tree, T-846): long1k +12.0%, long3k +7.6%, short +0.2%, edit -1.6%. It does not carry over.

### 3.4 Quality gate against plain v0.2.23

Build `<PLAIN>` from `2ef633765` in its own worktree and build directory, with the same cmake flags. Both arms use the
same preset; only the binary and the switch differ. Copy of spec 209:

```json
{
  "base": "<PRESET>",
  "lossy": true,
  "cases": ["short", "edit"],
  "reps": 1,
  "arms": {
    "plain":   {"exe": "<PLAIN>/strata"},
    "dq-fast": {"exe": "/home/dan/clone-of-d/src/build-v0223-dqfast/strata", "env": {"STRATA_DQ_FAST": "1"}}
  }
}
```

```sh
python3 tools/pancake/quality_gate.py <gate-spec> --set bench/quality/set-v2.json --near-tie --dry-run --out <dir>/gate
python3 tools/pancake/quality_gate.py <gate-spec> --set bench/quality/set-v2.json --near-tie --out <dir>/gate
grep -c 'STRATA_DQ_FAST path in use' <dir>/gate/*.engine.log
```

- The first arm is scored twice. **OK = `dq-fast` verdict PASS.** INCONCLUSIVE is not PASS. The near-tie column is
  reported only.
- The activation line must be in `dq-fast.tsv.engine.log` and in neither `plain-*` log. The set-v2 prompts on
  `origin/port/rdna3-decode` are 321 to 64,155 tokens, above the 64-token short read.
- **Do not use `force_check.py score --path prompt` for this.** By reading `scorer_args`, it sets `--short-read` above
  the whole text, so batched prefill and this dequant would not run (not reproduced).
- With bitwise parity, a difference the size of plain-against-plain is most likely run-to-run noise. Text differences
  alone are not a failure.

### 3.5 Decision

- **Keep** only if parity passes, activation is shown, the A/B meets the bar and the gate is PASS.
- **Otherwise drop:** revert `a3c5b0305`. The explicit-switch fix and HIP registration of the wide parity test could be
  kept on their own; that would be a separate decision.
- Every run gets a ledger row. If kept, add the credit (android-imdad `caa9b00115`, via pancake `0ee5dd387`) to the
  port's README credits. Those files are outside this work package.
