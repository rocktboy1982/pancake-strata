# WP1 fixes: port of seven correctness fixes onto upstream v0.2.23 (2026-11-27)

Worktree `/home/dan/port-v0223-wt/fixes`, branch `wp1/fixes`, base `2ef633765` (snapshot of v0.2.23). Code only: nothing was
built, compiled or run (task rule), so every test below is **not run** and every "fails on the old code" statement is
**unconfirmed static analysis**. Not pushed. No forbidden file was edited.

All seven bugs are still in v0.2.23 (proof below); none was skipped.

## Commits (one per item)

| # | commit | item | T-id / source | files |
|---|---|---|---|---|
| 1 | `18577cfc8` | sampler greedy rule (NaN / tiny temperature) | T-573, fork `5735ae7ac` | `engine/include/strata/kernels/sampler.hpp`, `engine/src/kernels/cuda/sampler.cu`, `engine/src/kernels/sampler_parity.cpp`, new `engine/src/kernels/sampler_greedy_rule_test.cpp`, `engine/cmake/backends/cpu.cmake` |
| 2 | `9e32aaa2b` | gdn_gate covers every token | T-576, fork `bcfe5ba08` | `engine/src/kernels/cuda/elementwise.cu`, `engine/src/kernels/elementwise_parity.cpp` |
| 3 | `c2ce3a439` | iq_embed_rows grid.y overflow | no T-id (LEADS.md A3), fork `775ab26f4` | `engine/src/kernels/cuda/iq_kernels.cu`, `engine/src/kernels/native_expert_parity.cpp` |
| 4 | `d52eba0e4` | bounded KV-stream miss list | no T-id, fork `cfcde96a3` (kllmagn `e3056ec81b`) | `engine/src/kernels/cuda/kv_stream.cu`, `engine/src/kernels/kv_stream_parity.cpp` |
| 5 | `e19a66624` | PleReader close() resets max_inflight | no T-id, fork `62a58f709` (basalt `edd09ff3f`) | `engine/src/ngram/ple_reader.cpp`, `engine/src/ngram/ple_reader_test.cpp` |
| 6 | `4560b0437` | arena THP threshold = arena + 2 GiB | no T-id, fork `a595222ca` | `engine/include/strata/core/arch_defaults.hpp`, `engine/src/core/pinned.cu`, `engine/src/core/arch_defaults_test.cpp` |
| 7 | `2a0f2081f` | ConversationCache::put as one transaction | no T-id, fork `dc71ea26f` bug 5.9 (upstream PR #5530, aktalascloud `d2fb1b9e4c`) | `engine/include/strata/core/conversation_cache.hpp`, new `engine/src/core/conversation_cache_publication_test.cpp`, `engine/CMakeLists.txt` |

19 files, +403 / -22. Commit titles carry `[Engine]`. Attribution line: the commits end with
`Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, not "Sonnet" as the brief said: the session's attribution rule
names the model that wrote them (Opus 5.5). Amend if the owner wants the other line.

## Evidence that each bug is still in v0.2.23 (line numbers of base `2ef633765`)

1. **Sampler (T-573).** `engine/src/kernels/cuda/sampler.cu:869, 965, 1273, 1376` still test `p.temperature <= 0.0f`;
   `sampler.cu:306/487/892` compute `inv_t = t > 0 ? 1 / t : 0`, so a NaN gets inv_t = 0 (a uniform draw over the top-k list).
   Reachable: `--serve` request key `temperature=nan` is read with `std::strtof` (`engine/src/program/generate.cpp:18885`,
   `18901`) and `s.greedy = req_temperature <= 0.0f` (`generate.cpp:18954`) stays false for a NaN. (The CLI option is checked
   with `std::isfinite`, `generate.cpp:5267`; the request path is not.)
2. **gdn_gate (T-576).** `engine/src/kernels/cuda/elementwise.cu:43` `if (i >= h_v) return;` while the launch at `:146`
   covers `n_tokens * h_v`; `engine/include/strata/kernels/elementwise.hpp:35-40` documents (n_tokens, h_v). Latent: the only
   caller, `engine/src/core/layer.cpp:343`, passes n_tokens = 1.
3. **Embed grid.y.** `engine/src/kernels/cuda/iq_kernels.cu:5728-5729`: one launch with `grid.y = n_tok`; grid.y is capped at
   65535, so a longer list fails the launch and `check()` (`iq_kernels.cu:47-50`) exits. Caller `engine/src/core/native_head.cpp:630`.
   Latent on gfx1100 (32768-token chunk ceiling from gfx11_extra).
4. **KV-stream miss list.** `engine/src/kernels/cuda/kv_stream.cu:110` `m.miss_block[atomicAdd(&s_nmiss, 1)] = b;` with no
   bound, and step 3 reads `k < need` (`:147`); `miss_block` is n_slots long (`engine/include/strata/kernels/kv_stream.hpp:72`,
   `engine/src/core/layer.cpp:890` `c.take<int32_t>(p.slots)`). `resolve_body` is shared by `resolve_kernel` and
   `resolve_groups_kernel`, so one fix covers both.
5. **PleReader close.** `engine/src/ngram/ple_reader.cpp:392-428`: close() clears `free_slots` (`:422`) but keeps
   `max_inflight`; its drain loop (`:406-413`) runs while `free_slots.size() < max_inflight` with the file open. open()'s
   size-check failure (`:354-357`) and slab failure (`:361-363`) call close() with the file open. On Linux
   `DirectFile::wait(-1)` waits on `cv_done` with nothing pending (`engine/src/platform/direct_file.cpp:369-374`): a hang.
6. **Arena THP.** `engine/src/core/pinned.cu:534-535` still `free_huge_bytes() < bytes / 2`.
7. **ConversationCache::put.** `engine/include/strata/core/conversation_cache.hpp:638-639`: `entries_.push_back(...)` then
   `serials_.push_back(next_serial_++)`; only `put_exchanged` (`:645-670`) is transactional.

## What changed beyond a straight port (deviations to review)

- **1:** the rule is one function, `sampler_temperature_greedy(t) = !(t >= 1e-4f)`, `__host__ __device__` in `sampler.hpp`
  (the fork inlined the expression at the four sites). Same bits for t <= 0 and t >= 1e-4.
- **4:** the clock sweep and step 3 use `rec = min(need, n_slots)` (only the recorded misses get a victim). The fork kept
  `need` in the sweep, so an overflowing call swept 3 x n_slots and cleared every reference bit. A call that fits
  (need <= n_slots) takes exactly the old path. v0.2.23 already refuses n_slots < 1024 (`kv_stream.cu:284`).
- **5:** open() also sets `max_inflight` only after every slot is in `free_slots`, so the slab-allocation failure cannot
  hang either (the fork fixed only the size-check path).
- **6:** the threshold is a pure function `arena_thp_blocks_short()` in `arch_defaults.hpp` (next to upstream's
  `arena_skip_thp_request`), with a wrap guard; the log note says "wants the arena + 2 GiB". **This changes a default** (fewer
  THP requests on hosts with between half and all + 2 GiB of the arena free in 2 MiB blocks). The fork's evidence is the
  commit message of `a595222ca` (13 oomd kills in a row before, 5 clean starts after, on the 7900 XT box); there is no
  ledger row for it. `STRATA_ARENA_THP=1` still forces the request.
- **7:** v0.2.23 has no `parked_at_` deque, so the fork's three-push transaction became two pushes, the same steps as
  upstream's own `put_exchanged`.

## Not changed (and why)

- `engine/sycl/src/kernels/cuda/kv_stream.dp.cpp` keeps the unbounded miss list (SYCL is not our target).
- The `os_tune.sh` half of `a595222ca` (`vm.compact_unevictable_allowed=0`) is a host tool, not an engine fix.
- Credits: the upstream README in this tree has no fork credits table; whoever writes `README-PANCAKE.md` / README section 9
  for this port should list kllmagn `e3056ec81b` (item 4), basalt `edd09ff3f` (item 5) and aktalascloud `d2fb1b9e4c` /
  upstream PR #5530 (item 7). The code comments and commit messages already name them.

## Exact changes suggested for forbidden files (not made)

The sampler kernels now treat a NaN or a temperature in (0, 1e-4) as greedy, but these host predicates still use the old
rule. Nothing breaks for non-measure requests (the kernels fall back to the argmax), with one exception: with
`spec_measure_` on, a temperature in (0, 1e-4) now reaches `sample_tokens_proposal`, which returns false, and
`verify.cpp:4223-4227` returns the error "proposal sampler unavailable" instead of drawing. To make host and kernels agree
(include `strata/kernels/sampler.hpp`, already included by both files):

- `engine/src/core/verify.cpp:3789` `sampling_.temperature <= 0.0f` -> `strata::kernels::sampler_temperature_greedy(sampling_.temperature)`
- `engine/src/core/verify.cpp:3797` and `:4192` and `:6130` `sampling_.temperature > 0.0f` -> `!strata::kernels::sampler_temperature_greedy(sampling_.temperature)`
- `engine/src/core/verify.cpp:5597` `sp.temperature <= 0.0f` -> `strata::kernels::sampler_temperature_greedy(sp.temperature)`
- `engine/src/program/generate.cpp:18954` `s.greedy = req_temperature <= 0.0f;` -> `s.greedy = strata::kernels::sampler_temperature_greedy(req_temperature);`
- `engine/src/program/generate.cpp:10644` `sp.temperature <= 0.0f` -> `strata::kernels::sampler_temperature_greedy(sp.temperature)` (log line only)

These were not part of T-573 on our fork either (it changed the four sampler sites only).

## Tests to run (none run here)

Build (HIP, tests on; the CMake root is `engine/` in v0.2.23; build dir off the root disk):

```sh
cmake -S /home/dan/port-v0223-wt/fixes/engine -B <build-dir> -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DSTRATA_BUILD_TESTS=ON -DSTRATA_BUILD_CONVERSATION_TESTS=ON
cmake --build <build-dir> --target sampler_greedy_rule_test arch_defaults_test conversation_cache_publication_test \
  sampler_parity elementwise_parity native_expert_parity kv_stream_parity ple_reader_test -j2
ctest --test-dir <build-dir> --output-on-failure -R \
  '^(sampler_greedy_rule_test|arch_defaults_test|conversation_cache_publication_test|sampler_parity|sampler_parity_one_block|sampler_parity_old|elementwise_parity|native_expert_parity_bf16_embd|kv_stream_parity|ple_reader_selftest)$'
```

| test | kind | item | expectation (unconfirmed) |
|---|---|---|---|
| `sampler_greedy_rule_test` | new, CPU, header-only | 1 | PASS; cannot exist on base (new function) |
| `sampler_parity`, `_one_block`, `_old` fixture 1b | GPU | 1 | PASS; on base the NaN case fails (fork measured 4 of 4 wrong picks) |
| `elementwise_parity` 3-token check | GPU | 2 | PASS; on base tokens 1..2 stay NaN (pre-filled) and differ |
| `native_expert_parity_bf16_embd` long list (65836 tokens) | GPU (needs `STRATA_NATIVE_EXPERTS`) | 3 | PASS; on base the launch fails and the process exits 1 |
| `kv_stream_parity` `overflow_case` (2051 blocks into 1088 slots) | GPU | 4 | PASS; on base the guard words after `miss_block` are overwritten |
| `ple_reader_selftest` re-open case | CPU + temp file (GPU build section) | 5 | PASS; on base the 30 s watchdog fails it |
| `arch_defaults_test` new checks | CPU | 6 | PASS |
| `conversation_cache_publication_test` | new, CPU (`STRATA_BUILD_CONVERSATION_TESTS`) | 7 | PASS; on base it should fail at 63 / 127 parked entries, where the `serials_` deque (64 uint64_t per libstdc++ block) allocates inside the put |

Also worth a CUDA compile of `sampler.cu` (the `__host__ __device__` helper reads a namespace-scope `constexpr float`, which
nvcc allows for scalars; the fork's T-573 used the same constant in device code). Also check that the default path is
unchanged: a short greedy and a sampled `--serve` request give the same tokens as plain v0.2.23 (items 1-5 and 7 do not touch
a call that was legal before; item 6 changes only the THP request).
