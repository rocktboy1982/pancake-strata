#!/bin/sh
# prefill_bisect_for_reporter.sh - `git bisect run` step: build one commit into its OWN folder, run ONE prefill benchmark, exit 0 (fast) / 1 (slow) / 125 (cannot build or run: skip).
# Written for the RX 9060 XT prefill report of 2026-11-27 (engine 0.1.58 = v0.2.12 against 0.1.62 = v0.2.16); works for any AMD card and any pair of commits.
# No network, no sudo, never touches a running install: every build goes to $BISECT_OUT/<short sha>, the checkout under bisect is a SEPARATE worktree.
#
# USAGE (copy this file OUTSIDE the repo first, a bisect checks files out under it):
#   cp tools/pancake/prefill_bisect_for_reporter.sh ~/prefill_bisect.sh
#   git worktree add ../strata-bisect v0.2.12            # the good end; your main checkout is not moved
#   cd ../strata-bisect
#   git bisect start --first-parent v0.2.16 v0.2.12      # bad good; --first-parent: one step per merged branch (418 commits, 303 of them merges, about 9 steps)
#   BENCH_CMD='~/my_prefill_bench.sh' THRESHOLD=1550 GFX=gfx1200 ROCM=/opt/rocm ~/prefill_bisect.sh --check   # try the script on the current commit first
#   BENCH_CMD='~/my_prefill_bench.sh' THRESHOLD=1550 GFX=gfx1200 ROCM=/opt/rocm git bisect run ~/prefill_bisect.sh
#   git bisect log; git bisect reset; cd ..; git worktree remove strata-bisect
# Calibrate THRESHOLD: run BENCH_CMD on the two end points first, take the middle (for 1,702.6 and 1,393.9 t/s: about 1,550).
#
# ENVIRONMENT
#   BENCH_CMD    (required) a command that starts the freshly built engine ($STRATA_EXE is exported to it), reads ONE cold prompt of a fixed size,
#                and prints the prompt speed in tok/s as the LAST number on its LAST output line.  The same prompt, the same model file and the same
#                flags on every step.  The simplest: start `$STRATA_EXE` the way your start script does and send one /v1/chat request, read the
#                "prompt ... tok/s" line of the engine log.  A cold prompt: start the line of the prompt with a unique token so no cache can answer.
#   THRESHOLD    (required) tok/s: at or above = good (exit 0), below = bad (exit 1).
#   GFX          GPU architecture for the build (default: first gfx name of `rocminfo`).
#   ROCM         ROCm folder (default /opt/rocm).  JOBS (default: half the CPU threads).  BISECT_OUT (default $HOME/strata-bisect-builds).
#   REPS         benchmark runs per commit, the MEDIAN decides (default 3).   EXTRA_CMAKE  more cmake options for every commit.
# Layout: before 4058aa782 (2026-11-17) the engine's CMakeLists.txt is at the top; after it, under engine/.  Both are handled.
# Exit codes: 0 good, 1 bad, 125 skip (configure / build / bench failed: git bisect run skips the commit), 128+ stop (bad usage).
set -u
if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then sed -n '2,28p' "$0"; exit 0; fi
CHECK=0; [ "${1:-}" = "--check" ] && CHECK=1
die() { echo "prefill_bisect: $*" >&2; exit 128; }
[ -n "${BENCH_CMD:-}" ] || die "BENCH_CMD is not set (see --help)"
[ -n "${THRESHOLD:-}" ] || die "THRESHOLD is not set (see --help)"
ROCM=${ROCM:-/opt/rocm}; REPS=${REPS:-3}; OUTROOT=${BISECT_OUT:-$HOME/strata-bisect-builds}
if [ -z "${JOBS:-}" ]; then n=$(nproc 2>/dev/null || echo 4); JOBS=$(( n / 2 )); [ "$JOBS" -ge 1 ] || JOBS=1; fi
GFX=${GFX:-$(PATH=$ROCM/bin:$PATH rocminfo 2>/dev/null | grep -o -m1 'gfx[0-9a-f]*')}
[ -n "$GFX" ] || die "no GFX given and rocminfo shows none"
git rev-parse --git-dir >/dev/null 2>&1 || die "run this inside the bisect worktree"
SHA=$(git rev-parse --short=9 HEAD); B=$OUTROOT/$SHA; mkdir -p "$B" || die "cannot create $B"
if [ -f engine/CMakeLists.txt ]; then SRC=$(pwd)/engine; elif [ -f CMakeLists.txt ]; then SRC=$(pwd); else echo "prefill_bisect: $SHA has no CMakeLists.txt (skip)"; exit 125; fi
CM=${CMAKE:-cmake}; command -v "$CM" >/dev/null 2>&1 || die "cmake not found"
if [ ! -x "$B/strata" ]; then
  echo "prefill_bisect: $SHA configure + build for $GFX into $B"
  # the documented HIP build of the engine and nothing else: the defaults of that commit decide everything else (MMQ, fused kernels, tables)
  # shellcheck disable=SC2086
  PATH=$ROCM/bin:$PATH "$CM" -S "$SRC" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF \
    "-DCMAKE_HIP_ARCHITECTURES=$GFX" "-DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++" "-DCMAKE_PREFIX_PATH=$ROCM" ${EXTRA_CMAKE:-} > "$B/configure.log" 2>&1 \
    || { echo "prefill_bisect: $SHA configure failed (log $B/configure.log): skip"; exit 125; }
  PATH=$ROCM/bin:$PATH nice -n 10 "$CM" --build "$B" -j"$JOBS" --target strata > "$B/build.log" 2>&1 \
    || { echo "prefill_bisect: $SHA build failed (log $B/build.log): skip"; exit 125; }
fi
[ -x "$B/strata" ] || { echo "prefill_bisect: $SHA built nothing at $B/strata: skip"; exit 125; }
STRATA_EXE=$B/strata; export STRATA_EXE
vals=; i=0
while [ "$i" -lt "$REPS" ]; do
  out=$(sh -c "$BENCH_CMD" 2>"$B/bench.err.$i") || { echo "prefill_bisect: $SHA BENCH_CMD failed (stderr $B/bench.err.$i): skip"; exit 125; }
  v=$(printf '%s\n' "$out" | tail -n 1 | grep -o '[0-9][0-9]*\(\.[0-9][0-9]*\)\?' | tail -n 1)
  [ -n "$v" ] || { echo "prefill_bisect: $SHA no number on the last line of BENCH_CMD: skip"; exit 125; }
  vals="$vals $v"; i=$((i + 1))
done
med=$(printf '%s\n' $vals | sort -n | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}')
echo "prefill_bisect: $SHA ($(git log -1 --format=%s | cut -c1-70)) prompt tok/s runs:$vals median $med threshold $THRESHOLD"
echo "$SHA $med $vals" >> "$OUTROOT/results.txt"
[ "$CHECK" = 1 ] && exit 0
if awk -v m="$med" -v t="$THRESHOLD" 'BEGIN{exit !(m >= t)}'; then exit 0; else exit 1; fi
