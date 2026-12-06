#!/bin/sh
# oth_recon.sh WHAT      (stages oth-recon-boosts oth-recon-hipe)   PC-written 2026-12-06 (agent a248922f), NOT RUN on the box.  NO GPU, NO BUILD, NO INSTALL.
# Fetches a candidate's source (untrusted data) into its own NEW dir under $D/others/ and prints what an operator must read before anything of it is built or run:
#   boosts : stew675/llama-cpp-rdna-boosts tag v18-81a22ceb7-r404 (commit 7475ea150f23c716aaa5483c979b7dccceb39848): MIT (block 03 Apache-2.0): prints release.json, scripts/apply-all.sh, patches/README.md head, the file list of the patch series
#   hipe   : shisa-ai/hipEngine (AGPL-3.0-or-later; HEAD e3176ddab22e7e171cdc3c0d033760a454c9b57b on 2026-12-06, release tags v0.8.2 / v0.8.3): prints requirements, docs/BENCHMARK.md and benchmarks/README.md heads, the kernel dir listing.  AGPL: we may RUN it as a separate program; we must not copy or derive code into our MIT / Apache tree.
# Nothing is executed from the fetched tree (no interpreter or build tool is started inside it; paths are arguments).  Output: $R/oth/oth-recon-WHAT.txt.  ESTIMATE: 1-3 min, 100-400 MB of disk.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
. "${OTH_C:-$HERE}/oth_common.sh"
W=${1:-}
case "$W" in boosts|hipe) ;; *) echo "usage: oth_recon.sh boosts|hipe"; exit 2;; esac
STAGE=oth-recon-$W; RCNAME=$STAGE
need_floor "$D"
OUT=$NR/$STAGE.txt; : > "$OUT"
case "$W" in
  boosts) T=$O/llamacpp/rdna-boosts
    [ -d "$T/.git" ] || { mkdir -p "$O/llamacpp" && git clone -q https://github.com/stew675/llama-cpp-rdna-boosts "$T"; } || { say "ERROR clone failed"; finish 2; }
    git -C "$T" checkout -q v18-81a22ceb7-r404 || { say "ERROR no tag"; finish 2; }
    { echo "head: $(git -C "$T" rev-parse HEAD) (pinned 7475ea150f23c716aaa5483c979b7dccceb39848)"; echo "--- release.json"; cat "$T/release.json"; echo "--- LICENSE head"; head -5 "$T/LICENSE"; echo "--- scripts/apply-all.sh"; cat "$T/scripts/apply-all.sh"
      echo "--- patches/"; ls -l "$T/patches" | cut -c1-120; echo "--- patches/README.md head"; head -60 "$T/patches/README.md"; echo "--- third_party NOTICE scope"; head -40 "$T/NOTICE" 2>/dev/null; } >> "$OUT";;
  hipe) T=$O/hipengine/src
    [ -d "$T/.git" ] || { mkdir -p "$O/hipengine" && git clone -q https://github.com/shisa-ai/hipEngine "$T"; } || { say "ERROR clone failed"; finish 2; }
    git -C "$T" checkout -q e3176ddab22e7e171cdc3c0d033760a454c9b57b || { say "ERROR no commit"; finish 2; }
    { echo "head: $(git -C "$T" rev-parse HEAD)"; echo "--- LICENSE head"; head -3 "$T/LICENSE"; echo "--- top level"; ls "$T"; echo "--- requirements / pyproject"; ls "$T" | grep -E "requirements|pyproject|setup" ; head -60 "$T/pyproject.toml" 2>/dev/null
      echo "--- docs/BENCHMARK.md head"; head -120 "$T/docs/BENCHMARK.md"; echo "--- benchmarks/README.md head"; head -120 "$T/benchmarks/README.md"; echo "--- gfx1100 kernels"; ls "$T/hipengine/kernels/hip_gfx1100" 2>/dev/null | head -80; echo "--- quant dir"; ls "$T/hipengine/kernels/hip_gfx1100/quant" 2>/dev/null | head -80; } >> "$OUT";;
esac
cat "$OUT" | head -150
say "recon written: $OUT ($(wc -l < "$OUT") lines); size of $T: $(du -sm "$T" | cut -f1) MiB; free disk $(free_gib "$D") GiB"
echo "OTH_RECON_DONE $W rc=0"; finish 0
