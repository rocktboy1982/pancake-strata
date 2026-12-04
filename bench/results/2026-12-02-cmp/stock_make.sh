#!/bin/sh
# stock_make.sh - builds STOCK Strata v0.2.23 on the box for the 1-to-1 comparison (spec 1010 / 1011, stage stockmake).
# Same layout and recipe as the positives build (poswt / build-pos): a worktree of a git bundle, the build dir through build4.sh (HIP gfx1100, Release,
# the same CMake flags for both: every STRATA_* option build4.sh sets exists in the stock CMakeLists too), tests OFF (target strata only).
# Needs: $D/stock.bundle (PC makes it, see README-cmp.txt: one ref, refs/remotes/origin/stock, whose TREE is the tree of the upstream tag v0.2.23),
#        $D/build4.sh (exists on the box).  Makes: $D/stock.git (bare repo of the bundle), $D/stockwt (detached worktree), $D/build-stock/strata.
# Deletes nothing; refuses to touch an existing worktree whose tree is not the stock tree.  Prints ERROR: ... and exits 1 on any guard, the build's rc on a failed build.
# The file name has no gate word (strata, ctest, ninja, cmake, clang, cc1plus, abtest, bench-, force_check, quality_gate, server.py).
D=/home/dan/clone-of-d/pancake-box/leads-test
BUNDLE=$D/stock.bundle
GIT_DIR_STOCK=$D/stock.git
WT=$D/stockwt
BUILD=$D/build-stock
REF=refs/remotes/origin/stock
TREE=4fb29329791c6efa1fd016ec00cbe9ade9bcd42c   # git rev-parse 4560d03793482ef367294cfbd86a4df8d5679e72^{tree}: upstream Strata v0.2.23 (commit 4560d0379)
UPSTREAM_COMMIT=4560d03793482ef367294cfbd86a4df8d5679e72
fail() { echo "ERROR: $*"; exit 1; }

echo "stock_make: start $(date '+%F %T')"
[ -d "$D" ] || fail "$D missing"
mkdir -p "$D/results"
[ -f "$BUNDLE" ] || fail "$BUNDLE missing (copy stock.bundle from the PC first)"
[ -f "$D/build4.sh" ] || fail "$D/build4.sh missing"
command -v git >/dev/null 2>&1 || fail "git not found"
free_kb=$(df -Pk "$D" | awk 'NR==2 {print $4}')
[ "${free_kb:-0}" -ge 12000000 ] || fail "less than 12 GB free on $D (${free_kb:-?} KB)"
[ -d "$GIT_DIR_STOCK" ] || git init -q --bare "$GIT_DIR_STOCK" || fail "git init $GIT_DIR_STOCK"
git --git-dir="$GIT_DIR_STOCK" bundle verify "$BUNDLE" > "$D/results/stock_bundle_verify.txt" 2>&1 || { cat "$D/results/stock_bundle_verify.txt"; fail "bundle does not verify (prerequisites missing or damaged)"; }
git --git-dir="$GIT_DIR_STOCK" bundle list-heads "$BUNDLE" | grep -q " $REF\$" || fail "bundle has no ref $REF"
git --git-dir="$GIT_DIR_STOCK" fetch -q "$BUNDLE" "+$REF:$REF" || fail "fetch from the bundle"
GOT=$(git --git-dir="$GIT_DIR_STOCK" rev-parse "$REF^{tree}") || fail "cannot read $REF"
[ "$GOT" = "$TREE" ] || fail "bundle tree $GOT is not the stock v0.2.23 tree $TREE (bundle the upstream tag commit $UPSTREAM_COMMIT or a commit with its tree)"
HEADC=$(git --git-dir="$GIT_DIR_STOCK" rev-parse "$REF")
echo "stock_make: bundle ref $REF = $HEADC (tree $GOT)"

if [ -e "$WT" ]; then
  WTREE=$(git -C "$WT" rev-parse "HEAD^{tree}" 2>/dev/null) || fail "$WT exists and is not a worktree"
  [ "$WTREE" = "$TREE" ] || fail "$WT exists with tree $WTREE, not the stock tree (never touched: move it away by hand)"
  if [ -n "$(git -C "$WT" status --porcelain --untracked-files=no)" ]; then fail "$WT has local changes"; fi
  echo "stock_make: reuse worktree $WT"
else
  git --git-dir="$GIT_DIR_STOCK" worktree add -q --detach "$WT" "$REF" || fail "worktree add $WT"
fi
[ -f "$WT/engine/CMakeLists.txt" ] || fail "$WT/engine/CMakeLists.txt missing"
echo "$HEADC" > "$WT/.stock-head"

echo "stock_make: build $(date '+%F %T')"
sh "$D/build4.sh" "$WT" "$BUILD" OFF > "$D/results/stock_build.log" 2>&1
rc=$?
tail -5 "$D/results/stock_build.log"
[ $rc -eq 0 ] || { echo "ERROR: build4.sh rc=$rc (see $D/results/stock_build.log and $BUILD/build.log)"; exit $rc; }
[ -x "$BUILD/strata" ] || fail "$BUILD/strata missing after a build with rc 0"
sha256sum "$BUILD/strata" > "$BUILD/SHA256"
echo "$HEADC" > "$BUILD/HEAD"
# poswt-style convention: the preset's exe <REPO>/build-hip/strata resolves inside the worktree too (the spec names the binary by absolute path anyway)
[ -e "$WT/build-hip" ] || ln -s "$BUILD" "$WT/build-hip"
ls -l "$BUILD/strata"; cat "$BUILD/SHA256"
echo "stock_make: done $(date '+%F %T') OK"
exit 0
