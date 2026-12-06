#!/bin/sh
# p24s_make.sh: STOCK upstream Strata v0.2.24 (tag commit 70ac2f24647cbd6c645de9e8916ea30435aa9f86, tree aa8263b97774706a1834fc6a0163b11225d1c881) from the same bundle as the port (port-v0224.bundle holds upstream history; p24make fetched it into $D/wt as p24head).
# Worktree p24swt (detached), build dir build-p24s through build4.sh, tests OFF. Deletes nothing. Tree guard: refuses unless the checked-out tree equals the v0.2.24 tag tree.
D=/home/dan/clone-of-d/pancake-box/leads-test
COMMIT=70ac2f24647cbd6c645de9e8916ea30435aa9f86
TREE=aa8263b97774706a1834fc6a0163b11225d1c881
fail() { echo "ERROR: $*"; exit 1; }
echo "p24s_make: start $(date '+%F %T')"
free_kb=$(df -Pk "$D" | awk 'NR==2 {print $4}')
[ "${free_kb:-0}" -ge 9000000 ] || fail "less than 9 GB free (${free_kb:-?} KB)"
cd $D/wt || fail "no $D/wt"
git cat-file -e $COMMIT^{commit} 2>/dev/null || { [ -f $D/port-v0224.bundle ] && git fetch -q -f ../port-v0224.bundle port/v0224:refs/heads/p24head; }
git cat-file -e $COMMIT^{commit} || fail "commit $COMMIT not in $D/wt (run p24make first)"
[ -d $D/p24swt ] || git worktree add -q --detach ../p24swt $COMMIT || fail "worktree add"
git -C $D/p24swt checkout -q -f --detach $COMMIT || fail "checkout"
GOT=$(git -C $D/p24swt rev-parse HEAD^{tree})
[ "$GOT" = "$TREE" ] || fail "tree mismatch: got $GOT want $TREE"
echo "tree guard OK $GOT"
mkdir -p $D/results
echo "build start $(date +%T)"; T0=$(date +%s)
sh $D/build4.sh $D/p24swt $D/build-p24s OFF
rc=$?
echo "p24s_make rc=$rc duration $(( $(date +%s) - T0 )) s (end $(date +%T))"
grep -E "^FAILED" $D/build-p24s/build.log 2>/dev/null | sed -E "s/^FAILED: //" | cut -c1-140 | sort -u | head -20
[ $rc -eq 0 ] || fail "build4.sh rc=$rc"
[ -x $D/build-p24s/strata ] || fail "build-p24s/strata missing"
ls -l --time-style=+%F_%T $D/build-p24s/strata | cut -c1-120
sha256sum $D/build-p24s/strata
LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib $D/build-p24s/strata --version 2>&1 | head -3
echo "p24s_make OK"
