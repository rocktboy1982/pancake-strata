#!/bin/sh
# ink_r2_make.sh (stage inkr2make): the Inkling engine with the ink-r2 switch STRATA_INK_DEC_FUSE (exact decode launch-reduction fusions, default 0), built into build-p24.
# Box job, NOT RUN (PC session 2026-12-03).  Modelled on ink_port1_make.sh.  Source: bundle ink-r2.bundle = ink-fuse (a0e7ee983) .. ink-r2.
# Needs on the box: $IK/ink-r2.bundle, $IK/ink_common.sh, $D/wt, $D/p24wt, $D/build-p24 (configured, STRATA_BUILD_INKLING=ON), and the commit a0e7ee983 in $D/wt (the inkport1make stage fetched it).
# p24wt is moved to the ink-r2 commit (detached) and the single target strata-inkling is rebuilt: the Qwen binary build-p24/strata is NOT touched.  To go back:
#   git -C $D/p24wt checkout --detach <previous head> (recorded in results/ink/inkr2-prev-head.txt).
# Keeps the previous Inkling binary as build-p24/src/inkling2/strata-inkling.before-r2 (never overwritten by a second run).  Last line: INKR2MAKE_DONE rc=N.
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/ink_common.sh
fail() { echo "ERROR inkr2make: $2"; echo "$1" > "$RES/inkr2make.rc"; echo "INKR2MAKE_DONE rc=$1"; exit "$1"; }
CM=/home/linuxbrew/.linuxbrew/bin/cmake
[ -f "$IK/ink_common.sh" ] || fail 2 "$IK/ink_common.sh missing (baseline package not copied)"
[ -f "$IK/ink-r2.bundle" ] || fail 2 "$IK/ink-r2.bundle missing"
[ -d "$D/wt" ] || fail 2 "$D/wt missing"
[ -d "$WT" ] || fail 2 "$WT (p24wt) missing: run p24make first"
[ -f "$D/build-p24/build.ninja" ] || fail 2 "$D/build-p24 is not a configured build dir"
[ -x "$BIN" ] || fail 2 "$BIN missing (run the inkbuild stage first)"
if pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof|[s]trata-inkling" >/dev/null 2>&1; then fail 3 "the box is busy (engine / test / tuner running): not starting"; fi
f=$(free_bytes "$D"); [ "$f" -gt 31000000000 ] || fail 3 "free disk $((f / 1000000000)) GB: under the 30 GB floor plus margin"
cd "$D/wt" || fail 2 "cd $D/wt"
git cat-file -e a0e7ee983 2>/dev/null || fail 4 "a0e7ee983 (ink-fuse head) is not in $D/wt: run the inkport1make stage first"
B=$IK/ink-r2.bundle
git bundle verify "$B" > "$RES/inkr2-bundle-verify.txt" 2>&1 || { cat "$RES/inkr2-bundle-verify.txt"; fail 4 "bundle verify failed ($B)"; }
git fetch -q -f "$B" "ink-r2:refs/heads/inkr2" || fail 5 "bundle fetch failed"
[ -s "$RES/inkr2-prev-head.txt" ] || git -C "$WT" rev-parse HEAD > "$RES/inkr2-prev-head.txt"
git -C "$WT" checkout -q -f --detach inkr2 || fail 5 "checkout inkr2 in p24wt failed"
git -C "$WT" log --oneline -1 | tee "$RES/inkr2-head.txt"
for x in engine/src/inkling2/hip/ink_hip_r2.hip.h engine/src/inkling2/hip/ink_hip_port1.h engine/tests/core/ink_hip_port1_test.cpp; do [ -f "$WT/$x" ] || fail 5 "$x not in the checked-out tree"; done
[ -x "$BIN.before-r2" ] || cp -p "$BIN" "$BIN.before-r2" || fail 6 "cannot keep the previous binary"
sha256sum "$BIN.before-r2" > "$RES/inkr2-before.sha256"
echo "build start $(date +%T)"; T0=$(date +%s)
nice -n 10 "$CM" --build "$D/build-p24" -j8 --target strata-inkling > "$RES/inkr2.build.out" 2>&1
rc=$?
echo "BUILD_RC=$rc duration $(( $(date +%s) - T0 )) s (end $(date +%T))"
grep -E "error:|^FAILED|undefined (reference|symbol)" "$RES/inkr2.build.out" | head -20 | cut -c1-240
tail -3 "$RES/inkr2.build.out"
[ $rc -eq 0 ] || fail 7 "the strata-inkling build failed rc=$rc; the previous binary is $BIN.before-r2"
[ -x "$BIN" ] || fail 7 "$BIN missing after the build"
[ "$BIN" -nt "$BIN.before-r2" ] || fail 7 "$BIN is not newer than the kept binary: nothing was rebuilt"
sha256sum "$BIN" | tee "$RES/inkr2-after.sha256"
ls -l --time-style=+%F_%T "$BIN" | cut -c1-120
timeout -k 10 60 "$BIN" --version 2>&1 | head -3
# the host unit test, when the build dir has tests ON (optional: not a failure when the target is absent)
if "$CM" --build "$D/build-p24" --target help 2>/dev/null | grep -q "ink_hip_port1_test"; then
  nice -n 10 "$CM" --build "$D/build-p24" -j8 --target ink_hip_port1_test > "$RES/inkr2.test.build.out" 2>&1 && {
    t=$(find "$D/build-p24" -name ink_hip_port1_test -type f | head -1); [ -n "$t" ] && { "$t" > "$RES/inkr2-test.txt" 2>&1 && echo "ink_hip_port1_test: ok" || { cat "$RES/inkr2-test.txt"; fail 8 "ink_hip_port1_test failed"; }; }; }
fi
# the proof line exists in the binary (strings), so an arm that prints none did not run its switch
s="32 MoE w2+reduce+ShortConv+add=%d"
grep -q "$s" "$BIN" && echo "proof string present: $s" || fail 7 "proof string '$s' not in the binary"
echo "0" > "$RES/inkr2make.rc"
echo "INKR2MAKE_DONE rc=0"
