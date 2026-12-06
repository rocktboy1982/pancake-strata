#!/bin/sh
# ink_fuse_make.sh (stage inkfusemake): the Inkling engine with the ink-fuse switch STRATA_INK_DEC_FUSE (exact decode launch-reduction fusions, default 0), built into build-p24.
# Box job, NOT RUN (PC session 2026-12-03).  Modelled on ink_port1_make.sh.  Source: bundle ink-fuse.bundle = ink-port1 (3912ec74a) .. ink-fuse (the ink-fuse commits only).
# Needs on the box: $IK/ink-fuse.bundle, $IK/ink_common.sh, $D/wt, $D/p24wt, $D/build-p24 (configured, STRATA_BUILD_INKLING=ON), and the commit 3912ec74a in $D/wt (the inkport1make stage fetched it).
# p24wt is moved to the ink-fuse commit (detached) and the single target strata-inkling is rebuilt: the Qwen binary build-p24/strata is NOT touched.  To go back:
#   git -C $D/p24wt checkout --detach <previous head> (recorded in results/ink/inkfuse-prev-head.txt).
# Keeps the previous Inkling binary as build-p24/src/inkling2/strata-inkling.before-fuse (never overwritten by a second run).  Last line: INKFUSEMAKE_DONE rc=N.
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/ink_common.sh
fail() { echo "ERROR inkfusemake: $2"; echo "$1" > "$RES/inkfusemake.rc"; echo "INKFUSEMAKE_DONE rc=$1"; exit "$1"; }
CM=/home/linuxbrew/.linuxbrew/bin/cmake
[ -f "$IK/ink_common.sh" ] || fail 2 "$IK/ink_common.sh missing (baseline package not copied)"
[ -f "$IK/ink-fuse.bundle" ] || fail 2 "$IK/ink-fuse.bundle missing"
[ -d "$D/wt" ] || fail 2 "$D/wt missing"
[ -d "$WT" ] || fail 2 "$WT (p24wt) missing: run p24make first"
[ -f "$D/build-p24/build.ninja" ] || fail 2 "$D/build-p24 is not a configured build dir"
[ -x "$BIN" ] || fail 2 "$BIN missing (run the inkbuild stage first)"
if pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof|[s]trata-inkling" >/dev/null 2>&1; then fail 3 "the box is busy (engine / test / tuner running): not starting"; fi
f=$(free_bytes "$D"); [ "$f" -gt 31000000000 ] || fail 3 "free disk $((f / 1000000000)) GB: under the 30 GB floor plus margin"
cd "$D/wt" || fail 2 "cd $D/wt"
git cat-file -e 3912ec74a 2>/dev/null || fail 4 "3912ec74a (ink-port1 head) is not in $D/wt: run the inkport1make stage first"
B=$IK/ink-fuse.bundle
git bundle verify "$B" > "$RES/inkfuse-bundle-verify.txt" 2>&1 || { cat "$RES/inkfuse-bundle-verify.txt"; fail 4 "bundle verify failed ($B)"; }
git fetch -q -f "$B" "ink-fuse:refs/heads/inkfuse" || fail 5 "bundle fetch failed"
[ -s "$RES/inkfuse-prev-head.txt" ] || git -C "$WT" rev-parse HEAD > "$RES/inkfuse-prev-head.txt"
git -C "$WT" checkout -q -f --detach inkfuse || fail 5 "checkout inkfuse in p24wt failed"
git -C "$WT" log --oneline -1 | tee "$RES/inkfuse-head.txt"
for x in engine/src/inkling2/hip/ink_hip_decfuse.hip.h engine/src/inkling2/hip/ink_hip_port1.h engine/tests/core/ink_hip_port1_test.cpp; do [ -f "$WT/$x" ] || fail 5 "$x not in the checked-out tree"; done
[ -x "$BIN.before-fuse" ] || cp -p "$BIN" "$BIN.before-fuse" || fail 6 "cannot keep the previous binary"
sha256sum "$BIN.before-fuse" > "$RES/inkfuse-before.sha256"
echo "build start $(date +%T)"; T0=$(date +%s)
nice -n 10 "$CM" --build "$D/build-p24" -j8 --target strata-inkling > "$RES/inkfuse.build.out" 2>&1
rc=$?
echo "BUILD_RC=$rc duration $(( $(date +%s) - T0 )) s (end $(date +%T))"
grep -E "error:|^FAILED|undefined (reference|symbol)" "$RES/inkfuse.build.out" | head -20 | cut -c1-240
tail -3 "$RES/inkfuse.build.out"
[ $rc -eq 0 ] || fail 7 "the strata-inkling build failed rc=$rc; the previous binary is $BIN.before-fuse"
[ -x "$BIN" ] || fail 7 "$BIN missing after the build"
[ "$BIN" -nt "$BIN.before-fuse" ] || fail 7 "$BIN is not newer than the kept binary: nothing was rebuilt"
sha256sum "$BIN" | tee "$RES/inkfuse-after.sha256"
ls -l --time-style=+%F_%T "$BIN" | cut -c1-120
timeout -k 10 60 "$BIN" --version 2>&1 | head -3
# the host unit test, when the build dir has tests ON (optional: not a failure when the target is absent)
if "$CM" --build "$D/build-p24" --target help 2>/dev/null | grep -q "ink_hip_port1_test"; then
  nice -n 10 "$CM" --build "$D/build-p24" -j8 --target ink_hip_port1_test > "$RES/inkfuse.test.build.out" 2>&1 && {
    t=$(find "$D/build-p24" -name ink_hip_port1_test -type f | head -1); [ -n "$t" ] && { "$t" > "$RES/inkfuse-test.txt" 2>&1 && echo "ink_hip_port1_test: ok" || { cat "$RES/inkfuse-test.txt"; fail 8 "ink_hip_port1_test failed"; }; }; }
fi
# the proof line exists in the binary (strings), so an arm that prints none did not run its switch
s="STRATA_INK_DEC_FUSE=%u: exact decode fusions on"
grep -q "$s" "$BIN" && echo "proof string present: $s" || fail 7 "proof string '$s' not in the binary"
echo "0" > "$RES/inkfusemake.rc"
echo "INKFUSEMAKE_DONE rc=0"
