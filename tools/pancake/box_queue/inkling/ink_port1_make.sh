#!/bin/sh
# ink_port1_make.sh (stage inkport1make): the Inkling engine with the ink-port1 switches (STRATA_INK_SYNC_H2D / STRATA_INK_DEC_SPLITS / STRATA_INK_GFX11_FAST), built into build-p24.
# Box job, NOT RUN (PC session 2026-12-03).  Modelled on posguard_make.sh.  Source: bundle ink-port1.bundle = origin/positives (6545cfef1)..ink-port1 (5 commits).
# If 6545cfef1 is not in $D/wt, the alternative bundle ink-port1-box.bundle (ac2797d7d..ink-port1-box: the same code commits cherry-picked onto the v0.2.24 port head, same engine/src/inkling2 tree) is used.
# Needs on the box: $IK/ink-port1.bundle (and/or $IK/ink-port1-box.bundle), $IK/ink_common.sh (the baseline package), $D/wt, $D/p24wt, $D/build-p24 (configured, STRATA_BUILD_INKLING=ON).
# p24wt is moved to the ink-port1 commit (detached) and the single target strata-inkling is rebuilt: the Qwen binary build-p24/strata is NOT touched.  To go back: git -C $D/p24wt checkout --detach <previous head> (recorded in results/ink/inkport1-prev-head.txt).
# Keeps the previous Inkling binary as build-p24/src/inkling2/strata-inkling.before-port1 (never overwritten by a second run).  Last line: INKPORT1MAKE_DONE rc=N.
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/ink_common.sh
fail() { echo "ERROR inkport1make: $2"; echo "$1" > "$RES/inkport1make.rc"; echo "INKPORT1MAKE_DONE rc=$1"; exit "$1"; }
CM=/home/linuxbrew/.linuxbrew/bin/cmake
[ -f "$IK/ink_common.sh" ] || fail 2 "$IK/ink_common.sh missing (baseline package not copied)"
[ -d "$D/wt" ] || fail 2 "$D/wt missing"
[ -d "$WT" ] || fail 2 "$WT (p24wt) missing: run p24make first"
[ -f "$D/build-p24/build.ninja" ] || fail 2 "$D/build-p24 is not a configured build dir"
[ -x "$BIN" ] || fail 2 "$BIN missing (run the inkbuild stage first)"
if pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof|[s]trata-inkling" >/dev/null 2>&1; then fail 3 "the box is busy (engine / test / tuner running): not starting"; fi
f=$(free_bytes "$D"); [ "$f" -gt 31000000000 ] || fail 3 "free disk $((f / 1000000000)) GB: under the 30 GB floor plus margin"
cd "$D/wt" || fail 2 "cd $D/wt"
if git cat-file -e 6545cfef1 2>/dev/null && [ -f "$IK/ink-port1.bundle" ]; then
  B=$IK/ink-port1.bundle; REF=ink-port1
elif [ -f "$IK/ink-port1-box.bundle" ] && git cat-file -e ac2797d7d 2>/dev/null; then
  B=$IK/ink-port1-box.bundle; REF=ink-port1-box
else
  fail 4 "neither prerequisite is usable: ink-port1.bundle needs 6545cfef1 in $D/wt, ink-port1-box.bundle needs ac2797d7d and the file in $IK"
fi
git bundle verify "$B" > "$RES/inkport1-bundle-verify.txt" 2>&1 || { cat "$RES/inkport1-bundle-verify.txt"; fail 4 "bundle verify failed ($B)"; }
git fetch -q -f "$B" "$REF:refs/heads/inkport1" || fail 5 "bundle fetch failed"
[ -s "$RES/inkport1-prev-head.txt" ] || git -C "$WT" rev-parse HEAD > "$RES/inkport1-prev-head.txt"
git -C "$WT" checkout -q -f --detach inkport1 || fail 5 "checkout inkport1 in p24wt failed"
git -C "$WT" log --oneline -1 | tee "$RES/inkport1-head.txt"
for x in engine/src/inkling2/hip/ink_hip_port1.h engine/tests/core/ink_hip_port1_test.cpp; do [ -f "$WT/$x" ] || fail 5 "$x not in the checked-out tree"; done
grep -q "STRATA_INK_GFX11_FAST" "$WT/engine/src/inkling2/hip/ink_hip_strixhalo_cfg.hpp" || fail 5 "the gfx11 switch is not in the checked-out tree"
[ -x "$BIN.before-port1" ] || cp -p "$BIN" "$BIN.before-port1" || fail 6 "cannot keep the previous binary"
sha256sum "$BIN.before-port1" > "$RES/inkport1-before.sha256"
echo "build start $(date +%T)"; T0=$(date +%s)
nice -n 10 "$CM" --build "$D/build-p24" -j8 --target strata-inkling > "$RES/inkport1.build.out" 2>&1
rc=$?
echo "BUILD_RC=$rc duration $(( $(date +%s) - T0 )) s (end $(date +%T))"
grep -E "error:|^FAILED|undefined (reference|symbol)" "$RES/inkport1.build.out" | head -20 | cut -c1-240
tail -3 "$RES/inkport1.build.out"
[ $rc -eq 0 ] || fail 7 "the strata-inkling build failed rc=$rc; the previous binary is $BIN.before-port1"
[ -x "$BIN" ] || fail 7 "$BIN missing after the build"
[ "$BIN" -nt "$BIN.before-port1" ] || fail 7 "$BIN is not newer than the kept binary: nothing was rebuilt"
sha256sum "$BIN" | tee "$RES/inkport1-after.sha256"
ls -l --time-style=+%F_%T "$BIN" | cut -c1-120
timeout -k 10 60 "$BIN" --version 2>&1 | head -3
# the host unit test, when the build dir has tests ON (optional: not a failure when the target is absent)
if "$CM" --build "$D/build-p24" --target help 2>/dev/null | grep -q "ink_hip_port1_test"; then
  nice -n 10 "$CM" --build "$D/build-p24" -j8 --target ink_hip_port1_test > "$RES/inkport1.test.build.out" 2>&1 && {
    t=$(find "$D/build-p24" -name ink_hip_port1_test -type f | head -1); [ -n "$t" ] && { "$t" > "$RES/inkport1-test.txt" 2>&1 && echo "ink_hip_port1_test: ok" || { cat "$RES/inkport1-test.txt"; fail 8 "ink_hip_port1_test failed"; }; }; }
fi
# the proof lines exist in the binary (strings), so an arm that prints none did not run its switch
for s in "STRATA_INK_SYNC_H2D=1: per-batch descriptors" "STRATA_INK_DEC_SPLITS=" "STRATA_INK_GFX11_FAST=1: Strix Halo fast set"; do
  grep -q "$s" "$BIN" && echo "proof string present: $s" || fail 7 "proof string '$s' not in the binary"
done
echo "0" > "$RES/inkport1make.rc"
echo "INKPORT1MAKE_DONE rc=0"
