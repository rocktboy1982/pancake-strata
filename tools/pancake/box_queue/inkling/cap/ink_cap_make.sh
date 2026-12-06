#!/bin/sh
# ink_cap_make.sh (stage inkcapmake): the Inkling engine with the ink-cap switches (STRATA_INK_VERIFY_ECAP / _GQA_SHARED (+_GQA_SPLITS, _GQA_CHUNK) / _KV_INT8 / _DF2_KV_COST), built into build-p24.
# Box job, NOT RUN (PC session 2026-12-03).  Modelled on ink_port1_make.sh.  Source: bundle ink-cap.bundle = origin/positives (6545cfef1)..ink-cap (it carries the ink-port1 commits below it, which the
# baseline already made: fetching the bundle brings all of them).  If 6545cfef1 is not in $D/wt, ink-cap-box.bundle (the same commits cherry-picked onto the box's p24wt head ac2797d7d) is used when it exists.
# p24wt is moved to the ink-cap commit (detached); only the target strata-inkling is rebuilt (the Qwen binary is not touched).  The previous Inkling binary is kept once as strata-inkling.before-cap.
# Back: git -C $D/p24wt checkout --detach <head in results/ink/inkcap-prev-head.txt>.  Last line: INKCAPMAKE_DONE rc=N.
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/ink_common.sh
fail() { echo "ERROR inkcapmake: $2"; echo "$1" > "$RES/inkcapmake.rc"; echo "INKCAPMAKE_DONE rc=$1"; exit "$1"; }
CM=/home/linuxbrew/.linuxbrew/bin/cmake
[ -d "$D/wt" ] || fail 2 "$D/wt missing"
[ -d "$WT" ] || fail 2 "$WT (p24wt) missing"
[ -f "$D/build-p24/build.ninja" ] || fail 2 "$D/build-p24 is not a configured build dir"
[ -x "$BIN" ] || fail 2 "$BIN missing (run the inkbuild stage first)"
if pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof|[s]trata-inkling" >/dev/null 2>&1; then fail 3 "the box is busy: not starting"; fi
f=$(free_bytes "$D"); [ "$f" -gt 31000000000 ] || fail 3 "free disk $((f / 1000000000)) GB: under the 30 GB floor plus margin"
cd "$D/wt" || fail 2 "cd $D/wt"
if git cat-file -e 6545cfef1 2>/dev/null && [ -f "$IK/ink-cap.bundle" ]; then B=$IK/ink-cap.bundle; REF=ink-cap
elif [ -f "$IK/ink-cap-box.bundle" ] && git cat-file -e ac2797d7d 2>/dev/null; then B=$IK/ink-cap-box.bundle; REF=ink-cap-box
else fail 4 "no usable bundle: ink-cap.bundle needs 6545cfef1 in $D/wt, ink-cap-box.bundle needs ac2797d7d"; fi
git bundle verify "$B" > "$RES/inkcap-bundle-verify.txt" 2>&1 || { cat "$RES/inkcap-bundle-verify.txt"; fail 4 "bundle verify failed ($B)"; }
git fetch -q -f "$B" "$REF:refs/heads/inkcap" || fail 5 "bundle fetch failed"
[ -s "$RES/inkcap-prev-head.txt" ] || git -C "$WT" rev-parse HEAD > "$RES/inkcap-prev-head.txt"
git -C "$WT" checkout -q -f --detach inkcap || fail 5 "checkout inkcap in p24wt failed"
git -C "$WT" log --oneline -1 | tee "$RES/inkcap-head.txt"
for x in engine/src/inkling2/hip/ink_hip_cap.h engine/src/inkling2/hip/ink_hip_cap.hip.h engine/tests/core/ink_hip_cap_test.cpp; do [ -f "$WT/$x" ] || fail 5 "$x not in the checked-out tree"; done
[ -x "$BIN.before-cap" ] || cp -p "$BIN" "$BIN.before-cap" || fail 6 "cannot keep the previous binary"
sha256sum "$BIN.before-cap" > "$RES/inkcap-before.sha256"
echo "build start $(date +%T)"; T0=$(date +%s)
nice -n 10 "$CM" --build "$D/build-p24" -j8 --target strata-inkling > "$RES/inkcap.build.out" 2>&1
rc=$?
echo "BUILD_RC=$rc duration $(( $(date +%s) - T0 )) s (end $(date +%T))"
grep -E "error:|^FAILED|undefined (reference|symbol)" "$RES/inkcap.build.out" | head -20 | cut -c1-240
tail -3 "$RES/inkcap.build.out"
[ $rc -eq 0 ] || fail 7 "the strata-inkling build failed rc=$rc; the previous binary is $BIN.before-cap"
[ "$BIN" -nt "$BIN.before-cap" ] || fail 7 "$BIN is not newer than the kept binary: nothing was rebuilt"
sha256sum "$BIN" | tee "$RES/inkcap-after.sha256"
timeout -k 10 60 "$BIN" --version 2>&1 | head -3
# the host unit test (optional: the build dir may have tests off)
if "$CM" --build "$D/build-p24" --target help 2>/dev/null | grep -q "ink_hip_cap_test"; then
  nice -n 10 "$CM" --build "$D/build-p24" -j8 --target ink_hip_cap_test ink_hip_port1_test > "$RES/inkcap.test.build.out" 2>&1 && {
    for tn in ink_hip_cap_test ink_hip_port1_test; do
      t=$(find "$D/build-p24" -name $tn -type f | head -1); [ -n "$t" ] && { "$t" > "$RES/inkcap-$tn.txt" 2>&1 && echo "$tn: ok" || { cat "$RES/inkcap-$tn.txt"; fail 8 "$tn failed"; }; }
    done; }
fi
# the proof lines exist in the binary, so an arm that prints none did not run its switch
for s in "STRATA_INK_VERIFY_ECAP=%d (changes the output)" "STRATA_INK_GQA_SHARED=1: global-visit attention" "STRATA_INK_KV_INT8=1 (changes the output)" "STRATA_INK_DF2_KV_COST=%g:"; do
  grep -q -F "$s" "$BIN" && echo "proof string present: $s" || fail 7 "proof string '$s' not in the binary"
done
echo "0" > "$RES/inkcapmake.rc"
echo "INKCAPMAKE_DONE rc=0"
