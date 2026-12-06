#!/bin/sh
# ink_p24_restore.sh (stage p24restore): puts $D/p24wt back on the head it had before the failed inkport1make moved it (results/ink/inkport1-prev-head.txt = 8aa1611e6, branch posguard).
# WHY: inkport1make did `git checkout -f --detach inkport1` in p24wt (HEAD a36a9ceead1, the box variant of ink-port1 whose engine/CMakeLists.txt registers ink_hip_port1_test twice): until it is
# moved back, EVERY build in build-p24 (CMake regeneration fails) and every Qwen / Q2_0 stage that reads p24wt's tracked bench specs / tools sees the wrong tree.  The shipped Inkling binary is NOT affected.
# Safe: plain `git checkout --detach` (no -f: refuses on a collision with an untracked file, rc 4), only when HEAD is exactly the broken one or the recorded previous head, only when no tracked file is modified.
# Does not touch untracked files, build dirs, branches, or the inkport1 branch (kept for the record).  Idempotent.  Last line: P24RESTORE_DONE rc=N.   NOT RUN.
D=/home/dan/clone-of-d/pancake-box/leads-test
W=$D/p24wt; RES=$D/results/ink; PREV=$(head -1 $RES/inkport1-prev-head.txt 2>/dev/null)
fail() { echo "ERROR p24restore: $2"; echo "P24RESTORE_DONE rc=$1"; exit "$1"; }
[ -n "$PREV" ] || fail 2 "no $RES/inkport1-prev-head.txt"
git -C $W cat-file -e "$PREV" 2>/dev/null || fail 2 "previous head $PREV is not in the repo"
HEAD=$(git -C $W rev-parse HEAD)
case "$HEAD" in "$PREV"*) echo "p24wt already at $PREV"; echo "P24RESTORE_DONE rc=0"; exit 0;; esac
case "$HEAD" in a36a9ceead1*) ;; *) fail 3 "p24wt HEAD is $HEAD: neither the previous head nor the broken a36a9ceead1: not touching it";; esac
D2=$(git -C $W status --porcelain --untracked-files=no | head -3); [ -z "$D2" ] || fail 3 "tracked files of p24wt are modified: $D2"
if pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[r]eplay_turns.py|[c]test" >/dev/null 2>&1; then fail 3 "an engine / test is running: not moving p24wt"; fi
git -C $W checkout -q --detach "$PREV" || fail 4 "checkout failed (collision with an untracked file?)"
git -C $W log --oneline -1
[ "$(grep -c 'add_executable(ink_hip_port1_test' $W/engine/CMakeLists.txt)" = 0 ] || fail 5 "the restored tree still registers ink_hip_port1_test"
echo "P24RESTORE_DONE rc=0"
