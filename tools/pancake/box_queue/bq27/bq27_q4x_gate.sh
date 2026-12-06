#!/bin/sh
# bq27_q4x_gate.sh - stage nbmake-q4x-102 (box-queue agent 2026-12-06).  Stage nbmake-q4x-102 right after q4xmk; refuses unless results/q4xmk.rc is 0.
# Makes the Qwen4 package build usable by the 10.2 shim nb102/rd_run_x.sh: env file env-q4x-102.sh (nb_env_x.sh, text substitution of the 10.2 env) + the gate results/nbmake-q4x-102.rc (0) and the head line.
# Refuses (rc 2) when the binary is missing or the env file cannot be written.  Never deletes anything.  Last line BQ27_Q4X_GATE_DONE rc=N.
set -u
D=/home/dan/clone-of-d/pancake-box/leads-test; R=$D/results
[ "$(cat "$R/q4xmk.rc" 2>/dev/null)" = 0 ] || { echo "BQ27_Q4X_GATE_DONE rc=2 (results/q4xmk.rc is not 0)"; exit 2; }
[ -x "$D/build-q4x-102/strata" ] || { echo "BQ27_Q4X_GATE_DONE rc=2 (no build-q4x-102 binary)"; exit 2; }
sh "$D/nb102/nb_env_x.sh" q4x-102 || { echo "BQ27_Q4X_GATE_DONE rc=2 (nb_env_x.sh failed)"; exit 2; }
git -C "$D/q4xwt" log --oneline -1 > "$R/nbmake-q4x-head.txt"
echo 0 > "$R/nbmake-q4x-102.rc"
echo "BQ27_Q4X_GATE_DONE rc=0 (env-q4x-102.sh written, gate nbmake-q4x-102.rc = 0)"
