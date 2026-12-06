#!/bin/sh
# learn-profile.v1.sh - the learned-profile stage of spec 617 (arm plus-learned-profile).  Box job, idle box only, NOT RUN yet.
# Starts ONE engine by hand with the GEN stdin protocol (learn_profile_driver.py, same protocol as terminal/tools/force_check.py), sends 24 edit-like
# (a ~2,000-token code slice + an edit instruction, 128 new tokens) and 12 short chat turns, then QUIT, so `--expert-profile-save <OUT>
# --expert-profile-save-every 0` writes the profile.  Engine command line (printed by the driver as ENGINE COMMAND):
#   $EXE --serve <the stock v0.2.23 preset's args: --pack .. --native .. --ple-gguf .. --expert-profile <REPO>/terminal/data/expert-profile.bin --expert-cache auto
#   --prefill auto --spec 4 --spec-min-p 0.5 --mtp .. --max-context 131072 --kv int8 --kv-resident 32768> --expert-profile-save $OUT --expert-profile-save-every 0
#   env: the preset's STRATA_HIPBLASLT_TUNING, LD_LIBRARY_PATH=$ROCM/lib, HIP_VISIBLE_DEVICES=0 (no other STRATA_* variable)
# Parameters (environment): LT (default /home/dan/clone-of-d/pancake-box/leads-test), EXE (default $LT/build-prefill/strata), ROCM (default the resolved ROCm root),
#   OUT (default $LT/profiles/learned-edit.bin: the path spec 617's plus-learned-profile arm reads with --expert-profile), PY (default the harness python of the box,
#   /home/dan/clone-of-d/Strata-win/.venv/bin/python, else python3).
# Time: NOT MEASURED; the engine load (about 5 min, pack at ~1 GiB/s) + 36 turns of 2K-token reads and 128-token decodes: plan 15 min.
# Writes $OUT, $OUT.receipt.json and $OUT.engine.log only.  Ends with LEARN_PROFILE_DONE (or ERROR ...).
LT=${LT:-/home/dan/clone-of-d/pancake-box/leads-test}
EXE=${EXE:-$LT/build-prefill/strata}
. "$(dirname "$0")/../rocm_root.sh"   # STRATA_ROCM_ROOT, else the highest /opt/rocm/core-X.Y; one line + exit 3 when unusable
ROCM=${ROCM:-$STRATA_ROCM_ROOT}
OUT=${OUT:-$LT/profiles/learned-edit.bin}
PY=${PY:-/home/dan/clone-of-d/Strata-win/.venv/bin/python}
[ -x "$PY" ] || PY=python3
HERE=$(cd "$(dirname "$0")" && pwd)
[ -x "$EXE" ] || { echo "ERROR learn-profile: no engine at $EXE"; exit 2; }
if pgrep -f "[n]inja|[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof" >/dev/null 2>&1; then echo "ERROR learn-profile: the box is busy: not starting"; exit 2; fi
mkdir -p "$(dirname "$OUT")"
"$PY" "$HERE/learn_profile_driver.py" --exe "$EXE" --out "$OUT" --rocm "$ROCM" || { echo "ERROR learn-profile: the driver failed (log $OUT.engine.log)"; exit 3; }
ls -l "$OUT"
echo "LEARN_PROFILE_DONE"
