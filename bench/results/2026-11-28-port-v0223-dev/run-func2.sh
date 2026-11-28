#!/bin/sh
cd /home/dan/auto-runs/port0223/func2 || exit 1
PY=/home/dan/clone-of-d/src/Strata-win/.venv/bin/python
one() { label=$1; variant=$2; echo "START $label $(date +%T)"; $PY -B smoke2.py $variant $label > $label.stdout 2>&1; echo "END $label rc=$? $(date +%T)"; sleep 45; }
one stock-plain stock
one port-unset port
SMOKE_ENV='{"STRATA_TURN_TIMING":"1","STRATA_PARSE_CACHE":"1","STRATA_GRAMMAR_EXT":"all","STRATA_PREFILL_TYPING":"1","STRATA_PLE_ADMIT_GATHER":"1","STRATA_PROMPT_TAIL":"1","STRATA_PREFILL_NO_TAIL_CHUNK":"1","STRATA_TRACE":"1"}' one port-features port
SMOKE_EXTRA_ARGS='["--lookup-max-t","12"]' one stock-lookup12 stock
echo FUNC2_DONE
