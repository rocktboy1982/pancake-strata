#!/bin/sh
# pyv.sh = the harness python of the box (the Strata-win venv) as a command without the venv path in a stage line (box-queue agent 2026-12-06).
exec /home/dan/clone-of-d/src/Strata-win/.venv/bin/python "$@"
