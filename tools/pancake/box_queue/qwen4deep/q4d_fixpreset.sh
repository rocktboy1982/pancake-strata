#!/bin/sh
# q4d_fixpreset.sh (stage q4dpreset): make the queued nbft-q4-* stages startable.  PC-written 2026-12-05, NOT RUN.
# MEASURED 2026-12-05 16:30 (read-only ls): results/q4/q4-preset-bf16.json does NOT exist.  ft_run.sh (q4 slices) refuses with rc 2 when it is missing ("the Qwen4 preset is missing (stage q4proof writes it)"),
# but q4proof wrote q4/gen/q4-preset-proof-bf16.json and q4base wrote q4/gen/q4-preset-base-bf16.json.  This stage copies the base preset (spec 1802's: exe build-q4l-102, uniform profile, K=3, --max-context 73728)
# to the path ft_run.sh reads.  Idempotent; an existing different file is kept as .bak-STAMP.  No GPU, no engine.  rc: 0 | 2 inputs.  Last line Q4DPRESET_DONE rc=N.
set -u
STAGE=q4dpreset
. "${Q4D_Q:-${Q4D_D:-/home/dan/clone-of-d/pancake-box/leads-test}/q4d}/q4d_common.sh"
need_rc q4proof
ROUTE=$(cat "$Q/mtp_route.txt" 2>/dev/null); case "$ROUTE" in bf16|sc) :;; *) say "ERROR no valid $Q/mtp_route.txt"; finish 2;; esac
SRC=$Q/gen/q4-preset-base-$ROUTE.json; [ -f "$SRC" ] || { say "ERROR no $SRC"; finish 2; }
DST=$R/q4/q4-preset-$ROUTE.json
[ "$ROUTE" = bf16 ] || { say "ERROR ft_run.sh reads q4-preset-bf16.json: route $ROUTE is not supported by this fix"; finish 2; }
if [ -f "$DST" ] && cmp -s "$SRC" "$DST"; then say "already in place: $DST"; finish 0; fi
[ -f "$DST" ] && cp -p "$DST" "$DST.bak-$(date +%Y%m%d-%H%M%S)"
cp -p "$SRC" "$DST.tmp" && mv "$DST.tmp" "$DST" || { say "ERROR copy"; finish 2; }
say "wrote $DST from $SRC ($(wc -c < "$DST") bytes)"
finish 0
