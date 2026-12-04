#!/bin/sh
# tfa_dl_wait.sh KEY... : waits (polling every 30 s, at most TFA_DL_WAIT_S = 5400 s) until state-tfa/dl-KEY.done exists for every KEY; rc 6 when the detached queue ended without it. NOT RUN.
. "${TFA_COMMON:-$(dirname "$0")/tfa_common.sh}"
ST=tfa-dl-wait
MAXS=${TFA_DL_WAIT_S:-5400}; t=0
while :; do
  all=1; for k in "$@"; do [ -f "$S/dl-$k.done" ] || all=0; done
  [ $all = 1 ] && break
  if [ -f "$S/dlq.finished" ]; then
    for k in "$@"; do [ -f "$S/dl-$k.done" ] || fail $ST 6 "the download queue finished but $k has no done marker: read results/tfa-dl-$k.log"; done
  fi
  if [ -f "$S/dlq.pid" ] && ! kill -0 "$(cat "$S/dlq.pid")" 2>/dev/null && [ ! -f "$S/dlq.finished" ]; then fail $ST 6 "the detached download queue is dead without finishing: read results/tfa-dlq.log"; fi
  [ $t -lt "$MAXS" ] || fail $ST 7 "timeout after $MAXS s"
  sleep "${TFA_POLL_S:-30}"; t=$((t + ${TFA_POLL_S:-30}))
done
echo 0 > "$R/$ST.rc"; say "$ST all done"; echo "$ST DONE rc=0"; exit 0
