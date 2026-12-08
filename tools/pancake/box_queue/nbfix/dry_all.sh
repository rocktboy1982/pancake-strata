#!/bin/sh
# read-mostly: run the redirect shim in --dry-run for EVERY pending redirected stage line (no engine, no harness start): finds family-level shim refusals (like the llama-vk copy limit) before they fire.
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
while IFS='|' read -r nm qm cmd; do
  case "$nm" in ''|'#'*) continue;; esac
  [ -e state/$nm.done ] && continue
  [ -e state/$nm.failed ] && continue
  case "$cmd" in *nb102/rd_run.sh*) :;; *) continue;; esac
  c=$(printf '%s' "$cmd" | sed 's#nb102/rd_run.sh #nb102/rd_run.sh --dry-run #')
  out=$(sh -c "$c" 2>&1); rc=$?
  last=$(printf '%s\n' "$out" | tail -n 2 | tr '\n' ' ' | cut -c1-170)
  if [ $rc -eq 0 ]; then echo "PASS $nm"; else echo "FAIL $nm rc=$rc :: $last"; fi
done < stages.txt
