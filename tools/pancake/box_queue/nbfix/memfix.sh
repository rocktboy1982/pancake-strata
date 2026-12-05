#!/bin/sh
# memfix.sh (stage nbmemfix-*): give the next engine start a clean memory state after a big copy/hash stage (the harness: 'server died before ready ... free RAM in 2 MiB blocks: 0-19 GiB: fix the machine first'):
# drop the page cache and compact memory through the EXISTING NOPASSWD /usr/bin/tee grant (no password, nothing else touched), log buddyinfo + free before/after.
D=/home/dan/clone-of-d/pancake-box/leads-test; LOG=$D/results/memfix.log
say() { echo "$(date '+%F %T') $*" >> $LOG; }
say "BEFORE: $(free -m | sed -n 2p | tr -s ' ') | order-9+ blocks (Normal): $(tail -n 1 /proc/buddyinfo | awk '{print $(NF-1), $NF}')"
sync
echo 3 | sudo -n /usr/bin/tee /proc/sys/vm/drop_caches > /dev/null && say "drop_caches 3 ok" || say "drop_caches FAILED"
echo 1 | sudo -n /usr/bin/tee /proc/sys/vm/compact_memory > /dev/null && say "compact_memory ok" || say "compact_memory FAILED"
sleep 20
say "AFTER: $(free -m | sed -n 2p | tr -s ' ') | order-9+ blocks (Normal): $(tail -n 1 /proc/buddyinfo | awk '{print $(NF-1), $NF}')"
exit 0
