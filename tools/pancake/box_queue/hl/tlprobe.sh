#!/bin/sh
# tlprobe.sh - READ-ONLY plan check of the tailgate scripts against the REAL box tools: runs every gate script in TL_DRYONLY mode (guards, spec cut, fill-set prep, the real tools' own --dry-run) and tl_speed.sh --check.
# Starts NO engine, NO server, no GPU; writes only under $P (a new scratch directory); touches no stage state and not stages.txt.
# !! The tools' command lines contain the waiter's gate words (quality / task gate): run this ONLY while the box is idle or the waiter is paused (LEADS_PAUSE), never beside a running stage: it can trip the busy check.
# Needs in $P/tailgate: the files of box/tailgate/ (scp'd copies; nothing is installed under $D/tailgate).  Run: sh $D/hl/tlprobe.sh
D=/home/dan/clone-of-d/pancake-box/leads-test
P=$D/hl/tlprobe
mkdir -p $P/res $P/data/models/Q2_0 || exit 1
[ -f $P/tailgate/tl_qg.sh ] || { echo "copy box/tailgate/* to $P/tailgate first"; exit 2; }
echo x > $P/data/models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf     # a fake REAL shard so the speed guard passes (the real one is a symlink to the HDD while parked)
export TL_W=$P/tailgate TL_RESULTS=$P/res TL_DRYONLY=1 TL_ENVFILE=$D/env-p24.sh
for x in "tl_qg.sh iq3s" "tl_qg.sh iq2xs" "tl_tg.sh iq3s" "tl_tg.sh iq2xs" "tl_tg.sh iq3s history" "tl_tg.sh iq2xs history"; do
  echo "=== $x (all six arms)"
  TL_ARMS=ref,ecap,tail7,tail6,tail5,tail4 sh -u $P/tailgate/$x 2>&1 | tail -8
done
echo "=== tl_speed.sh --check (fake shard, real exe / abtest tool / spec check)"
TL_DATA=$P/data sh -u $P/tailgate/tl_speed.sh --check 2>&1 | tail -4
echo "=== proof regexes against the engine logs of the dmqg stage (retro check, read-only)"
for a in ref-a ecap tail7 tail4; do
  arm=${a%-a}; f=$D/results/dmqg/$a.tsv.engine.log
  [ -f "$f" ] && { echo "-- $arm"; python3 $P/tailgate/tl_summary.py proof iq2xs qg $arm "$f" | tail -4; }
done
echo "TLPROBE_DONE (files in $P; delete the directory when read)"
