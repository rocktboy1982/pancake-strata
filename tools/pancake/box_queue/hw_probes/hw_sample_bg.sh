#!/bin/sh
# READ-ONLY: starts the 1 Hz state sampler detached and returns at once (put it as a stage line BEFORE a decode stage). usage: sh hw_sample_bg.sh LABEL [SECONDS]
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}
L=${1:-bg}; S=${2:-1800}
setsid nohup sh $D/hl/hw_sample.sh "$L" "$S" > /dev/null 2>&1 < /dev/null &
echo "sampler started label=$L seconds=$S out=$D/results/hw-sample-$L.txt"
