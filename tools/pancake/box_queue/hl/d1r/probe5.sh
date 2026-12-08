#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
grep -n "^say\|^finish\|NR=\|^busy" $D/nb/nb_common.sh | cut -c1-220
