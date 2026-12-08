#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
find results -maxdepth 1 -newermt '2026-12-06 04:50:00' \( -name '*.stdout' -o -name '*summary*' -o -name '*verdict*' -o -name '*report*' \) -printf '%TT %p\n' | sort | cut -c1-110
