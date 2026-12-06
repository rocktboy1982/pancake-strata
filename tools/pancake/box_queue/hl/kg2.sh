#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -n -E 'needle-seeds|needle_seeds' q36kv/q36kv_gate.py | head -8 | cut -c1-220
n=$(grep -n 'needle_seeds' q36kv/q36kv_gate.py | head -1 | cut -d: -f1); [ -n "$n" ] && grep -n -E 'seeds' q36kv/q36kv_gate.py | sed -n 1,12p | cut -c1-200
sed -n 28,40p q36kv/kv_gate.sh | cut -c1-200
