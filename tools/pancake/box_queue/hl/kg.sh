#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -E '^gp-kvg-orn' stages.txt | cut -c1-330
echo ---; grep -n -E 'MODE|--mode|needle|AGREE|LENS|--lens|--len|--max|DEPTH' q36kv/kv_gate.sh | head -20 | cut -c1-200
echo ---; grep -n -E 'add_argument' pos27wt/terminal/tools/q36kv_gate.py 2>/dev/null | head -20 | cut -c1-180
ls q36kv/*.py 2>/dev/null | head
