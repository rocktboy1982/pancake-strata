#!/bin/sh
# read-only; greps read each file through a redirect so no tool file name is in any command line
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/p24wt || exit 1
echo "== GiB of experts in RAM"; grep -rn -F "GiB of experts in RAM" engine/src/core engine/src/program 2>/dev/null | cut -c1-300 | head -3
echo "== configs"; ls configs/pancake | grep -i -E "qwen36|ornith"
cd tools/pancake || exit 1
for f in *.py; do
  grep -q -E -- "regime-all" < "$f" && echo "regime-all: $f"
  grep -q -E -- "'--fill'" < "$f" && echo "--fill: $f"
  grep -q -E -- "'--near-tie'" < "$f" && echo "--near-tie: $f"
  grep -q -E -- "'--no-base-repeat'" < "$f" && echo "--no-base-repeat: $f"
  grep -q -E -- "'--tasks-only'" < "$f" && echo "--tasks-only: $f"
  grep -q -E -- "'--arms'" < "$f" && echo "--arms: $f"
  grep -q -E "environ.*CAP|CAP=" < "$f" && echo "CAP use: $f"
done
