#!/bin/sh
# pancake-strata on upstream v0.2.24: serve Qwen3.8-Flash-Next IQ2_XS on the HIP build (RX 7900 XT, gfx1100, ROCm (resolved root)).
#   ./run-pancake-v0224.sh [stock|pancake-exact|pancake|iq3|iq3-ecap] [-n]
#   pancake-exact (default)  configs/pancake/flashnext-iq2_xs-v0224-pancake-exact-hip.json: stock plus the exact tier settings (SWAPS_AUTO,
#                   PROMPT_TAIL W64, KMISS 2,4, --adapt-every 1 --adapt-swaps 32); output equals stock.
#   stock           configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json: plain upstream (the file name still says v0223).
#   pancake         configs/pancake/flashnext-iq2_xs-v0224-pancake-hip.json: the tuned stack = pancake-exact plus the LOSSY
#                   speculative-window cap STRATA_VERIFY_ECAP=0 / MIN_ROWS 5 (edit +92% cold / +40% warm on v0.2.24; the quality
#                   gates were not rerun on v0.2.24), opt-in until they are.  The same profiles: terminal/setup.py --profile NAME
#                   (setup applies pancake-exact by default on this setup, --profile stock opts out).
#   iq3             EXPERIMENTAL, never the default: configs/pancake/flashnext-iq3_s-v0224-pancake-iq3-hip.json = Qwen3.8-Flash-Next IQ3_S in
#                   ARENA mode, EXACT (STRATA_RAM_KEEP_GIB=2, STRATA_ADAPT_OVERLAP=1, the exact tier stack of bench spec 1123; no lossy switch).
#                   Gates passed: token forcing class A, history task gate PASS; experimental until a second pair.
#                   Needs >= 62 GB RAM (it refuses to start below) and runs in a 58G memory scope (CAP=58G, capped.sh); NOCAP=1 is refused for it.
#                   Setup: terminal/setup.py --profile pancake-iq3.
#   iq3-ecap        EXPERIMENTAL, LOSSY: configs/pancake/flashnext-iq3_s-v0224-pancake-iq3-ecap-hip.json = iq3 plus the speculative-window cap
#                   STRATA_VERIFY_ECAP=0 / MIN_ROWS 5 (about -3 pts on the history task gate).  Same RAM and scope rules.
#                   Setup: terminal/setup.py --profile pancake-iq3-ecap.
#   -n              write the config, print the command, start nothing.
# Build first:
#   cmake -S engine -B build-hip -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
#         -DCMAKE_HIP_ARCHITECTURES=gfx1100 && cmake --build build-hip --target strata -j2
# Env: STRATA_DATA (default /home/dan/clone-of-d/Strata-data), PORT (8080), PANCAKE_PYTHON, NOCAP=1.
cd "$(dirname "$0")" || exit 1
REPO=$(pwd)
DATA=${STRATA_DATA:-/home/dan/clone-of-d/Strata-data}
VARIANT=pancake-exact
DRY=0
for a in "$@"; do
  case "$a" in
    stock|pancake-exact|pancake|iq3|iq3-ecap) VARIANT=$a ;;
    -n) DRY=1 ;;
    *) echo "usage: $0 [stock|pancake-exact|pancake|iq3|iq3-ecap] [-n]" >&2; exit 2 ;;
  esac
done
case "$VARIANT" in
  stock) PRESET="configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json" ;;
  iq3) PRESET="configs/pancake/flashnext-iq3_s-v0224-pancake-iq3-hip.json" ;;
  iq3-ecap) PRESET="configs/pancake/flashnext-iq3_s-v0224-pancake-iq3-ecap-hip.json" ;;
  *) PRESET="configs/pancake/flashnext-iq2_xs-v0224-$VARIANT-hip.json" ;;
esac
[ -f "$PRESET" ] || { echo "no preset $PRESET" >&2; exit 1; }
PY=${PANCAKE_PYTHON:-}
if [ -z "$PY" ]; then
  for p in "$REPO/terminal/.venv/bin/python" "$REPO/.venv/bin/python"; do
    [ -x "$p" ] && { PY=$p; break; }
  done
fi
PY=${PY:-python3}
CFG="$REPO/pancake-v0224-$VARIANT.json"
sed -e "s#<STRATA_DATA>#$DATA#g" -e "s#<REPO>#$REPO#g" "$PRESET" > "$CFG" || exit 1
. ./tools/pancake/rocm_root.sh   # STRATA_ROCM_ROOT, else the highest /opt/rocm/core-X.Y; one line + exit 3 when unusable
export LD_LIBRARY_PATH=$STRATA_ROCM_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export STRATA_TUNED_FLAGS=0   # the preset is the whole measured configuration: the server adds no per-hardware tuned flags
case "$VARIANT" in iq3|iq3-ecap)
  export CAP=${CAP:-58G}                      # the scope memory cap of the arena arm (capped.sh's default is 54G)
  export STRATA_RAM_KEEP_GIB=2                # capped.sh reads the keep from the shell environment; the config's env says the same to the engine
  if [ "$VARIANT" = iq3 ]; then
    echo "pancake: profile iq3 (experimental, 58 GB memory cap, needs >= 62 GB RAM; exact: output equals the exact stack; confirm with 'stock' to undo)" >&2
  else
    echo "pancake: profile iq3-ecap (experimental, LOSSY, 58 GB memory cap, needs >= 62 GB RAM; confirm with 'stock' to undo)" >&2
  fi
  ram=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo 2>/dev/null || echo 0)
  if [ "${ram:-0}" -lt 62 ] && [ "$DRY" = 0 ]; then
    echo "pancake: $VARIANT needs >= 62 GB RAM, this PC has ${ram:-0}: not started (use the pancake-exact setup on IQ2_XS, or the plain IQ3_S stack via terminal/setup.py)" >&2
    exit 1
  fi
  [ "${NOCAP:-0}" = 1 ] && { echo "pancake: $VARIANT must run in the $CAP scope (NOCAP=1 is not allowed for it)" >&2; exit 1; }
  ;;
esac
if [ "$DRY" = 1 ]; then
  echo "config: $CFG"
  echo "would run: $PY $REPO/terminal/serve/server.py --engine strata --config $CFG --port ${PORT:-8080}"
  exit 0
fi
[ -x "$REPO/build-hip/strata" ] || { echo "no engine $REPO/build-hip/strata (the build command is at the top of $0)" >&2; exit 1; }
# Linux memory tuning for the 33 GiB expert arena (tools/pancake/os_tune.sh)
[ "$(cat /proc/sys/vm/compact_unevictable_allowed 2>/dev/null || echo 0)" = 1 ] &&
  echo "pancake: tip - run 'sudo tools/pancake/os_tune.sh install' once (background memory compaction; prevents the" \
       "engine being killed while it loads on a long-up PC). 'tools/pancake/os_tune.sh' shows the state." >&2
# NOCAP=1: the caller already caps memory (a systemd unit with MemoryMax; capped.sh's systemd-run --scope would move
# the engine out of the unit's cgroup, so stop / restart would no longer reach it)
if [ "${NOCAP:-0}" = 1 ]; then
  # wait until the RAM of a previous run is given back, as capped.sh does
  for _ in $(seq 120); do [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -ge "${WAIT_GIB:-48}" ] && break; sleep 5; done
  export STRATA_RAM_KEEP_GIB="${STRATA_RAM_KEEP_GIB:-12}"
  exec "$PY" "$REPO/terminal/serve/server.py" --engine strata --config "$CFG" --port "${PORT:-8080}"
fi
exec "$REPO/tools/pancake/capped.sh" "$PY" "$REPO/terminal/serve/server.py" --engine strata --config "$CFG" --port "${PORT:-8080}"
