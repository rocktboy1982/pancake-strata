# tl_common.sh - sourced by tl_qg.sh / tl_tg.sh AFTER the env file (which sets D and cds to p24wt).  POSIX sh, safe under `sh -u`.  NOT RUN on the box.
# Overrides (stub dry-run / probe): TL_RESULTS, TL_W, TL_DRYONLY=1 (qg / tg stop after the plan check, no engine), TL_ENVFILE, TL_DATA, TL_NVME, TL_EXE, TL_TREE, TL_FLOOR_GIB (25), TL_ARMS (default ref,ecap,tail7,tail4; optional tail6, tail5), TL_SETV2, TL_TASKS, TL_HIST.
# The tools (quality / task gate + the server of every arm) run from the dm-policy tree $D/dmwt = the tree that built build-dm and ran dmscreen / dmqg / dmtg; the exe of EVERY arm is $D/build-dm/strata.
R=${TL_RESULTS:-$D/results}        # TL_RESULTS / TL_W: probe overrides (tlprobe.sh writes into a scratch dir); the real stages never set them
W=${TL_W:-$D/tailgate}
TREE=${TL_TREE:-$D/dmwt}
DATA=${TL_DATA:-/home/dan/clone-of-d/Strata-data}
NVME=${TL_NVME:-/home/dan/clone-of-d}
EXE=${TL_EXE:-$D/build-dm/strata}
FLOOR=${TL_FLOOR_GIB:-25}
ARMS=${TL_ARMS:-ref,ecap,tail7,tail4}
SETV2=${TL_SETV2:-$D/p24wt/bench/quality/set-v2.json}
TASKS_DEFAULT=${TL_TASKS:-$D/p24wt/bench/tasks/default.json}
TASKS_HIST=${TL_HIST:-$D/gates-iq3s/repo-history.json}
mkdir -p "$R" "$R/tl-gates" 2>/dev/null
# tl_fail LABEL RC MSG : write results/LABEL.rc + a stdout line, exit RC
tl_fail() { echo "ERROR $1: $3" > "$R/$1.stdout"; echo "$2" > "$R/$1.rc"; echo "$1 DONE rc=$2"; exit "$2"; }
free_gib() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc 0-9; }
# tl_pack PACK -> TAG SPEC_SRC SHARD CAP : iq2xs = the dmscreen / dm gate stack (preset base config), iq3s = arena (CAP 58G, KEEP 2, OVERLAP 1)
tl_pack() {
  case "$1" in
    iq2xs) TAG=iq2xs; SPEC_SRC=$W/tl-iq2xs-spec.json; SHARD=$DATA/models/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf; PACKDIR=$DATA/packs/iq2_xs; unset CAP;;
    iq3s)  TAG=iq3s;  SPEC_SRC=$W/tl-iq3s-spec.json;  SHARD=$DATA/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf;  PACKDIR=$DATA/packs/iq3_s; CAP=58G; export CAP;;
    *) echo "usage: $0 iq2xs|iq3s"; exit 2;;
  esac
  unset STRATA_RAM_KEEP_GIB          # every arm sets its own keep (iq3s: 2) or none; capped.sh's keep only feeds its tier guess
}
# tl_guards LABEL : exe, spec, tools of the gate tree, packs, disk floor
tl_guards() {
  [ -f "$D/results/dmmake.rc" ] && grep -qx 0 "$D/results/dmmake.rc" || tl_fail "$1" 2 "results/dmmake.rc is not 0 (build-dm not built)"
  [ -x "$EXE" ] || tl_fail "$1" 2 "missing executable $EXE (stage dmmake)"
  [ -f "$SPEC_SRC" ] || tl_fail "$1" 2 "missing $SPEC_SRC"
  [ -f "$W/tl_spec.py" ] && [ -f "$W/tl_summary.py" ] || tl_fail "$1" 2 "missing $W/tl_spec.py or tl_summary.py"
  [ -d "$TREE/terminal/serve" ] && [ -f "$TREE/tools/pancake/quality_gate.py" ] && [ -f "$TREE/tools/pancake/task_gate.py" ] || tl_fail "$1" 2 "gate tools missing in $TREE"
  [ ! -L "$SHARD" ] && [ -f "$SHARD" ] || tl_fail "$1" 2 "pack shard $SHARD missing or a symlink to the HDD"
  [ -d "$PACKDIR" ] || tl_fail "$1" 2 "pack dir $PACKDIR missing"
  f=$(free_gib "$NVME"); [ "${f:-0}" -ge "$FLOOR" ] || tl_fail "$1" 3 "free space ${f:-?} GiB on $NVME < $FLOOR GiB floor"
}
