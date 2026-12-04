# wbg_common.sh - sourced by wbg_qg.sh / wbg_tg.sh AFTER the env file (which sets D and cds to p24wt).  POSIX sh, safe under `sh -u`.  NOT RUN on the box.
# Overrides (stub dry-run): WBG_ENVFILE (default $D_REAL/env-p24.sh), WBG_DATA, WBG_NVME, WBG_EXE, WBG_FLOOR_GIB (25), WBG_ARMS (default ref,ecap,wb30).
R=$D/results
W=$D/wbg
DATA=${WBG_DATA:-/home/dan/clone-of-d/Strata-data}
NVME=${WBG_NVME:-/home/dan/clone-of-d}
EXE=${WBG_EXE:-$D/build-q20/strata}
FLOOR=${WBG_FLOOR_GIB:-25}
ARMS=${WBG_ARMS:-ref,ecap,wb30}
SHARD=$DATA/models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
mkdir -p "$R" "$R/wbg-gates" 2>/dev/null
# wbg_fail LABEL RC MSG : write results/LABEL.rc + a stdout line, exit RC
wbg_fail() { echo "ERROR $1: $3" > "$R/$1.stdout"; echo "$2" > "$R/$1.rc"; echo "$1 DONE rc=$2"; exit "$2"; }
free_gib() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc 0-9; }
# wbg_pack PACK -> TAG SPEC_SRC; Q2_0 needs the real shard and runs without CAP, IQ3_S exports CAP=58G (the arena scope of the iq3 stages)
wbg_pack() {
  case "$1" in
    q20)  TAG=q20;  SPEC_SRC=$W/wbg-q20-spec.json;  NEED_SHARD=1; unset CAP;;
    iq3s) TAG=iq3s; SPEC_SRC=$W/wbg-iq3s-spec.json; NEED_SHARD=0; CAP=58G; export CAP;;
    *) echo "usage: $0 q20|iq3s"; exit 2;;
  esac
  unset STRATA_RAM_KEEP_GIB          # every arm sets its own keep (iq3s: 2) or none (q20: engine default); capped.sh's keep only feeds its tier guess
}
# wbg_guards LABEL : exe, spec, shard, disk floor, tools of the gate tree (cwd = the p24wt tree after the env file)
wbg_guards() {
  [ -x "$EXE" ] || wbg_fail "$1" 2 "missing executable $EXE (the q20r2make build)"
  [ -f "$SPEC_SRC" ] || wbg_fail "$1" 2 "missing $SPEC_SRC"
  [ -f "$W/wbg_spec.py" ] && [ -f "$W/wbg_summary.py" ] || wbg_fail "$1" 2 "missing $W/wbg_spec.py or wbg_summary.py"
  if [ "$NEED_SHARD" = 1 ]; then
    [ ! -L "$SHARD" ] && [ -f "$SHARD" ] || wbg_fail "$1" 2 "Q2_0 shard missing or a symlink to the HDD (stage wbgret not done, or another window parked it)"
  fi
  f=$(free_gib "$NVME"); [ "${f:-0}" -ge "$FLOOR" ] || wbg_fail "$1" 3 "free space ${f:-?} GiB on $NVME < $FLOOR GiB floor"
}
