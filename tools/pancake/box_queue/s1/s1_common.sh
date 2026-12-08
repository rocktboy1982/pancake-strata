# s1_common.sh - sourced by the stage-1 screen scripts (s1_*.sh).  POSIX sh, safe under `sh -u`.  PC-written 2026-12-04, NOT RUN on the box.
# Overrides (stub dry-run / probes ONLY; the real stages never set them): S1_D (leads-test dir), S1_W (this dir), S1_R (results), S1_NVME, S1_DATA, S1_FLOOR_GIB.
D=${S1_D:-/home/dan/clone-of-d/pancake-box/leads-test}
W=${S1_W:-$D/s1}
R=${S1_R:-$D/results}
NVME=${S1_NVME:-/home/dan/clone-of-d/Strata-data}
DATA=${S1_DATA:-/home/dan/clone-of-d/Strata-data}
FLOOR=${S1_FLOOR_GIB:-25}
mkdir -p "$R" 2>/dev/null
say() { echo "$(date '+%F %T') $*"; }
# s1_fail LABEL RC MSG : write results/LABEL.rc + a stdout line + the DONE line, exit RC   (nothing is deleted or overwritten)
s1_fail() { echo "ERROR $1: $3" >> "$R/$1.stdout"; echo "$2" > "$R/$1.rc"; echo "$1 DONE rc=$2: $3"; exit "$2"; }
free_gib() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc 0-9; }
need_free() { f=$(free_gib "$2"); [ "${f:-0}" -ge "$FLOOR" ] || s1_fail "$1" 3 "free space ${f:-?} GiB on $2 < $FLOOR GiB floor"; }
