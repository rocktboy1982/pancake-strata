# tfa_common.sh - sourced by the tfa-* stage scripts (transfer program, phase A).  POSIX sh, safe under `sh -u`.  NOT RUN on the box.
# Overrides for the stub dry-run: TFA_D (leads-test dir), TFA_NVME (nvme root), TFA_HDD (hdd root), TFA_DATA (Strata-data dir).
D=${TFA_D:-/home/dan/clone-of-d/pancake-box/leads-test}
NVME=${TFA_NVME:-/home/dan/clone-of-d}
HDD=${TFA_HDD:-/mnt/hdd1}
DATA=${TFA_DATA:-/home/dan/clone-of-d/Strata-data}
T=$D/tfa
R=$D/results
S=$D/state-tfa
mkdir -p "$R" "$S" 2>/dev/null
say() { echo "$(date '+%F %T') $*"; }
# fail NAME RC MSG : write results/NAME.rc, print the DONE line, exit RC
fail() { say "ERROR $1: $3"; echo "$2" > "$R/$1.rc"; echo "$1 DONE rc=$2"; exit "$2"; }
free_gib() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc 0-9; }
free_bytes() { df -B1 --output=avail "$1" 2>/dev/null | tail -1 | tr -dc 0-9; }
# need_free NAME PATH GIB
need_free() { f=$(free_gib "$2"); [ "${f:-0}" -ge "$3" ] || fail "$1" 3 "free space on $2 is ${f:-?} GiB < $3 GiB floor"; }
need_file() { [ -f "$2" ] || fail "$1" 2 "missing file $2"; }
need_bin() { [ -x "$2" ] || fail "$1" 2 "missing executable $2"; }
# the waiter's own busy patterns (a foreign GPU/test process): refuse to start next to one (the waiter gates stages anyway; this is for hand runs)
busy_now() { pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[t]une_hipblaslt" >/dev/null 2>&1; }
