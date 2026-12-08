# q4_common.sh - sourced by q4_dl.sh q4_make.sh q4_prep.sh q4_proof.sh q4_base.sh.  POSIX sh, safe under `sh -u`.  PC-written 2026-12-05, NOT RUN on the box.
# Overrides (stub tests ONLY; the real stages never set them): Q4_D (leads-test dir), Q4_HDDROOT, Q4_NVME, Q4_NVME_FLOOR_GIB, Q4_HDD_KEEP_GIB, Q4_TABLE, Q4_PY, Q4_RATE.
D=${Q4_D:-/home/dan/clone-of-d/pancake-box/leads-test}
Q=$D/q4                                   # this package
R=${Q4_R:-$D/results}
QR=$R/q4                                  # logs / summaries of the q4 stages
HDDROOT=${Q4_HDDROOT:-/mnt/hdd1/archive-pancake/models-new/qwen4-35b-a3b}   # the HDD archive convention of the box: /mnt/hdd1/archive-pancake/models-new/<name> (ornith-Q4_K_M lives there)
NVME=${Q4_NVME:-/home/dan/clone-of-d}     # the nvme mount (floor rule: 25 GiB free)
NVME_FLOOR=${Q4_NVME_FLOOR_GIB:-25}
HDD_KEEP=${Q4_HDD_KEEP_GIB:-30}           # owner rule: keep >= 30 GiB free on the HDD
PY=${Q4_PY:-/home/dan/clone-of-d/src/Strata-win/.venv/bin/python}
ROCM=/opt/rocm/core-10.2                  # owner decision 2026-12-05 02:45: every TEST on ROCm 10.2
TREE=$D/q4lwt                             # own worktree (v0.2.27 tag) - made by q4_make.sh
BDIR=$D/build-q4l-102                     # own build dir
EXE=$BDIR/strata
mkdir -p "$R" "$QR" 2>/dev/null
say() { echo "$(date '+%F %T') $*" | tee -a "$QR/${STAGE:-q4}.log"; }
finish() { echo "$1" > "$R/${STAGE:-q4}.rc"; say "${STAGE:-q4}_DONE rc=$1"; exit "$1"; }
free_gib() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc 0-9; }
need_nvme() { f=$(free_gib "$NVME"); [ "${f:-0}" -ge "$NVME_FLOOR" ] || { say "ERROR free space ${f:-?} GiB on $NVME < nvme floor $NVME_FLOOR GiB: refusing"; finish 3; }; }
# need_hdd GIB : the HDD must keep >= HDD_KEEP free AFTER writing GIB more
need_hdd() { f=$(free_gib "$HDDROOT_MNT"); [ "${f:-0}" -ge $(( $1 + HDD_KEEP )) ] || { say "ERROR HDD free ${f:-?} GiB < $1 GiB to write + keep $HDD_KEEP GiB: refusing"; finish 3; }; }
# the mount (or nearest existing parent) that holds HDDROOT: df must name an existing path
HDDROOT_MNT=$HDDROOT; while [ ! -d "$HDDROOT_MNT" ] && [ "$HDDROOT_MNT" != / ]; do HDDROOT_MNT=$(dirname "$HDDROOT_MNT"); done
busy() { pgrep -f "[a]btest.py|[s]erve/server.py|[q]uality_gate.py|[r]eplay_turns.py|[t]une_hipblaslt|[r]ocprof|[c]test|[s]trata --serve" >/dev/null 2>&1; }
# idle I/O + CPU class for background-safe work
IDLE="nice -n 19"; command -v ionice >/dev/null 2>&1 && IDLE="ionice -c3 nice -n 19"
