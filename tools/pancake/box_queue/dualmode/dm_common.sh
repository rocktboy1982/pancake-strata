# dm_common.sh - sourced by the dm* stage scripts AFTER env-p24.sh (D, ABTEST_PYTHON, SPEC_EXE exist).  NOT RUN.
DATA=/home/dan/clone-of-d/Strata-data
G=$D/dualmode
R=$D/results
MQ20=$DATA/models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
MIQ3=$DATA/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
MXS=$DATA/models/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
FLOOR_GB=25
# the nvme is the mount /home/dan/clone-of-d; df of /home/dan is the ROOT filesystem (15 GB free): never use it for the floor
free_gb() { df -BG --output=avail /home/dan/clone-of-d | tail -1 | tr -dc 0-9; }
# fin NAME RC MSG : write results/NAME.rc, print the DONE line, exit
fin() { echo "$2" > "$R/$1.rc"; echo "$(echo $1 | tr a-z A-Z)_DONE rc=$2${3:+: $3}"; exit "$2"; }
# need_real FILE : a real file (not a symlink: a parked shard is a symlink to the HDD) or fail
need_real() { [ -f "$2" ] && [ ! -L "$2" ] || fin "$1" 2 "$2 missing or a symlink (parked on the HDD)"; }
need_disk() { fg=$(free_gb); [ "${fg:-0}" -ge "$FLOOR_GB" ] || fin "$1" 3 "free disk ${fg} GB below the ${FLOOR_GB} GB floor"; }
# the box must be quiet (no foreign engine): the waiter serialises stages, this is the belt for a hand-started run
need_quiet() { if pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py" >/dev/null 2>&1; then fin "$1" 3 "the box is busy"; fi; }
