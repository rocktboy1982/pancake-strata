#!/bin/sh
# s1_pwr_root.sh - the ONLY root-side piece of the R11 power-profile screen.  Installed ROOT-OWNED by s1_grant.sh as /usr/local/sbin/s1-pwr-root (mode 0755); the sudoers grant names
# exactly its three argument forms.  Never run it from a user-writable path with sudo (a file the user can edit is a root escalation): s1_pwr.sh refuses unless the installed copy is owned by root.
#   s1-pwr-root status         print the performance level and the profile table (no write)
#   s1-pwr-root set COMPUTE    save the current level + active profile index to /run/s1-pwr-orig (first call only), then: level -> manual, profile -> the index whose name is COMPUTE (read from the table)
#   s1-pwr-root restore        write the saved profile index back, then the saved level, then remove the save file
# Target: /sys/class/drm/card1/device (the 7900 XT, as the pwr257a stage reads its hwmon).  A write that does not stick is reported and returns 1.  No other file is touched.
P=${S1_PWR_DEV:-/sys/class/drm/card1/device}
SAVE=${S1_PWR_SAVE:-/run/s1-pwr-orig}
LVL=$P/power_dpm_force_performance_level
PRF=$P/pp_power_profile_mode
active_idx() { sed -n 's/^ *\([0-9][0-9]*\) *[A-Z0-9_]*\*:.*/\1/p' "$PRF" | head -1; }
name_idx() { sed -n "s/^ *\([0-9][0-9]*\) *$1 *\*\{0,1\}:.*/\1/p" "$PRF" | head -1; }
[ -w "$LVL" ] && [ -w "$PRF" ] || { echo "s1-pwr-root: $LVL / $PRF not writable (run as root through the sudo grant)"; exit 3; }
case "${1:-} ${2:-}" in
  "status ")
    echo "level=$(cat "$LVL")"; echo "active_profile_index=$(active_idx)"; cat "$PRF"; exit 0;;
  "set COMPUTE")
    idx=$(name_idx COMPUTE); [ -n "$idx" ] || { echo "s1-pwr-root: no COMPUTE row in $PRF"; exit 4; }
    if [ ! -f "$SAVE" ]; then
      lv=$(cat "$LVL"); ai=$(active_idx)
      [ -n "$lv" ] && [ -n "$ai" ] || { echo "s1-pwr-root: cannot read the current level / profile"; exit 4; }
      echo "level=$lv" > "$SAVE"; echo "idx=$ai" >> "$SAVE"
    fi
    echo manual > "$LVL" || { echo "s1-pwr-root: level write failed"; exit 1; }
    echo "$idx" > "$PRF" || { echo "s1-pwr-root: profile write failed (level now $(cat "$LVL")): run restore"; exit 1; }
    [ "$(cat "$LVL")" = manual ] && [ "$(active_idx)" = "$idx" ] || { echo "s1-pwr-root: the write did not stick (level $(cat "$LVL"), profile $(active_idx))"; exit 1; }
    echo "set: level manual, profile $idx (COMPUTE)"; exit 0;;
  "restore ")
    [ -f "$SAVE" ] || { echo "restore: nothing saved (state untouched by this tool): level=$(cat "$LVL") profile=$(active_idx)"; exit 0; }
    lv=$(sed -n 's/^level=//p' "$SAVE"); ai=$(sed -n 's/^idx=//p' "$SAVE")
    echo "$ai" > "$PRF" || echo "s1-pwr-root: profile restore write failed"
    echo "$lv" > "$LVL" || echo "s1-pwr-root: level restore write failed"
    if [ "$(cat "$LVL")" = "$lv" ] && [ "$(active_idx)" = "$ai" ]; then rm -f "$SAVE"; echo "restored: level $lv, profile $ai"; exit 0; fi
    echo "s1-pwr-root: RESTORE DID NOT STICK (level $(cat "$LVL"), profile $(active_idx); wanted $lv / $ai). Manual fix: echo $ai | sudo tee $PRF; echo $lv | sudo tee $LVL"; exit 1;;
  *) echo "usage: s1-pwr-root status | set COMPUTE | restore"; exit 2;;
esac
