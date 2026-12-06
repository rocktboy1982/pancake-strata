#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "## tail out/q2hpwr.log"; tail -n 22 out/q2hpwr.log | cut -c1-230
echo "## watch log"; tail -n 8 results/nb/q2hpwr.rd-watch.log 2>/dev/null | cut -c1-230
ls results/nb | grep q2hpwr | head
echo "## power now"; cat /sys/class/drm/card*/device/power_dpm_force_performance_level 2>/dev/null | head -2; cat /sys/class/drm/card*/device/pp_power_profile_mode 2>/dev/null | grep -E '\*' | head -2
