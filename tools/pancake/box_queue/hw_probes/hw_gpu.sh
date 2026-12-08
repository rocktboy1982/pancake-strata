#!/bin/sh
# READ-ONLY probe. Writes only $D/results/hw-gpu[-HHMMSS].txt (never overwrites). No sudo except the NOPASSWD dmidecode -t memory. No writes into /sys or /proc.
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}; R=$D/results
[ -d "$R" ] || { echo "no $R"; exit 2; }
OUT=$R/hw-gpu.txt; [ ! -e "$OUT" ] || OUT=$R/hw-gpu-$(date +%H%M%S).txt
rd(){ for f in "$@"; do printf "%s=" "$f"; cat "$f" 2>&1 | tr "\n" " "; echo; done; }
sec(){ echo; echo "== $*"; }
# lever 4 GPU: caps, clocks, profile, temps, module options, then 20 samples at 0.5 s (idle or loaded)
main(){
echo "hw_gpu $(date '+%F %T')"
C=/sys/class/drm/card1/device; [ -d $C ] || C=$(ls -d /sys/class/drm/card*/device | head -1)
H=$(ls -d $C/hwmon/hwmon* | head -1); echo "dev=$C hwmon=$H"
sec hwmon; for f in name power1_cap power1_cap_min power1_cap_max power1_cap_default power1_average fan1_input fan1_max pwm1 pwm1_enable freq1_label freq1_input freq2_label freq2_input temp1_label temp1_input temp1_crit temp2_label temp2_input temp2_crit temp3_label temp3_input temp3_crit in0_input; do rd $H/$f; done
sec dpm; rd $C/power_dpm_force_performance_level $C/gpu_busy_percent $C/mem_busy_percent $C/current_link_speed $C/current_link_width
echo "-- pp_power_profile_mode"; cat $C/pp_power_profile_mode
for f in pp_dpm_sclk pp_dpm_mclk pp_dpm_fclk pp_dpm_socclk pp_dpm_pcie pp_od_clk_voltage; do echo "-- $f"; cat $C/$f 2>&1; done
sec module-and-versions; rd /sys/module/amdgpu/parameters/ppfeaturemask /sys/module/amdgpu/parameters/runpm /sys/module/amdgpu/version; uname -r; for f in /opt/rocm*/.info/version; do echo "$f: $(cat $f)"; done; ls -d /opt/rocm* 2>&1
sec gpu_metrics-header; od -A d -t u1 -N 8 $C/gpu_metrics 2>&1 | head -2; echo "(bytes: size_lo size_hi format_rev content_rev; throttle fields NOT decoded here: UNVERIFIED)"
sec rocm-smi-if-fast; timeout 10 rocm-smi --showclocks --showpower --showtemp 2>&1 | head -30
sec samples-0.5s-x20; echo "t gpu_busy sclk_line mclk_line power_uW temp_edge temp_junction temp_mem"
i=0; while [ $i -lt 20 ]; do echo "$i $(cat $C/gpu_busy_percent) | $(grep '\*' $C/pp_dpm_sclk | tr -s ' ') | $(grep '\*' $C/pp_dpm_mclk | tr -s ' ') | $(cat $H/power1_average) | $(cat $H/temp1_input) $(cat $H/temp2_input) $(cat $H/temp3_input)"; i=$((i+1)); sleep 0.5; done
echo "NOTE: sclk line from pp_dpm_sclk shows the DPM-selected level, not the instantaneous clock; freq1_input is sclk in Hz (above)."
}

main "$@" > "$OUT" 2>&1; cat "$OUT"; echo "HW_DONE probe=gpu out=$OUT"
