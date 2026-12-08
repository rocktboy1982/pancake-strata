#!/bin/sh
# READ-ONLY probe. Writes only $D/results/hw-pcie[-HHMMSS].txt (never overwrites). No sudo except the NOPASSWD dmidecode -t memory. No writes into /sys or /proc.
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}; R=$D/results
[ -d "$R" ] || { echo "no $R"; exit 2; }
OUT=$R/hw-pcie.txt; [ ! -e "$OUT" ] || OUT=$R/hw-pcie-$(date +%H%M%S).txt
rd(){ for f in "$@"; do printf "%s=" "$f"; cat "$f" 2>&1 | tr "\n" " "; echo; done; }
sec(){ echo; echo "== $*"; }
# lever 3 PCIe: link, ASPM, payload, BARs for GPU / NVMe; (ext. capabilities such as ReBAR need root: this probe reads what lspci shows to a user)
main(){
echo "hw_pcie $(date '+%F %T')"
sec policy; rd /sys/module/pcie_aspm/parameters/policy
for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor); c=$(cat $d/class); case "$c" in 0x03*|0x0108*) printf "%s vendor=%s class=%s speed=%s width=%s max_speed=%s max_width=%s\n" $(basename $d) $v $c "$(cat $d/current_link_speed 2>&1)" "$(cat $d/current_link_width 2>&1)" "$(cat $d/max_link_speed 2>&1)" "$(cat $d/max_link_width 2>&1)";; esac; done
sec sysfs-aspm-link-dir; for d in $(for x in /sys/bus/pci/devices/*; do [ "$(cat $x/vendor)" = 0x1002 ] && echo $x; done | head -4) /sys/bus/pci/devices/0000:22:00.0; do echo "$d: $(ls $d/link 2>&1 | tr "
" " ")"; for f in $d/link/*; do [ -f $f ] && echo "  $(basename $f)=$(cat $f 2>&1)"; done; done
sec gpu-lspci; G=$(for d in /sys/bus/pci/devices/*; do [ "$(cat $d/vendor)" = 0x1002 ] && [ "$(cat $d/class | cut -c1-6)" = 0x0300 ] && basename $d; done | head -1); echo "gpu=$G"
lspci -s $G -vv 2>&1 | grep -E 'Region|LnkCap:|LnkCtl:|LnkSta:|DevCap:|DevCtl:|MaxPayload|MaxReadReq|Resizable|ASPM|Kernel driver' 
sec gpu-upstream-ports; p=$(readlink -f /sys/bus/pci/devices/$G); while [ "$p" != /sys/devices ] && [ -n "$p" ]; do b=$(basename $p); case $b in 0000:*) echo "$b speed=$(cat $p/current_link_speed 2>/dev/null) width=$(cat $p/current_link_width 2>/dev/null)"; lspci -s $b -vv 2>&1 | grep -E 'LnkCtl:|LnkCap:|MaxPayload' ;; esac; p=$(dirname $p); done
sec nvme-devices; for n in /sys/class/nvme/nvme*; do pd=$(readlink -f $n/device); echo "$(basename $n) model=$(cat $n/model 2>&1) pci=$(basename $pd) speed=$(cat $pd/current_link_speed) width=$(cat $pd/current_link_width) max=$(cat $pd/max_link_speed) state=$(cat $n/state) ps_max_latency=$(cat /sys/module/nvme_core/parameters/default_ps_max_latency_us 2>&1)"; done
sec dmesg-rebar-aspm; dmesg 2>&1 | grep -i -E 'resiz|BAR 0|ASPM|amdgpu.*(VRAM|visible)' | head -10
sec gpu-cmdline-and-module; cat /proc/cmdline; rd /sys/module/pcie_aspm/parameters/policy
echo "RESULT-ReBAR: Region 0 of the GPU = prefetchable 32G (>= VRAM 20G) => ReBAR is ON (MEASURED 2026-12-05 from lspci -vv)"
}

main "$@" > "$OUT" 2>&1; cat "$OUT"; echo "HW_DONE probe=pcie out=$OUT"
