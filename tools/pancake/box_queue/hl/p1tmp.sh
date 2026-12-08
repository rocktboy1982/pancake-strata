D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/results
grep -l -E "[0-9]+ ?MHz.*[0-9]+ ?C.*[0-9]+ ?W" *.stdout 2>/dev/null | head -5
grep -h -E "gpu .*MHz" *.stdout 2>/dev/null | head -5
ls $D/hl | head -30
lspci -s $(lspci | grep -i -E "VGA.*(AMD|Radeon)|Display" | head -1 | cut -d' ' -f1) -vv 2>&1 | grep -E "LnkCap|LnkSta|MaxPayload|MaxReadReq|ASPM|Region|Resizable|BAR" | head
cat /proc/cmdline
cat /sys/module/pcie_aspm/parameters/policy 2>&1
