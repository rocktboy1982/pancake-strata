#!/bin/sh
echo "## links in /opt/rocm"; for f in core core-10 bin lib include llvm amdgcn libexec; do printf '%s -> ' $f; readlink /opt/rocm/$f 2>/dev/null || echo "(real dir)"; done
echo "## which rocm does the PATH/ld default see"; echo "$PATH" | tr ':' '\n' | grep -i rocm | head -3; echo "LD=$LD_LIBRARY_PATH"
echo "## amdrocm packages 10.0 count"; dpkg -l 2>/dev/null | awk '/amdrocm.*10\.0/{c++} END{print c}'
echo "## simulate removal (apt -s, no changes)"
P=$(dpkg -l 2>/dev/null | awk '/^ii/ && $2 ~ /10\.0/ && $2 ~ /^amdrocm/ {print $2}' | tr '\n' ' ')
sudo -n apt -s remove $P 2>&1 | grep -E '^(Remv|The following|[0-9]+ upgraded|After this|E:)' | awk '{print}' | sed -n '1,12p' | cut -c1-200
sudo -n apt -s remove $P 2>&1 | grep -c '^Remv'
sudo -n apt -s remove $P 2>&1 | grep '^Remv' | grep -v -E '10\.0' | head -10 | cut -c1-160
echo "## which other packages depend on 10.0 (rdepends)"; for p in amdrocm-core10.0-gfx1100 amdrocm-base10.0; do apt-cache rdepends --installed $p 2>/dev/null | tail -n +3 | grep -v -E '10\.0' | head -5; done
echo "## cache has the 10.0 debs?"; ls /var/cache/apt/archives 2>/dev/null | grep -c 10.0
