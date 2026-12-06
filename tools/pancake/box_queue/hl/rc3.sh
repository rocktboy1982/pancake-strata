#!/bin/sh
for a in rocm-lib rocm-bin core core-10; do echo "## $a"; update-alternatives --display $a 2>/dev/null | head -n 8 | cut -c1-140; done
echo "## candidate for 10.0 in apt"; apt-cache policy amdrocm-core10.0-gfx1100 2>/dev/null | head -n 6 | cut -c1-140
echo "## sources"; ls /etc/apt/sources.list.d 2>/dev/null | head; grep -h -i -E 'rocm|amd' /etc/apt/sources.list.d/* 2>/dev/null | head -4 | cut -c1-160
