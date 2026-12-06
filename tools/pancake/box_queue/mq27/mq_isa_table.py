#!/usr/bin/env python3
"""mq_isa_table.py ASM [ASM...]: per-kernel VGPR / SGPR / spill / scratch / LDS / waves-per-SIMD table from the AMDGPU YAML metadata of a gfx11 device .s
(clang -S --offload-device-only).  gfx11 wave32: 1536 VGPRs per SIMD lane group, allocation granule 8, waves per SIMD = min(16, 1536 // vgprs).
Host only; prints a markdown table.  Used by mq_isa.sh and the commit message of port/v0227-mmq."""
import re
import sys


def main(paths):
    print("| kernel | VGPR | SGPR | VGPR spill | scratch B | LDS B | waves/SIMD |")
    print("|---|---|---|---|---|---|---|")
    for p in paths:
        txt = open(p, encoding="utf-8", errors="replace").read()
        for blk in re.finditer(r"\.group_segment_fixed_size:\s+(\d+)(.*?)\.vgpr_spill_count:\s+(\d+)", txt, re.S):
            lds, body, spill = blk.group(1), blk.group(2), blk.group(3)
            nm = re.search(r"\.name:\s+(\S+)", body)

            def g(k):
                m = re.search(r"\." + k + r":\s+(\d+)", body)
                return m.group(1) if m else "0"

            vg = int(g("vgpr_count"))
            gran = (vg + 7) // 8 * 8
            waves = min(16, 1536 // gran) if gran else 16
            print(f"| `{nm.group(1) if nm else '?'}` | {vg} | {g('sgpr_count')} | {spill} | {g('private_segment_fixed_size')} | {lds} | {waves} |")


if __name__ == "__main__":
    main(sys.argv[1:])
