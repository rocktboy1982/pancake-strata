#!/usr/bin/env python3
"""gpu_clock_sample.py OUT [INTERVAL_S] [CARD]  (started by gpu_clock_log.sh; reads /sys only, no root, no subprocess, no GPU work)
One line every INTERVAL_S (default 0.5) into OUT:  t_ms  dpm_sclk_mhz  gfx_cur_mhz  gfx_avg_mhz  gfx_activity_pct  pm_info_sclk_mhz  [soc_power_w]
  t_ms               ms since the epoch
  dpm_sclk_mhz       the line marked '*' in /sys/class/drm/cardN/device/pp_dpm_sclk (the DPM level, NOT the measured clock: RDNA3 shows 2-3 levels)
  gfx_cur_mhz        current_gfxclk of /sys/class/drm/cardN/device/gpu_metrics (the clock the SMU reports now) -- the number to read
  gfx_avg_mhz        average_gfxclk_frequency of the same table (average over the SMU's last window)
  gfx_activity_pct   average_gfx_activity of the same table
  pm_info_sclk_mhz   'SCLK' of /sys/kernel/debug/dri/N/amdgpu_pm_info when readable (debugfs is root-only: usually NA)
  NA = not readable.  gpu_metrics is parsed only for format_revision 1, content_revision 3 (RDNA3 dGPU = v1.3: avg_gfx_activity at byte 16, average_gfxclk at 40, current_gfxclk at 54); the header
  is checked and a table of another revision gives NA with one 'NOTE' line at the top.  The first line of OUT is a '#' header naming the card and the table revision."""
import glob, os, struct, sys, time

out = sys.argv[1]
iv = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
card = sys.argv[3] if len(sys.argv) > 3 else ""

def pick_card():
    if card:
        return "/sys/class/drm/card%s/device" % card
    for p in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
        try:
            if open(p + "/vendor").read().strip() == "0x1002" and os.path.exists(p + "/pp_dpm_sclk"):
                return p
        except OSError:
            pass
    return ""

dev = pick_card()
cardn = dev.split("/")[4].replace("card", "") if dev else ""
f = open(out, "a", buffering=1)
f.write("# gpu_clock_sample: card=%s dev=%s interval=%.2fs  columns: t_ms dpm_sclk_mhz gfx_cur_mhz gfx_avg_mhz gfx_activity_pct pm_info_sclk_mhz\n" % (cardn or "NONE", dev or "-", iv))

def dpm():
    try:
        for line in open(dev + "/pp_dpm_sclk"):
            if line.rstrip().endswith("*"):
                return line.split(":")[1].strip().split("M")[0]
    except (OSError, IndexError):
        pass
    return "NA"

noted = [False]
def metrics():
    try:
        b = open(dev + "/gpu_metrics", "rb").read()
    except OSError:
        return ("NA", "NA", "NA")
    if len(b) < 56:
        return ("NA", "NA", "NA")
    size, fmt, cont = struct.unpack_from("<HBB", b, 0)
    if fmt != 1 or cont != 3:
        if not noted[0]:
            f.write("# NOTE: gpu_metrics format %d.%d not parsed (only v1.3, the RDNA3 dGPU layout)\n" % (fmt, cont)); noted[0] = True
        return ("NA", "NA", "NA")
    act = struct.unpack_from("<H", b, 16)[0]
    avg = struct.unpack_from("<H", b, 40)[0]
    cur = struct.unpack_from("<H", b, 54)[0]
    if not noted[0]:
        f.write("# gpu_metrics v%d.%d size %d\n" % (fmt, cont, size)); noted[0] = True
    return (str(cur), str(avg), str(act))

def pminfo():
    try:
        for line in open("/sys/kernel/debug/dri/%s/amdgpu_pm_info" % cardn):
            if "SCLK" in line:
                return line.split()[0]
    except (OSError, IndexError):
        pass
    return "NA"

while True:
    t = time.time()
    cur, avg, act = metrics()
    f.write("%d %s %s %s %s %s\n" % (int(t * 1000), dpm(), cur, avg, act, pminfo()))
    time.sleep(max(0.0, iv - (time.time() - t)))
