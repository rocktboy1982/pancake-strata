#!/usr/bin/env python3
"""iowatch.py OUT.tsv SECONDS [STEP]: read-only sampler of the data disk and memory: per STEP seconds the nvme0n1 read/write MB/s and busy %, the top readers
by /proc/<pid>/io read_bytes delta (own processes only), memory (MemFree, Cached, Dirty, SwapUsed MB) and vmstat deltas (pgscan_kswapd, pgscan_direct, compact_stall,
pgmajfault, pswpin/out)."""
import os, sys, time
out, total = sys.argv[1], float(sys.argv[2]); step = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
def disk():
    for l in open('/proc/diskstats'):
        p = l.split()
        if p[2] == 'nvme0n1':
            return int(p[5]), int(p[9]), int(p[12])   # sectors read, written, io_ticks ms
def vm():
    d = {}
    for l in open('/proc/vmstat'):
        k, v = l.split()
        if k in ('pgscan_kswapd', 'pgscan_direct', 'compact_stall', 'pgmajfault', 'pswpin', 'pswpout', 'allocstall_normal'): d[k] = int(v)
    return d
def mem():
    d = {}
    for l in open('/proc/meminfo'):
        p = l.split()
        d[p[0].rstrip(':')] = int(p[1])
    return d
def pio():
    r = {}
    for pid in os.listdir('/proc'):
        if not pid.isdigit(): continue
        try:
            d = {}
            for l in open('/proc/%s/io' % pid):
                k, v = l.split(': '); d[k] = int(v)
            r[pid] = (d['read_bytes'], d['write_bytes'], open('/proc/%s/comm' % pid).read().strip())
        except Exception: pass
    return r
f = open(out, 'w')
f.write('time\trd_MBps\twr_MBps\tbusy_pct\tmemfree_MB\tcached_MB\tdirty_MB\tswapused_MB\tkswapd_scan\tdirect_scan\tcompact_stall\tmajfault\tswapio\ttop_readers\n')
d0, v0, p0, t0 = disk(), vm(), pio(), time.time(); end = t0 + total
while time.time() < end:
    time.sleep(step)
    d1, v1, p1, t1 = disk(), vm(), pio(), time.time(); m = mem(); dt = t1 - t0
    top = sorted(((p1[k][0] - p0[k][0], p1[k][2], k) for k in p1 if k in p0 and p1[k][0] > p0[k][0]), reverse=True)[:3]
    tops = ';'.join('%s:%s:%.0f' % (c, k, b / 1e6 / dt) for b, c, k in top if b > 2e6)
    f.write('%s\t%.0f\t%.0f\t%.0f\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%s\n' % (time.strftime('%H:%M:%S'), (d1[0] - d0[0]) * 512 / 1e6 / dt, (d1[1] - d0[1]) * 512 / 1e6 / dt,
        min(100, (d1[2] - d0[2]) / (dt * 10)), m['MemFree'] / 1024, m['Cached'] / 1024, m['Dirty'] / 1024, (m['SwapTotal'] - m['SwapFree']) / 1024,
        v1['pgscan_kswapd'] - v0['pgscan_kswapd'], v1['pgscan_direct'] - v0['pgscan_direct'], v1['compact_stall'] - v0['compact_stall'], v1['pgmajfault'] - v0['pgmajfault'],
        (v1['pswpin'] - v0['pswpin']) + (v1['pswpout'] - v0['pswpout']), tops))
    f.flush()
    d0, v0, p0, t0 = d1, v1, p1, t1
