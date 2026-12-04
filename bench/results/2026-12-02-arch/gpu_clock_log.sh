#!/bin/sh
# gpu_clock_log.sh - sample the GPU shader clock every 0.5 s into a file while a stage runs (stage clk613).  Box helper, reads /sys only, NOT RUN (PC session 2026-12-02).
# usage:  sh gpu_clock_log.sh start OUT [INTERVAL_S]     starts the sampler in the background, writes OUT.pid, returns at once
#         sh gpu_clock_log.sh stop  OUT                  stops the sampler of OUT (kill of the pid in OUT.pid, after checking that the pid is our sampler; no pkill -f)
#         sh gpu_clock_log.sh summary OUT [MIN_ACT_PCT]  the clock statistics (default: only samples with gfx_activity >= 50 %), and a 10 s time series
# Sources, in order of trust: gpu_metrics current_gfxclk (what the SMU reports; RDNA3 = metrics v1.3), the '*' line of pp_dpm_sclk (a DPM level, not the clock), debugfs amdgpu_pm_info (root only).
# The card is the first /sys/class/drm/card*/device with vendor 0x1002 and a pp_dpm_sclk; CARD=<n> in the environment picks another.  The RX 7900 XT's board clock: game 2025 MHz / boost to 2400 MHz;
# under a long GEMM / WMMA load the SMU lowers the clock when power (the card's 315 W limit), temperature or the voltage-frequency curve bites: the summary shows the sustained value.
HERE=$(cd "$(dirname "$0")" && pwd)
cmd=$1; out=$2
[ -n "$cmd" ] && [ -n "$out" ] || { echo "usage: gpu_clock_log.sh start|stop|summary OUT [arg]"; exit 2; }
case "$cmd" in
  start)
    iv=${3:-0.5}
    if [ -f "$out.pid" ] && kill -0 "$(cat "$out.pid")" 2>/dev/null; then echo "gpu_clock_log: sampler already running (pid $(cat "$out.pid"))"; exit 0; fi
    python3 "$HERE/gpu_clock_sample.py" "$out" "$iv" "${CARD:-}" >/dev/null 2>"$out.err" &
    echo $! > "$out.pid"
    sleep 1
    kill -0 "$(cat "$out.pid")" 2>/dev/null && echo "gpu_clock_log: started pid $(cat "$out.pid") -> $out (interval $iv s)" || { echo "gpu_clock_log: sampler did not start: $(head -3 "$out.err")"; exit 1; }
    ;;
  stop)
    [ -f "$out.pid" ] || { echo "gpu_clock_log: no $out.pid"; exit 0; }
    p=$(cat "$out.pid")
    if kill -0 "$p" 2>/dev/null && tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q "gpu_clock_sample.py $out"; then kill "$p"; sleep 1; echo "gpu_clock_log: stopped pid $p ($(grep -vc '^#' "$out") samples in $out)"; else echo "gpu_clock_log: pid $p is not our sampler (already gone?): not killed"; fi
    rm -f "$out.pid"
    ;;
  summary)
    minact=${3:-50}
    python3 - "$out" "$minact" <<'PY'
import sys
path, minact = sys.argv[1], float(sys.argv[2])
rows = []
for line in open(path):
    if line.startswith("#") or not line.strip():
        continue
    p = line.split()
    if len(p) < 6: continue
    try: rows.append((int(p[0]), p[1], p[2], p[3], p[4]))
    except ValueError: pass
def num(x):
    try: return float(x)
    except ValueError: return None
cur = [(t, num(c), num(a)) for t, d, c, av, a in rows]
have = [x for x in cur if x[1] is not None]
print("samples %d, with gfx_cur %d" % (len(rows), len(have)))
if not have:
    print("no gpu_metrics clock readable: see the '# NOTE' line of %s; the pp_dpm_sclk column is a DPM level only" % path)
    dpm = [num(d) for t, d, c, av, a in rows if num(d) is not None]
    if dpm: print("dpm sclk level: min %.0f max %.0f MHz" % (min(dpm), max(dpm)))
    sys.exit(0)
busy = [c for t, c, a in have if a is not None and a >= minact] or [c for t, c, a in have]
busy.sort()
def pct(v, q): return v[min(len(v) - 1, int(q * len(v)))]
print("busy samples (gfx_activity >= %g %%): %d of %d" % (minact, len(busy), len(have)))
print("gfx clock MHz (busy): min %.0f  p10 %.0f  median %.0f  mean %.0f  p90 %.0f  max %.0f" % (busy[0], pct(busy, .1), pct(busy, .5), sum(busy) / len(busy), pct(busy, .9), busy[-1]))
t0 = have[0][0]
print("time series, 10 s buckets: t_s  n  mean_gfx_MHz  min  max  mean_activity_%")
b = {}
for t, c, a in have: b.setdefault((t - t0) // 10000, []).append((c, a if a is not None else 0))
for k in sorted(b):
    cs = [x[0] for x in b[k]]; ac = [x[1] for x in b[k]]
    print("%5d %3d %8.0f %6.0f %6.0f %6.0f" % (k * 10, len(cs), sum(cs) / len(cs), min(cs), max(cs), sum(ac) / len(ac)))
PY
    ;;
  *) echo "gpu_clock_log: unknown command $cmd"; exit 2;;
esac
