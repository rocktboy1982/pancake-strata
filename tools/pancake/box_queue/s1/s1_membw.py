#!/usr/bin/env python3
"""s1_membw.py THREADS MIB_PER_THREAD SECONDS : approximate multi-thread DRAM READ bandwidth with numpy (a sum over a private array per thread; numpy releases the GIL in reductions).
NOT a STREAM build (no compiler is run on the box): a lower bound for the same quantity as the 48.0 GB/s of T-1986.  Prints one line 'MEMBW threads=N GB/s=X'.  Stdlib + numpy."""
import sys, threading, time
import numpy as np

nt, mib, secs = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
arrs = [np.ones(mib * 1024 * 1024 // 4, dtype=np.float32) for _ in range(nt)]
done = [0] * nt
stop = time.time() + secs


def work(i):
    a = arrs[i]
    n = 0
    while time.time() < stop:
        a.sum()
        n += 1
    done[i] = n


ths = [threading.Thread(target=work, args=(i,)) for i in range(nt)]
t0 = time.time()
for t in ths:
    t.start()
for t in ths:
    t.join()
dt = time.time() - t0
tot = sum(done) * mib * 1024 * 1024
print("MEMBW threads=%d GB/s=%.1f (sum passes %d, %.1f s)" % (nt, tot / dt / 1e9, sum(done), dt))
