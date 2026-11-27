/* host_mem_probe.c - LEADS.md B90 (DDR4-3600 / FCLK 1800): a STREAM-like host memory bandwidth probe, C99 + optional OpenMP, no other
 * dependency.  Prints best-of-N GB/s for read (sum of doubles), copy and triad over arrays far larger than the L3 cache, then checks the
 * results, so a wrong number cannot pass silently.  It touches only its own memory.  NEVER run it on the box while a build or a measured
 * job runs: it saturates the memory controller (it would corrupt that job's numbers).  Owner or a quiet box window only.
 *
 *   Linux / box:   cc -O3 -march=native -fopenmp -o host_mem_probe tools/pancake/host_mem_probe.c
 *                  OMP_NUM_THREADS=16 OMP_PROC_BIND=spread ./host_mem_probe 1024 10        # 1 GiB per array, 10 repeats
 *                  OMP_NUM_THREADS=8  OMP_PROC_BIND=spread ./host_mem_probe 1024 10        # one thread per core of one CCD, for the CCD limit
 *   Windows (PC):  cl /O2 /openmp /Fe:host_mem_probe.exe tools\pancake\host_mem_probe.c
 *
 * Reading it for B90: the read line is the number the CPU expert pool sees (its dot products stream the weights once).  Compare the
 * same binary before and after a BIOS change (DDR4-3200 -> 3600 with FCLK 1600 -> 1800 lowers nothing else): the lead's mechanism is the
 * ratio of the read lines, read_new / read_old, applied to the bandwidth-bound part of the CPU share of a window (TEST_LEDGER.md T-1301).
 * Pair it with the read-only facts: `! sudo dmidecode -t memory | grep -E 'Speed|Type:|Size'`, `lscpu`.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static double now_s(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return (double)clock() / CLOCKS_PER_SEC;
#endif
}

int main(int argc, char **argv) {
    size_t mib = argc > 1 ? (size_t)atol(argv[1]) : 512;
    int reps = argc > 2 ? atoi(argv[2]) : 10;
    if (mib < 64 || reps < 2) {
        fprintf(stderr, "usage: host_mem_probe [MiB per array >= 64] [repeats >= 2]\n");
        return 2;
    }
    long long i;
    size_t n = mib * 1024 * 1024 / sizeof(double);
    double *a = (double *)malloc(n * sizeof(double)), *b = (double *)malloc(n * sizeof(double)), *c = (double *)malloc(n * sizeof(double));
    if (!a || !b || !c) {
        fprintf(stderr, "allocation of 3 x %zu MiB failed\n", mib);
        return 3;
    }
    /* first touch in parallel with the same static schedule as the kernels: each page lands on the NUMA node of the thread that uses it */
#pragma omp parallel for schedule(static)
    for (i = 0; i < (long long)n; i++) { a[i] = 1.0; b[i] = 2.0; c[i] = 0.0; }
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    const double scalar = 3.0;
    double best_read = 1e30, best_copy = 1e30, best_triad = 1e30, sum = 0.0;
    for (int r = 0; r < reps; r++) {
        double t0 = now_s();
        double s = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : s)
        for (i = 0; i < (long long)n; i++) s += a[i];
        double t1 = now_s();
        sum += s;
#pragma omp parallel for schedule(static)
        for (i = 0; i < (long long)n; i++) c[i] = a[i];
        double t2 = now_s();
#pragma omp parallel for schedule(static)
        for (i = 0; i < (long long)n; i++) a[i] = b[i] + scalar * c[i];
        double t3 = now_s();
        if (r > 0) { /* repeat 0 is a warm-up, never counted */
            if (t1 - t0 < best_read) best_read = t1 - t0;
            if (t2 - t1 < best_copy) best_copy = t2 - t1;
            if (t3 - t2 < best_triad) best_triad = t3 - t2;
        }
    }
    double gb = (double)n * sizeof(double) / 1e9;
    /* check: a starts 1.0; every repeat: c = a; a = b + 3 c = 2 + 3 a.  Read sums use a before that repeat's update. */
    double av = 1.0, expect_sum = 0.0;
    for (int r = 0; r < reps; r++) { expect_sum += av * (double)n; av = 2.0 + 3.0 * av; }
    int ok = fabs(sum - expect_sum) <= 1e-9 * fabs(expect_sum) + 1e-9;
    printf("threads %d, array %zu MiB x3, repeats %d (first is warm-up)\n", threads, mib, reps);
    printf("read  %8.2f GB/s\ncopy  %8.2f GB/s (read + write counted)\ntriad %8.2f GB/s (2 reads + 1 write counted)\n",
           gb / best_read, 2.0 * gb / best_copy, 3.0 * gb / best_triad);
    printf("check %s\n", ok ? "ok" : "FAILED");
    free(a); free(b); free(c);
    return ok ? 0 : 1;
}
