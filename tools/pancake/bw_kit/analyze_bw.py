#!/usr/bin/env python3
"""analyze_bw.py - summary of the bandwidth measurement kit (MOD_PLAN.md section 5 item 61).

    python3 tools/pancake/bw_kit/analyze_bw.py OUTDIR [--dram-ceiling 51.2] [--pcie-ceiling 28.0] [--pcie-raw 31.5]

Reads the TSVs run_bw_kit.sh wrote (dram_read, dram_copy, dram_pf, iq_rows_*, pcie_sizes, pcie_slots, pcie_batch, combined; a missing file is skipped) and prints,
per path: the achieved GB/s, the theoretical ceiling, the percent of it, and the configuration that reached the best value.
Ceilings: DRAM 4 x DDR4-3200 on 2 channels = 51.2 GB/s; PCIe 4.0 x16 = 31.5 GB/s raw per direction, about 28 GB/s as a practical ceiling (TLP headers, flow
control).  Standard library only.  The knee of a scaling curve is the smallest thread count that reaches 95% of the curve's maximum.
"""
import csv
import os
import statistics
import sys

DRAM = 51.2
PCIE = 28.0
PCIE_RAW = 31.5


def rows(path, drop_prefix=False):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        lines = [l for l in f.read().splitlines() if l.strip()]
    if not lines:
        return []
    if drop_prefix:   # the pf files carry a leading 'pfN' column on every line, header included
        lines = [l.split("\t", 1)[1] if "\t" in l else l for l in lines]
    header = lines[0].split("\t")
    out = []
    for l in lines[1:]:
        p = l.split("\t")
        if p[0] == header[0] and len(p) == len(header) and p == header:
            continue   # a repeated header
        if len(p) != len(header):
            continue
        out.append(dict(zip(header, p)))
    return out


def fnum(x, d=0.0):
    try:
        return float(x)
    except Exception:
        return d


def knee(curve):
    """curve: list of (threads, gbs) sorted by threads"""
    if not curve:
        return None
    m = max(g for _, g in curve)
    for t, g in curve:
        if g >= 0.95 * m:
            return t
    return curve[-1][0]


def pct(x, ceil):
    return 100.0 * x / ceil if ceil > 0 else 0.0


def say(s=""):
    print(s)


def section(t):
    say()
    say("=" * 100)
    say(t)
    say("=" * 100)


def dram_read(d):
    r = [x for x in rows(os.path.join(d, "dram_read.tsv")) if x.get("status") == "ok"]
    if not r:
        return None
    section("(A) DRAM read bandwidth (ceiling %.1f GB/s, 2 channels DDR4-3200)" % DRAM)
    by = {}
    for x in r:
        by.setdefault((x["place"], x["pages"]), []).append((int(x["threads"]), fnum(x["best_gbs"])))
    say("%-8s %-6s %s" % ("place", "pages", "GB/s by threads (best of reps)   | knee | max | % of ceiling"))
    best = (0, None)
    for (pl, pg), c in sorted(by.items()):
        c.sort()
        mx = max(g for _, g in c)
        if mx > best[0]:
            best = (mx, (pl, pg, [t for t, g in c if g == mx][0]))
        say("%-8s %-6s %s | knee %s | %.1f | %.0f%%" % (pl, pg, "  ".join("%d:%.1f" % (t, g) for t, g in c), knee(c), mx, pct(mx, DRAM)))
    say("BEST read: %.1f GB/s = %.0f%% of %.1f at place=%s pages=%s threads=%d" % (best[0], pct(best[0], DRAM), DRAM, *best[1]))
    # huge pages versus 4 KiB at the same placement and thread count
    for pl in sorted({k[0] for k in by}):
        a = dict(by.get((pl, "2m"), []))
        b = dict(by.get((pl, "4k"), []))
        common = sorted(set(a) & set(b))
        if common:
            say("  2m vs 4k, %s: " % pl + "  ".join("%d:%+.1f%%" % (t, 100 * (a[t] / b[t] - 1)) for t in common if b[t] > 0))
    # SMT: do the siblings add anything over one thread per core at the same thread count of the whole machine?
    sp = dict(by.get(("spread", "2m"), []))
    sm = dict(by.get(("smt", "2m"), []))
    if sp and sm:
        say("  smt (both siblings, n/2 cores) vs spread (n cores), 2m: " + "  ".join("%d:%.1f vs %.1f" % (t, sm[t], sp[t]) for t in sorted(set(sp) & set(sm))))
    c0 = dict(by.get(("ccd0", "2m"), []))
    if c0:
        say("  ONE CCD alone (ccd0): max %.1f GB/s (%.0f%% of the best both-CCD read)" % (max(c0.values()), pct(max(c0.values()), best[0])))
    return best[0]


def dram_copy(d):
    r = [x for x in rows(os.path.join(d, "dram_copy.tsv")) if x.get("status") == "ok"]
    if not r:
        return
    section("DRAM copy (STREAM Copy counts bytes read + written)")
    for t in ("copy", "copynt"):
        c = sorted((int(x["threads"]), fnum(x["best_gbs"])) for x in r if x["test"] == t)
        if c:
            mx = max(g for _, g in c)
            say("%-7s %s | knee %s | max %.1f = %.0f%% of %.1f" % (t, "  ".join("%d:%.1f" % a for a in c), knee(c), mx, pct(mx, DRAM), DRAM))


def dram_pf(d, ceiling):
    r = [x for x in rows(os.path.join(d, "dram_pf.tsv")) if x.get("status") == "ok"]
    if not r:
        return
    section("DRAM read: software prefetch distance and load kind (load 0 = normal + T0, 2 = normal + prefetchnta, 1 = movntdqa)")
    for thr in sorted({int(x["threads"]) for x in r}):
        rr = [x for x in r if int(x["threads"]) == thr]
        line = []
        for x in sorted(rr, key=lambda x: (int(x["load"]), int(x["pf_bytes"]))):
            line.append("L%s/pf%s:%.1f" % (x["load"], x["pf_bytes"], fnum(x["best_gbs"])))
        b = max(rr, key=lambda x: fnum(x["best_gbs"]))
        say("threads %-3d %s" % (thr, "  ".join(line)))
        say("   best: load %s pf %s = %.1f GB/s" % (b["load"], b["pf_bytes"], fnum(b["best_gbs"])))


def iq(d, dram_best):
    files = [f for f in sorted(os.listdir(d)) if f.startswith("iq_rows_") and f.endswith(".tsv") and "pf" not in f]
    if not files:
        return
    ceil = dram_best or DRAM
    section("(B) IQ2_XS gate/up row kernel (real engine kernel); fraction of the measured read ceiling %.1f GB/s and of the theoretical %.1f" % (ceil, DRAM))
    for f in files:
        r = [x for x in rows(os.path.join(d, f)) if x.get("status") == "ok"]
        if not r:
            continue
        say()
        say("[%s]" % f)
        pools = sorted({int(x["pool_experts"]) for x in r})
        for pe in pools:
            say("  pool_experts=%d (0 = cold: drawn from the whole buffer), distinct=%s" % (pe, r[0]["distinct"]))
            say("  %-11s %s" % ("mode", "GB/s (median) by threads"))
            best = (0, None)
            tbl = {}
            for x in r:
                if int(x["pool_experts"]) != pe:
                    continue
                g = fnum(x["gbs_median"])
                tbl.setdefault(x["mode"], {})[int(x["threads"])] = (g, fnum(x["us_per_row"]), fnum(x["us_per_call_median"]))
                if g > best[0]:
                    best = (g, (x["mode"], x["threads"], x["place"]))
            for m, c in tbl.items():
                say("  %-11s %s" % (m, "  ".join("%d:%.1f" % (t, v[0]) for t, v in sorted(c.items()))))
            if best[1]:
                say("  BEST %.1f GB/s = %.0f%% of measured read ceiling, %.0f%% of %.1f (mode %s, %s threads, %s)" % (best[0], pct(best[0], ceil), pct(best[0], DRAM), DRAM, *best[1]))
            dyn = tbl.get("dyn", {})
            for m in ("static", "static-ccd", "ccd-expert"):
                c = tbl.get(m, {})
                common = sorted(set(dyn) & set(c))
                if common:
                    say("  %s vs dyn: " % m + "  ".join("%d:%+.1f%%" % (t, 100 * (c[t][0] / dyn[t][0] - 1)) for t in common if dyn[t][0] > 0))
            if dyn:
                t1 = dyn.get(1)
                if t1:
                    say("  per-thread kernel (1 thread dyn): %.2f GB/s, %.3f us per gate+up row pair; scaling efficiency at the best thread count: %.0f%%" %
                        (t1[0], t1[1], 100 * max(v[0] for v in dyn.values()) / (t1[0] * max(dyn))))
    # prefetch sweep of the kernel
    pf = []
    for f in sorted(os.listdir(d)):
        if f.startswith("iq_rows_pf") and f.endswith(".tsv"):
            for x in rows(os.path.join(d, f), drop_prefix=False):
                pass
            lines = [l for l in open(os.path.join(d, f)).read().splitlines() if l.strip()]
            if not lines:
                continue
            tag = lines[0].split("\t")[0]
            hdr = lines[0].split("\t")[1:]
            for l in lines[1:]:
                p = l.split("\t")[1:]
                if len(p) == len(hdr) and p[0] != "mode":
                    pf.append((tag, dict(zip(hdr, p))))
    if pf:
        say()
        say("  kernel prefetch (STRATA_IQ_PREFETCH bytes; the engine default is 2048):")
        for mode in ("dyn", "static"):
            for thr in (15, 16):
                line = [(t, fnum(x["gbs_median"])) for t, x in pf if x["mode"] == mode and int(x["threads"]) == thr and x["status"] == "ok"]
                if line:
                    b = max(line, key=lambda a: a[1])
                    say("    %-6s %2d threads: %s   best %s = %.1f" % (mode, thr, "  ".join("%s:%.1f" % a for a in line), b[0], b[1]))


def pcie(d):
    r = [x for x in rows(os.path.join(d, "pcie_sizes.tsv")) if x.get("status") == "ok"]
    if r:
        section("(C) PCIe transfers: size sweep (ceiling %.1f GB/s practical, %.1f raw, per direction)" % (PCIE, PCIE_RAW))
        for direction in ("h2d", "d2h"):
            rd = [x for x in r if x["dir"] == direction]
            if not rd:
                continue
            say()
            say("direction %s" % direction)
            best = max(rd, key=lambda x: fnum(x["gbs_best"]))
            say("  BEST %.2f GB/s = %.0f%% of %.1f: host=%s streams=%s size=%s bytes sdma=%s" % (fnum(best["gbs_best"]), pct(fnum(best["gbs_best"]), PCIE), PCIE,
                                                                                               best["host_kind"], best["streams"], best["copy_bytes"], best["sdma"]))
            for sdma in sorted({x["sdma"] for x in rd}):
                for hk in sorted({x["host_kind"] for x in rd}):
                    for ns in sorted({int(x["streams"]) for x in rd}):
                        c = sorted((int(x["copy_bytes"]), fnum(x["gbs_median"])) for x in rd if x["sdma"] == sdma and x["host_kind"] == hk and int(x["streams"]) == ns)
                        if not c:
                            continue
                        mx = max(g for _, g in c)
                        say("  sdma=%-7s %-10s streams=%d  %s | max %.1f" % (sdma, hk, ns, " ".join("%s:%.1f" % (human(s), g) for s, g in c), mx))
            # per-copy latency model on pinned memory, one stream: time = a + bytes / bw, fitted on the small sizes
            for sdma in sorted({x["sdma"] for x in rd}):
                pts = [(int(x["copy_bytes"]), int(x["copy_bytes"]) / (fnum(x["gbs_median"]) * 1e3)) for x in rd
                       if x["sdma"] == sdma and x["host_kind"] == "hostalloc" and x["streams"] == "1" and fnum(x["gbs_median"]) > 0]   # (bytes, us)
                if len(pts) >= 4:
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    n = len(pts)
                    mx_, my_ = sum(xs) / n, sum(ys) / n
                    den = sum((x - mx_) ** 2 for x in xs)
                    if den > 0:
                        slope = sum((x - mx_) * (y - my_) for x, y in zip(xs, ys)) / den
                        icpt = my_ - slope * mx_
                        say("  fit (pinned hostalloc, 1 stream, sdma=%s): %.1f us fixed per copy + %.3f us/MB = %.1f GB/s asymptotic; a 1,356,800 B slot: %.0f us (%.1f GB/s effective)" %
                            (sdma, icpt, slope * 1e6, 1e3 / (slope * 1e6) if slope > 0 else 0, icpt + slope * 1356800, 1356800 / ((icpt + slope * 1356800) * 1e3)))
    s = [x for x in rows(os.path.join(d, "pcie_slots.tsv")) if x.get("status") == "ok"]
    if s:
        section("(C) the engine's expert-slot pattern: n copies of one blob (1,356,800 B default) per window, wait for all")
        for comp in sorted({x["compute"] for x in s}):
            for sdma in sorted({x["sdma"] for x in s}):
                rr = [x for x in s if x["compute"] == comp and x["sdma"] == sdma]
                if not rr:
                    continue
                say()
                say("compute=%s sdma=%s   (per variant: n:window-us@GB/s)" % (comp, sdma))
                for v in sorted({x["variant"] for x in rr}):
                    c = sorted((int(x["copies_per_window"]), fnum(x["window_us_med"]), fnum(x["gbs_median"])) for x in rr if x["variant"] == v)
                    say("  %-9s %s" % (v, "  ".join("%d:%.0fus@%.1f" % a for a in c)))
        best = max(s, key=lambda x: fnum(x["gbs_best"]))
        say()
        say("BEST slot-pattern %.2f GB/s = %.0f%% of %.1f: variant=%s n=%s compute=%s sdma=%s" % (fnum(best["gbs_best"]), pct(fnum(best["gbs_best"]), PCIE), PCIE,
                                                                                               best["variant"], best["copies_per_window"], best["compute"], best["sdma"]))
        # the engine's loop1 at n = 8 against the best alternative at n = 8
        for sdma in sorted({x["sdma"] for x in s}):
            for comp in sorted({x["compute"] for x in s}):
                e8 = [x for x in s if x["variant"] == "loop1" and x["copies_per_window"] == "8" and x["sdma"] == sdma and x["compute"] == comp]
                o8 = [x for x in s if x["variant"] != "loop1" and x["copies_per_window"] == "8" and x["sdma"] == sdma and x["compute"] == comp]
                if e8 and o8:
                    ob = max(o8, key=lambda x: fnum(x["gbs_median"]))
                    say("  n=8 sdma=%s compute=%s: engine loop1 %.1f GB/s (%.0f us), best other %s %.1f GB/s (%.0f us): %+.0f%%" %
                        (sdma, comp, fnum(e8[0]["gbs_median"]), fnum(e8[0]["window_us_med"]), ob["variant"], fnum(ob["gbs_median"]), fnum(ob["window_us_med"]),
                         100 * (fnum(ob["gbs_median"]) / max(fnum(e8[0]["gbs_median"]), 1e-9) - 1)))
    b = [x for x in rows(os.path.join(d, "pcie_batch.tsv")) if x.get("status") == "ok"]
    if b:
        section("hipMemcpyBatchAsync variants against the loop (n:window-us@GB/s)")
        for comp in sorted({x["compute"] for x in b}):
            for sdma in sorted({x["sdma"] for x in b}):
                say("compute=%s sdma=%s" % (comp, sdma))
                for v in sorted({x["variant"] for x in b}):
                    c = sorted((int(x["copies_per_window"]), fnum(x["window_us_med"]), fnum(x["gbs_median"]), fnum(x["issue_us_med"])) for x in b
                               if x["variant"] == v and x["compute"] == comp and x["sdma"] == sdma)
                    if c:
                        say("  %-9s %s   (issue us: %s)" % (v, "  ".join("%d:%.0fus@%.1f" % a[:3] for a in c), " ".join("%.0f" % a[3] for a in c)))


def human(n):
    for u, k in (("G", 1 << 30), ("M", 1 << 20), ("K", 1 << 10)):
        if n >= k:
            return "%d%s" % (n // k, u)
    return str(n)


def combined(d, dram_best):
    r = rows(os.path.join(d, "combined.tsv"))
    if not r:
        return
    section("(D) CPU streaming DRAM while H2D windows run from the same host RAM (8 copies of 1,356,800 B per window)")
    ext = []
    for x in r:
        kv = dict(p.split("=", 1) for p in x["extra"].split(";") if "=" in p)
        ext.append((x, kv))
    for sdma in sorted({x["sdma"] for x, _ in ext}):
        for nt in sorted({int(kv.get("cpu_threads", 0)) for _, kv in ext}):
            ph = {kv["phase"]: (x, kv) for x, kv in ext if x["sdma"] == sdma and int(kv.get("cpu_threads", 0)) == nt}
            if len(ph) < 3:
                continue
            cpu_alone = fnum(ph["cpu"][1]["cpu_gbs"])
            h2d_alone = fnum(ph["h2d"][1]["h2d_gbs"])
            cpu_both = fnum(ph["both"][1]["cpu_gbs"])
            h2d_both = fnum(ph["both"][1]["h2d_gbs"])
            say("sdma=%s cpu_threads=%-2d: cpu alone %.1f GB/s -> with H2D %.1f (%+.0f%%); h2d alone %.1f GB/s -> with CPU load %.1f (%+.0f%%); window median %.0f -> %.0f us" %
                (sdma, nt, cpu_alone, cpu_both, 100 * (cpu_both / max(cpu_alone, 1e-9) - 1), h2d_alone, h2d_both, 100 * (h2d_both / max(h2d_alone, 1e-9) - 1),
                 fnum(ph["h2d"][0]["window_us_med"]), fnum(ph["both"][0]["window_us_med"])))
            say("    DRAM total with both: %.1f GB/s (%.0f%% of %.1f); the H2D copies read host RAM at %.1f GB/s" % (cpu_both + h2d_both, pct(cpu_both + h2d_both, DRAM), DRAM, h2d_both))


def verdicts(d, dram_best):
    section("READING THE TABLES (the box agent copies the numbers, not these lines, into TEST_LEDGER.md)")
    say("- DRAM: if the best read is below ~85%% of %.1f GB/s, look at place / pages / pf of the BEST line; if one CCD alone is near the both-CCD maximum, the" % DRAM)
    say("  wall is the memory controller, not the CCD links, and core count beyond the knee buys nothing.")
    say("- Kernel: the fraction of the measured read ceiling says how much a better kernel or schedule could add; static vs dyn, hot vs cold say whether row")
    say("  ownership (static partition) changes anything on this CPU.")
    say("- PCIe: 'BEST' per direction against %.1f; the fit line gives the fixed cost per copy; slot-pattern loop1 vs contig at the same n separates per-copy cost from the" % PCIE)
    say("  link; sdma=0 against sdma=1 says whether the copy engine or the blit kernels are the limit; compute rows say whether a running kernel slows the copies.")


def main():
    global DRAM, PCIE, PCIE_RAW
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return 2
    d = args[0]
    i = 1
    while i + 1 < len(args):
        if args[i] == "--dram-ceiling":
            DRAM = float(args[i + 1])
        elif args[i] == "--pcie-ceiling":
            PCIE = float(args[i + 1])
        elif args[i] == "--pcie-raw":
            PCIE_RAW = float(args[i + 1])
        i += 2
    meta = os.path.join(d, "meta.txt")
    if os.path.exists(meta):
        for l in open(meta).read().splitlines():
            if "current_link_speed" in l or "GT/s" in l or l.startswith("Model name"):
                say(l)
    best = dram_read(d)
    dram_copy(d)
    dram_pf(d, best)
    iq(d, best)
    pcie(d)
    combined(d, best)
    verdicts(d, best)
    return 0


if __name__ == "__main__":
    sys.exit(main())
