#!/usr/bin/env python3
"""oth_sum.py - summaries for the others-test package.  Run with python3 -I (reads results written by the box scripts; never imports from the data dir).
   oth_sum.py RESULT_DIR STAGE          llama-bench jsonl arms -> markdown table (pp tok/s mean +- stddev per arm)
   oth_sum.py --kernels FILE            test-backend-ops perf console output -> markdown (type, op, m, n, k, us/run, effective TFLOPS)
   oth_sum.py --selftest                tiny synthetic check (used by the PC test)"""
import glob, json, os, re, sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")
LINE = re.compile(r"^\s*(MUL_MAT_ID|MUL_MAT)\((.*)\):\s+(\d+) runs - +([\d.]+) us/run - .*?([\d.]+) ([kMGT])FLOPS")
MULT = {"k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}

def kv(params):
    out = {}
    for part in re.split(r",(?=[a-z_0-9]+=)", params):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out

def kernels(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = LINE.match(ANSI.sub("", line.rstrip("\n")))
            if not m:
                continue
            op, params, runs, us, fl, unit = m.groups()
            p = kv(params)
            rows.append((p.get("type_a", "?"), op, p.get("m", "?"), p.get("n", "?"), p.get("k", "?"), p.get("n_mats", ""), p.get("b", ""), float(us), float(fl) * MULT[unit] / 1e12))
    print("| type | op | m | n (rows) | k | experts | b | us/run | eff. TFLOPS (ops of the whole op) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for t, op, m, n, k, e, b, us, tf in sorted(rows, key=lambda r: (r[0], r[1], int(r[3]) if r[3].isdigit() else 0, r[2], r[4])):
        print("| %s | %s | %s | %s | %s | %s | %s | %.1f | %.2f |" % (t, op, m, n, k, e, b, us, tf))
    print("\n%d cases.  Compare TFLOPS with the iu8 WMMA rate measured on this card (81.9 TOPS, wmma_rate) and the BF16 hipBLAS rate; llama.cpp's own report for MMQ is 36-40 TOPS (LEADS.md L2, third-party)." % len(rows))
    return len(rows)

def bench(d, stage):
    arms = sorted(glob.glob(os.path.join(d, stage + ".*.jsonl")))
    print("| arm | test | tok/s mean | +- stddev | n_ubatch | ncmoe | fa | model |")
    print("|---|---|---|---|---|---|---|---|")
    n = 0
    for a in arms:
        tag = a[len(os.path.join(d, stage)) + 1:-len(".jsonl")]
        if tag == "primer":
            continue
        with open(a, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                npr, ngen = r.get("n_prompt", 0), r.get("n_gen", 0)
                test = ("pp%d" % npr) if npr and not ngen else ("tg%d" % ngen if ngen and not npr else "pp%d+tg%d" % (npr, ngen))
                print("| %s | %s | %.1f | %.1f | %s | %s | %s | %s |" % (tag, test, r.get("avg_ts", 0.0), r.get("stddev_ts", 0.0), r.get("n_ubatch", "?"), r.get("n_cpu_moe", "?"), r.get("flash_attn", "?"), os.path.basename(str(r.get("model_filename", "?")))))
                n += 1
    print("\n%d rows.  The primer (cold run) is not in the table.  Decode rows (tg) are informational: never compare them with prompt rows." % n)
    return n

def selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "k.txt")
        with open(p, "w") as f:
            f.write("  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=256,n_used=8,b=1,m=512,n=512,k=2048,m_v=0,ids_offset=0,skip=0,scale_gran=0,scale_view=0):        10 runs -  1234.50 us/run -  4.29 GFLOP/run - \x1b[1;34m  3.48 TFLOPS\x1b[0m\n")
            f.write("  MUL_MAT(type_a=q6_K,type_b=f32,m=2048,n=512,k=512,bs=[1,1],nr=[1,1],per=[0,1,2,3],k_v=0,o=1):   100 runs -   100.00 us/run - 1.07 GFLOP/run - \x1b[1;34m 10.74 GFLOPS\x1b[0m\n")
        assert kernels(p) == 2
        with open(os.path.join(d, "S.a.jsonl"), "w") as f:
            f.write(json.dumps({"n_prompt": 512, "n_gen": 0, "avg_ts": 700.5, "stddev_ts": 3.2, "n_ubatch": 2048, "n_cpu_moe": 40, "flash_attn": 1, "model_filename": "/x/m.gguf"}) + "\n")
        assert bench(d, "S") == 1
    print("selftest ok")

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--selftest"]:
        selftest()
    elif a[:1] == ["--kernels"] and len(a) == 2:
        sys.exit(0 if kernels(a[1]) else 6)
    elif len(a) == 2:
        sys.exit(0 if bench(a[0], a[1]) else 6)
    else:
        print(__doc__); sys.exit(2)
