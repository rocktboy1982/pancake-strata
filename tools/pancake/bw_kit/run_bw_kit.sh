#!/usr/bin/env bash
# tools/pancake/bw_kit/run_bw_kit.sh - the bandwidth measurement kit (MOD_PLAN.md section 5 item 15), run by the BOX agent on an IDLE box (engine stopped, no
# build, no other GPU or CPU job).  Standalone benchmarks: no model is loaded.
#
#   bash tools/pancake/bw_kit/run_bw_kit.sh OUTDIR [BUILD_DIR] [STAGES]
#     OUTDIR     where the TSVs go, e.g. bench/results/<date>-bw-kit
#     BUILD_DIR  the engine's HIP build directory that holds bw_iq_rows (default build-hip); built here with: cmake --build BUILD_DIR --target bw_iq_rows
#     STAGES     letters to run, default "dibpc": d = DRAM (kit a), i = IQ2_XS row kernel (kit b), p = PCIe sizes + slot pattern (kit c),
#                b = hipMemcpyBatchAsync variants (needs a HIP header with it; skipped when the build fails), c = combined CPU + H2D (kit d)
# Takes about 15 to 25 minutes in all (d about 3, i about 6, p about 8, b 1, c 2).  Each stage writes its own TSV; the last step runs analyze_bw.py.
# Nothing here changes a setting of the machine (read-only checks only).  Needs g++, hipcc, python3.
set -u
OUT="${1:?usage: run_bw_kit.sh OUTDIR [BUILD_DIR] [STAGES]}"
BUILD="${2:-build-hip}"
STAGES="${3:-dibpc}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT"
BIN="$OUT/bin"
mkdir -p "$BIN"

{
  date -Is
  uname -a
  lscpu | head -40
  echo "--- thp"; cat /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/defrag 2>/dev/null
  grep -E "HugePages|Hugepagesize|MemTotal|MemAvailable" /proc/meminfo
  echo "--- governor"; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null
  echo "--- pcie link"; for d in /sys/bus/pci/devices/*; do if [ -f "$d/vendor" ] && [ "$(cat "$d/vendor")" = "0x1002" ] && [ -f "$d/current_link_speed" ]; then echo "$d $(cat "$d/current_link_speed") x$(cat "$d/current_link_width") (max $(cat "$d/max_link_speed") x$(cat "$d/max_link_width"))"; fi; done
  echo "--- iommu"; dmesg 2>/dev/null | grep -i -E "iommu|amd-vi" | head -5
  echo "--- rocm"; hipcc --version 2>/dev/null | head -3
  echo "--- load"; uptime
} > "$OUT/meta.txt" 2>&1

# a quiet machine or nothing: refuse to measure beside a running engine
if pgrep -x strata >/dev/null 2>&1 || pgrep -f "strata serve" >/dev/null 2>&1; then
  echo "run_bw_kit: an engine is running; stop it first (the kit needs an idle box)" >&2
  exit 3
fi

have() { case "$STAGES" in *"$1"*) return 0;; *) return 1;; esac; }

if have d; then
  g++ -O3 -std=c++17 -pthread -o "$BIN/dram_bw" "$HERE/dram_bw.cpp" || exit 1
  # (a) read scaling: placements x page sizes x thread counts
  "$BIN/dram_bw" --gib 4 --test read --place spread,ccd0,ccd1,smt --pages 2m,4k --threads 1,2,3,4,6,8,10,12,14,16,24,32 --reps 5 > "$OUT/dram_read.tsv"
  # copy (STREAM Copy: bytes read + bytes written), normal and non-temporal stores
  "$BIN/dram_bw" --gib 2 --test copy,copynt --place spread --pages 2m --threads 1,2,4,8,12,16,24,32 --reps 5 > "$OUT/dram_copy.tsv"
  # prefetch distance and load kind at the thread counts the pool uses (8 = one CCD full, 16 = both CCDs, 15 = the engine's workers)
  "$BIN/dram_bw" --gib 4 --test read --place spread --pages 2m --threads 1,8,15,16 --load 0,2 --pf 0,128,256,512,1024,2048,4096,8192,16384 --reps 5 > "$OUT/dram_pf.tsv"
  "$BIN/dram_bw" --gib 4 --test read --place spread --pages 2m --threads 1,8,15,16 --load 1 --pf 0 --reps 5 >> "$OUT/dram_pf.tsv"
fi

if have i; then
  if cmake --build "$BUILD" --target bw_iq_rows -j2 > "$OUT/bw_iq_rows.build.log" 2>&1; then
    IQ="$BUILD/bw_iq_rows"
    # (b) cold: experts drawn from the whole 4 GiB (every call is a DRAM read); the pool's 15 workers + host = 16, 24 and 32 use SMT siblings
    "$IQ" --gib 4 --threads 1,2,4,8,12,15,16,24,32 --mode dyn,static,static-ccd,ccd-expert --distinct 8 --calls 3000 --pool-experts 0 > "$OUT/iq_rows_cold.tsv"
    # fewer experts per call (the window's CPU share is often 2 to 4 experts)
    "$IQ" --gib 4 --threads 8,15,16 --mode dyn,static,static-ccd,ccd-expert --distinct 3 --calls 4000 --pool-experts 0 > "$OUT/iq_rows_cold3.tsv"
    # hot set: the same few experts again and again (the case where per-core ownership could keep rows in L2 / L3)
    "$IQ" --gib 4 --threads 8,15,16 --mode dyn,static,static-ccd,ccd-expert --distinct 8 --calls 4000 --pool-experts 8,24,64 > "$OUT/iq_rows_hot.tsv"
    # the same kernel with other prefetch settings (STRATA_IQ_PREFETCH is read by the kernel)
    for pf in 0 1024 2048 4096 8192 16384; do
      STRATA_IQ_PREFETCH=$pf "$IQ" --gib 4 --threads 15,16 --mode dyn,static --distinct 8 --calls 2000 --pool-experts 0 | sed "s/^/pf$pf\t/" > "$OUT/iq_rows_pf$pf.tsv"
    done
  else
    echo "run_bw_kit: bw_iq_rows did not build (see $OUT/bw_iq_rows.build.log)" >&2
  fi
fi

HIPFLAGS="-O2 -std=c++17 --offload-arch=gfx1100"
if have p || have c; then
  hipcc $HIPFLAGS -o "$BIN/pcie_bw" "$HERE/pcie_bw.hip.cpp" -lpthread || { echo "run_bw_kit: pcie_bw did not build" >&2; exit 1; }
fi

if have p; then
  : > "$OUT/pcie_sizes.tsv"
  : > "$OUT/pcie_slots.tsv"
  first=1
  for sdma in 1 0; do
    # (c) size sweep, 4 KiB .. 1 GiB (step x4), all host kinds, 1/2/4 streams, both directions
    HSA_ENABLE_SDMA=$sdma "$BIN/pcie_bw" --mode sizes --dir h2d,d2h --host engine,hostalloc,reg2m,reg4k,pageable --streams 1,2,4 --min 4096 --max 1073741824 --total-mib 1024 --reps 5 > "$OUT/.sizes.$sdma"
    # the slot pattern, with and without a concurrent compute / VRAM kernel (loop variants only here; the batch variants are stage b)
    for comp in none alu vram; do
      HSA_ENABLE_SDMA=$sdma "$BIN/pcie_bw" --mode slots --variants loop1,loop2,loop4,contig,gather --compute $comp --n-slots 1,2,4,8,16 --iters 400 --check 1 > "$OUT/.slots.$sdma.$comp"
    done
    for f in "$OUT/.sizes.$sdma" "$OUT"/.slots.$sdma.*; do
      if [ "$first" = 1 ]; then head -1 "$f" > "$OUT/pcie_sizes.tsv"; cp "$OUT/pcie_sizes.tsv" "$OUT/pcie_slots.tsv"; first=0; fi
    done
    tail -n +2 "$OUT/.sizes.$sdma" >> "$OUT/pcie_sizes.tsv"
    for f in "$OUT"/.slots.$sdma.*; do tail -n +2 "$f" >> "$OUT/pcie_slots.tsv"; done
  done
  # the engine's own pattern with sequential (adjacent) slots, the staged-layout upper bound
  HSA_ENABLE_SDMA=1 "$BIN/pcie_bw" --mode slots --variants loop1,contig --pattern seq --n-slots 8 --iters 400 | tail -n +2 >> "$OUT/pcie_slots.tsv"
  rm -f "$OUT"/.sizes.* "$OUT"/.slots.*
fi

if have b; then
  if hipcc $HIPFLAGS -DPCIE_BATCH=1 -o "$BIN/pcie_bw_batch" "$HERE/pcie_bw.hip.cpp" -lpthread > "$OUT/pcie_bw_batch.build.log" 2>&1; then
    : > "$OUT/pcie_batch.tsv"
    for sdma in 1 0; do
      for comp in none alu; do
        HSA_ENABLE_SDMA=$sdma "$BIN/pcie_bw_batch" --mode slots --variants loop1,batch,batch-ce,batch-ovl,contig --compute $comp --n-slots 1,4,8,16 --iters 400 --check 1 > "$OUT/.b.tsv"
        if [ ! -s "$OUT/pcie_batch.tsv" ]; then head -1 "$OUT/.b.tsv" > "$OUT/pcie_batch.tsv"; fi
        tail -n +2 "$OUT/.b.tsv" >> "$OUT/pcie_batch.tsv"
      done
    done
    rm -f "$OUT/.b.tsv"
  else
    echo "run_bw_kit: the batch variant did not build (HIP header without hipMemcpyBatchAsync?), see $OUT/pcie_bw_batch.build.log" >&2
  fi
fi

if have c; then
  # (d) the CPU streams DRAM while H2D windows run: cpu alone, h2d alone, both
  HSA_ENABLE_SDMA=1 "$BIN/pcie_bw" --mode combined --cpu-threads 4,8,15,16 --place spread --secs 2 --n-slots 8 > "$OUT/combined.tsv"
  HSA_ENABLE_SDMA=0 "$BIN/pcie_bw" --mode combined --cpu-threads 8,15 --place spread --secs 2 --n-slots 8 | tail -n +2 >> "$OUT/combined.tsv"
fi

python3 "$HERE/analyze_bw.py" "$OUT" | tee "$OUT/summary.txt"
