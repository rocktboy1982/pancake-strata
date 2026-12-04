#!/bin/sh
# q3kprobe.sh - READ-ONLY smoke probe of the rewritten Q3_K census profiler start.  Starts NO engine, uses NO GPU, writes only under $P (a new directory).  Run: sh q3kprobe.sh
# Checks, against the REAL box files: (1) python3 imports of the driver's helper modules from the q20wt worktree, (2) the driver's --dry-run (reads the preset + the GGUF header for the tokenizer,
# builds the prompts, prints the engine command; no engine), (3) rocprofv3 --help lists the flags the stage passes, (4) q3k_phase_census.py on the REAL gpuprof2 kernel trace + phases.json
# (the proof that the raw rocprofv3 CSV + the driver's phases.json format parse), (5) the driver's env handling (--env value reaches the printed ENV dict, STRATA_DECODE_TIMING dropped).
D=/home/dan/clone-of-d/pancake-box/leads-test
P=$D/hl/q3kprobe
B=$D/q3kcensus
WT=$D/q20wt
ROCM=/opt/rocm/core-10.0
mkdir -p "$P/stage/probes" || exit 2
cp "$P/q3k_profile_driver.py" "$P/q3k_phase_census.py" "$P/stage/" 2>/dev/null
cp "$B/q3k_census.py" "$P/stage/" && cp "$B/probes/trace_common.py" "$P/stage/probes/" || { echo "FAIL cannot stage q3k_census.py / trace_common.py"; exit 2; }
echo "== 1. imports (python3 $(python3 --version 2>&1))"
python3 -B - "$WT" <<'PY'
import sys
wt = sys.argv[1]
sys.path.insert(0, wt + "/tools/pancake/box_chains"); sys.path.insert(0, wt + "/terminal/tools")
import learn_profile_driver as L, profile_driver as P
import strata_tokenizer as ST
print("OK imports: L.Engine", hasattr(L, "Engine"), "P.corpus_ids", hasattr(P, "corpus_ids"), "ST.Tokenizer.from_gguf", hasattr(ST.Tokenizer, "from_gguf"))
PY
echo "rc=$?"
echo "== 2. driver --dry-run, arm exact_rh env, preset = the resolved cfg.json of the failed attempts"
python3 -B "$P/stage/q3k_profile_driver.py" --repo "$WT" --preset "$B/cfg.json" --exe "$D/build-q3k/strata" --rocm "$ROCM" \
  --env STRATA_RDNA_Q3K=exact --env STRATA_RDNA_Q3K_REPACK=1 --phases-out "$P/dry-phases.json" --dry-run > "$P/dry.out" 2>&1
echo "rc=$?"; cut -c1-700 "$P/dry.out" | head -12
grep -c "STRATA_DECODE_TIMING" "$P/dry.out" | sed 's/^/STRATA_DECODE_TIMING mentions in output (expect 0): /'
ls -l "$D/build-q3k/" | head -3; ls -l "$D/build-q3k/"*trata 2>/dev/null | head -2
echo "== 3. rocprofv3 flags"
LD_LIBRARY_PATH=$ROCM/lib "$ROCM/bin/rocprofv3" --help > "$P/rocprof-help.txt" 2>&1; echo "help rc=$?"
for f in -- --kernel-trace --stats --output-format --output-directory "-d" "-o"; do printf '%s: ' "$f"; grep -c -e " $f[ ,=]\|^ *$f\|, $f" "$P/rocprof-help.txt"; done
echo "== 4. q3k_phase_census.py on the real gpuprof2 trace (IQ2_XS build-mrg run of 2026-12-02: the format check; Q3_K share there is whatever it is)"
G=$D/results/gpuprof2/p1-stack
python3 -B -I "$P/stage/q3k_phase_census.py" "$G/prof_kernel_trace.csv" "$G/phases.json" --phase decode_short --arm probe-gpuprof2 > "$P/census-probe.txt" 2>&1
echo "rc=$?"; head -14 "$P/census-probe.txt" | cut -c1-200; grep '^Q3K_CENSUS' "$P/census-probe.txt"
echo "PROBE_DONE (files in $P)"
