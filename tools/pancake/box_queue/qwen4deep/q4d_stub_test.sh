#!/bin/sh
# q4d_stub_test.sh - stub dry-run of the q4d package under `sh -u`: scratch tree, stub harness / cmake / tuner / ROCm, real python for q4d_spec.py / q4d_sum.py / q4d_queue.py.  PC-written 2026-12-05.
# NOTHING touches the real box tree: every path is under a mktemp dir.  Env: Q4D_TEST_PY (python, default python3), Q4D_TEST_PKG (dir with q4d_*; default the dir of this script),
#   Q4D_TEST_Q4 (dir with the q4 package's q4_common.sh; default ../qwen4box next to this dir, on the box $D/q4), Q4D_TEST_BOXRAW (dir with q4-preset-base-bf16.json; default ./box).
# Output: one line per check  ok|FAIL name; last line RESULT fail=N.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PKG=${Q4D_TEST_PKG:-$HERE}
Q4SRC=${Q4D_TEST_Q4:-$HERE/../qwen4box}
RAW=${Q4D_TEST_BOXRAW:-$HERE/box}
PYB=${Q4D_TEST_PY:-python3}
S=$(mktemp -d "${TMPDIR:-/tmp}/q4dstub.XXXXXX") || exit 2
FAIL=0
ck() { if [ "$2" = 0 ]; then echo "ok   $1"; else echo "FAIL $1"; FAIL=$((FAIL+1)); fi; }
mkdir -p "$S/q4/gen" "$S/q4d" "$S/results/q4" "$S/pos27wt/tools/pancake" "$S/build-q4l-102" "$S/build-hb-102" "$S/q4lwt/engine/cmake" "$S/q4lwt/terminal/tools/hip" "$S/rocm/lib/cmake/hip" "$S/rocm/lib/cmake/hipblaslt" "$S/rocm/bin" "$S/rocm/lib/llvm/bin" "$S/state" "$S/tmp" "$S/hdd" "$S/bin"
cp "$Q4SRC/q4_common.sh" "$S/q4/"; cp "$PKG"/q4d_*.sh "$PKG"/q4d_*.py "$S/q4d/"; cp "$RAW/q4-preset-base-bf16.json" "$S/q4/gen/"
echo bf16 > "$S/q4/mtp_route.txt"; echo 0 > "$S/results/q4make.rc"; echo 0 > "$S/results/q4proof.rc"; echo "117c554a8 stub" > "$S/results/q4make-head.txt"
printf '#!/bin/sh\necho stub\n' > "$S/build-q4l-102/strata"; chmod +x "$S/build-q4l-102/strata"
: > "$S/rocm/lib/cmake/hip/hip-config.cmake"; : > "$S/rocm/lib/cmake/hipblaslt/hipblaslt-config.cmake"
printf '#!/bin/sh\nexec "%s" "$@"\n' "$PYB" > "$S/bin/py"; chmod +x "$S/bin/py"
cat > "$S/q4lwt/engine/cmake/strata_geometry.cmake" <<'EOT'
if(NOT STRATA_GEOMETRY_FILE AND STRATA_GEOMETRY STREQUAL "q4_lite")
  add_compile_definitions(STRATA_WITH_LOOP=1)
endif()
if(NOT STRATA_GEOMETRY_FILE AND STRATA_GEOMETRY STREQUAL "q4_lite" AND STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP)
  add_compile_definitions(STRATA_Q4_OPT=1)
endif()
if(NOT STRATA_GEOMETRY STREQUAL "flash_next")
  # --kv fp8 is compiled into the non-default geometries only
  add_compile_definitions(STRATA_KV_FP8=1)
endif()
EOT
printf '# stock\nSTRATA_HIPBLASLT_TUNING_V1 gfx1100 100500\nbf16 10240 2560 10240 1024 971\nbf16 4096 2048 4096 4096 777\n' > "$S/q4lwt/terminal/tools/hip/gfx1100-hipblaslt-100500.txt"
# --- stub cmake / ninja / tuner / lint / harness
cat > "$S/bin/cmake" <<'EOT'
#!/bin/sh
# stub: configure writes CMakeCache + build.ninja (+ the compile-definition census from the SOURCE file), build writes the binary
if [ "$1" = "--build" ]; then B=$2; [ "${STUB_BUILD_FAIL:-0}" = 1 ] && { echo "FAILED: foo.o"; echo "x.cu:1:1: error: stub failure"; exit 1; }; printf '#!/bin/sh\necho stub\n' > "$B/strata"; chmod +x "$B/strata"; echo "[1/1] built"; exit 0; fi
while [ $# -gt 0 ]; do case "$1" in -S) SRC=$2; shift;; -B) B=$2; shift;; esac; shift; done
echo "STRATA_GEOMETRY:STRING=q4_lite" > "$B/CMakeCache.txt"
echo "-- strata: compiled geometry q4_lite ($SRC)"
: > "$B/build.ninja"
grep -v '^ *#' "$SRC/cmake/strata_geometry.cmake" | grep 'add_compile_definitions' | sed 's/add_compile_definitions(/DEFINES = -D/;s/)//' >> "$B/build.ninja"
# the Q4_OPT condition: the define is only in effect when the guarding if() has no HIP fence
if grep -B1 'add_compile_definitions(STRATA_Q4_OPT=1)' "$SRC/cmake/strata_geometry.cmake" | head -1 | grep -q STRATA_ENABLE_HIP; then sed -i '/STRATA_Q4_OPT/d' "$B/build.ninja"; fi
exit 0
EOT
printf '#!/bin/sh\nexit 0\n' > "$S/bin/ninja"
cat > "$S/build-hb-102/tune_hipblaslt" <<'EOT'
#!/bin/sh
# stub tuner: --case dtype,T,N,K,ldy ... --tuning-out FILE
OUT=""; CASES=""
while [ $# -gt 0 ]; do case "$1" in --case) CASES="$CASES $2"; shift;; --tuning-out) OUT=$2; shift;; esac; shift; done
[ -n "$OUT" ] || exit 2
{ echo "STRATA_HIPBLASLT_TUNING_V1 gfx1100 ${STUB_TUNE_VER:-100500}"
  for c in $CASES; do dt=${c%%,*}; r=${c#*,}; t=${r%%,*}; r=${r#*,}; n=${r%%,*}; r=${r#*,}; k=${r%%,*}; l=${r#*,}; echo "$dt $n $k $l $t 1251"; done; } > "$OUT"
EOT
chmod +x "$S/build-hb-102/tune_hipblaslt" "$S/bin/cmake" "$S/bin/ninja"
printf '#!/usr/bin/env python3\nimport sys\nsys.exit(0)\n' > "$S/pos27wt/tools/pancake/spec_lint.py"
cat > "$S/pos27wt/tools/pancake/abtest.py" <<'EOT'
import json, sys, time
spec = json.load(open(sys.argv[1])); out = sys.argv[sys.argv.index("--out") + 1]
tier = sys.argv[sys.argv.index("--tier") + 1]
pre = json.load(open(spec["base"])); log = open(pre["log"], "a")
arms = [a for a in spec["arms"]]
order = arms + (arms[::-1] + arms if tier == "confirm" else [])
kind = spec["note"][:8]
t = 0
for name in order:
    a = spec["arms"][name]
    args = list(pre["args"])
    for k, v in (a.get("args") or {}).items():
        if k in args:
            i = args.index(k); n = 2 if i + 1 < len(args) and not args[i + 1].startswith("--") else 1; del args[i:i + n]
        if v is not None: args += [k] + ([str(v)] if v != "" else [])
    cfg = dict(pre); cfg.update(a.get("config") or {})
    if cfg.get("qwen4_mtp"):
        args = [x for x in args if x not in ("--spec",)]
        args += ["--mtp", cfg["qwen4_mtp"], "--spec", str(cfg.get("qwen4_mtp_spec", 3)), "--spec-min-p", "0.5"]
    exe = a.get("exe") or pre["exe"]
    log.write("[strata] 2026-12-05 10:00:%02d engine started: %s --serve %s\n" % (t % 60, exe, " ".join(args)))
    log.write("strata generate: PLE table %s in 1.0 s\n" % ("locked in RAM (--ple-io ram chosen by the residency policy)" if "mmap" not in args else "loaded (not locked) (--ple-io ram)")) if "--ple-io" not in args or "ram" in args else None
    log.write("strata generate: expert cache 8606 slots, 13.66 GiB of VRAM; policy is\n")
    rows = []
    for c in spec["cases"]:
        for r in range(2):
            rows.append({"prompt": 40, "prompt_tps": 3000.0 + r, "gen": 512, "decode_tps": 100.0 + 5 * (name == "k3") + r, "accept": 0.8, "case": c})
            log.write("strata serve: prompt 40 tokens = 35 reused + 5 read in 21 ms (236.9 tok/s), 512 generated in 3864 ms (100.0 tok/s), drafts accepted 298 of 346, 1 checkpoints\n")
    if name == "s3stock":
        log.write("strata serve: non-finite logits (#879) in a prompt window at position 2210 (row 0): its tokens are not emitted\n")
    if name == "tab":
        log.write("prefill gemm: hipBLASLt tuning enabled (90 rows, gfx1100, version 100500)\n")
    if name == "pfprof":
        log.write("strata prefill timing: 2902 tokens, GPU timeline 1000 ms, wall 1100 ms, host staging 10 ms: hc read 100 (10.0%) hc read: down+silu 60 (6.0%) hc read: up 30 (3.0%) qsa proj 40 (4.0%) gemm gate/up 400 (40.0%) gemm down 200 (20.0%) router+shared 50 (5.0%)\n")
    if name == "dprof":
        log.write("strata decode GPU stages (ms/window): hc 2.1 moe 3.2 gdn 1.9\n")
    open(out, "a").write(json.dumps({"t": "2026-12-05 10:%02d:00" % (t % 60), "rep": 0, "arm": name, "attempt": 0, "clean": True, "rows": rows}) + "\n")
    t += 1
EOT
export Q4D_D=$S Q4_D=$S Q4_HDDROOT=$S/hdd Q4_NVME=$S Q4_NVME_FLOOR_GIB=1 Q4_HDD_KEEP_GIB=1 Q4_PY=$S/bin/py Q4D_ROCM=$S/rocm Q4_CMAKE=$S/bin/cmake Q4_NINJA=$S/bin/ninja Q4D_HARNESS=$S/pos27wt
export PATH=$S/bin:$PATH
# ---------------------------------------------------------------- syntax
for f in "$PKG"/q4d_*.sh; do sh -n "$f"; ck "sh -n $(basename "$f")" $?; done
for f in "$PKG"/q4d_*.py; do "$PYB" -c "import ast,sys; ast.parse(open(sys.argv[1],encoding='utf-8').read())" "$f"; ck "py syntax $(basename "$f")" $?; done
# LF only
for f in "$PKG"/q4d_*; do ! grep -q "$(printf '\r')" "$f"; ck "LF only $(basename "$f")" $?; done
# ---------------------------------------------------------------- fixpreset
sh -u "$S/q4d/q4d_fixpreset.sh" > "$S/fp.out" 2>&1; ck "fixpreset rc 0" $?
[ -f "$S/results/q4/q4-preset-bf16.json" ]; ck "fixpreset wrote results/q4/q4-preset-bf16.json" $?
sh -u "$S/q4d/q4d_fixpreset.sh" > "$S/fp2.out" 2>&1; grep -q "already in place" "$S/fp2.out"; ck "fixpreset idempotent" $?
# ---------------------------------------------------------------- runs
for k in nan spec minp ple prof; do
  sh -u "$S/q4d/q4d_run.sh" $k > "$S/run-$k.out" 2>&1; rc=$?; ck "run $k rc 0 (got $rc)" $([ $rc = 0 ] && echo 0 || echo 1)
  grep -q "^Q4D_VERDICT kind=$k" "$S/results/q4d/q4d$k.log" ; ck "run $k prints a verdict" $?
done
grep -q "clean=" "$S/results/q4d/q4dnan.log"; ck "nan: clean list" $?
[ -f "$S/results/q4d/safe.env" ] && grep -q "^Q4D_RESERVE=" "$S/results/q4d/safe.env"; ck "nan wrote safe.env" $?
grep -q "s3stock .*UNSTABLE" "$S/results/q4d/q4dnan.log"; ck "nan: the NaN arm is UNSTABLE" $?
grep -q "DENSE_UPPER_PCT=" "$S/results/q4d/q4dprof.verdict"; ck "prof verdict file" $?
grep -q "VERDICT=GO" "$S/results/q4d/q4dprof.verdict"; ck "prof stub: 29.0% dense candidates -> GO" $?
grep -q "dflt_locked=yes" "$S/results/q4d/q4dple.log"; ck "ple: the default arm shows the lock" $?
# the spec arms carry the window cap and never --spec as an arg
"$PYB" - "$S/q4d/gen/1811-q4dspec.json" <<'EOT'
import json, sys
d = json.load(open(sys.argv[1]))
ok = set(d["arms"]) == {"k2", "k3", "k4"} and all(a["args"].get("--mtp-max-t") in ("2", "3", "4") and "--spec" not in a["args"] and a["config"]["qwen4_mtp_spec"] == 4 for a in d["arms"].values())
sys.exit(0 if ok and d["drift_check"] is False else 1)
EOT
ck "spec 1811: arms k2/k3/k4 = --spec 4 via config + --mtp-max-t K, no --spec / --spec-min-p arg" $?
"$PYB" - "$S/q4d/gen/1812-q4dminp.json" <<'EOT'
import json, sys
d = json.load(open(sys.argv[1]))
ok = d.get("share_start") is True and d["arms"]["minp30"]["request_overrides"] == {"spec_min_p": 0.3} and "base-late" in d["arms"]
sys.exit(0 if ok else 1)
EOT
ck "spec 1812: shared start with request_overrides" $?
# tune / hlt need the verdict GO (the prof stub wrote GO)
sh -u "$S/q4d/q4d_tune.sh" > "$S/tune.out" 2>&1; ck "tune rc 0" $?
[ -s "$S/results/q4d/gfx1100-hipblaslt-100500-q4.txt" ]; ck "tune wrote the merged table" $?
N=$(grep -vc '^#\|^STRATA_' "$S/results/q4d/gfx1100-hipblaslt-100500-q4.txt"); [ "$N" -ge 69 ]; ck "table rows >= 69 (got $N)" $?
grep -q "bf16 10240 2560 10240 1024 971" "$S/results/q4d/gfx1100-hipblaslt-100500-q4.txt"; ck "stock row kept" $?
[ "$(grep -c "bf16 4096 2048 4096 4096" "$S/results/q4d/gfx1100-hipblaslt-100500-q4.txt")" = 1 ]; ck "re-tuned key replaces the stock row (no duplicate)" $?
sh -u "$S/q4d/q4d_run.sh" hlt > "$S/run-hlt.out" 2>&1; ck "run hlt rc 0" $?
grep -q "tab_proof=applied" "$S/results/q4d/q4dhlt.log"; ck "hlt: table proof" $?
STUB_TUNE_VER=100401 sh -u "$S/q4d/q4d_tune.sh" > "$S/tune2.out" 2>&1; [ $? = 1 ]; ck "tune refuses a header version mismatch (rc 1)" $?
# the dead branch: a verdict below 10% refuses tune / hlt
echo "Q4D_VERDICT kind=prof DENSE_UPPER_PCT=4.0 VERDICT=DEAD(<10)" > "$S/results/q4d/q4dprof.verdict"
sh -u "$S/q4d/q4d_tune.sh" > "$S/tune3.out" 2>&1; [ $? = 2 ]; ck "tune refuses on DEAD (rc 2)" $?
rm -f "$S/results/q4dhlt.rc"; sh -u "$S/q4d/q4d_run.sh" hlt > "$S/run-hlt2.out" 2>&1; [ $? = 2 ]; ck "hlt refuses on DEAD (rc 2)" $?
# ---------------------------------------------------------------- make (fp8 / opt) and fp8 run
sh -u "$S/q4d/q4d_make.sh" fp8 > "$S/mk-fp8.out" 2>&1; ck "make fp8 rc 0" $?
[ -x "$S/build-q4l-nofp8-102/strata" ] && [ "$(grep -c 'STRATA_KV_FP8' "$S/q4lwt/engine/cmake/strata_geometry.cmake")" -ge 1 ]; ck "fp8 build exists and the ORIGINAL cmake still has the define" $?
[ "$(grep -c 'STRATA_KV_FP8' "$S/q4dwt-fp8/engine/cmake/strata_geometry.cmake")" = 0 ]; ck "fp8 copy has no define" $?
sh -u "$S/q4d/q4d_run.sh" fp8 > "$S/run-fp8.out" 2>&1; ck "run fp8 rc 0" $?
grep -q "nofp8" "$S/results/q4d/q4dfp8.log"; ck "fp8 table has the nofp8 arm" $?
sh -u "$S/q4d/q4d_make.sh" opt > "$S/mk-opt.out" 2>&1; ck "make opt rc 0 (stub build ok)" $?
STUB_BUILD_FAIL=1 sh -u "$S/q4d/q4d_make.sh" opt > "$S/mk-opt2.out" 2>&1; rc=$?; [ $rc = 0 ] && grep -q "^fail" "$S/results/q4d/q4dmkopt.result"; ck "make opt: a failed build is a RESULT (rc 0, result=fail)" $?
[ -s "$S/results/q4d/q4dmkopt.errors.txt" ]; ck "make opt: error list written" $?
rm -rf "$S/build-q4l-nofp8-102"; STUB_BUILD_FAIL=1 sh -u "$S/q4d/q4d_make.sh" fp8 > "$S/mk-fp8b.out" 2>&1; [ $? = 1 ]; ck "make fp8: a failed build is rc 1" $?
# ---------------------------------------------------------------- guards
echo 1 > "$S/results/q4proof.rc"; sh -u "$S/q4d/q4d_run.sh" spec > "$S/g1.out" 2>&1; [ $? = 2 ]; ck "run refuses when q4proof.rc != 0" $?; echo 0 > "$S/results/q4proof.rc"
sh -u "$S/q4d/q4d_run.sh" bogus > "$S/g2.out" 2>&1; [ $? = 2 ]; ck "run refuses an unknown kind" $?
# ---------------------------------------------------------------- queue installer
printf 'a|1|sh /x/a.sh\nnbft-q4-p2|5|sh /x/b.sh\nnbft-q4-d1|5|sh /x/c.sh\nz|1|sh /x/z.sh\n' > "$S/stages.txt"; : > "$S/run.log"
mkdir -p "$S/pos27wt/tools/pancake" "$S/build-hb-102"
LEADS_D=$S "$PYB" "$S/q4d/q4d_queue.py" --dry-run > "$S/q1.out" 2>&1; [ $? = 2 ]; ck "queue: --expect-last is required" $?
LEADS_D=$S "$PYB" "$S/q4d/q4d_queue.py" --dry-run --expect-last WRONG > "$S/q2.out" 2>&1; [ $? = 2 ]; ck "queue: wrong --expect-last refused" $?
LEADS_D=$S "$PYB" "$S/q4d/q4d_queue.py" --dry-run --group all --expect-last z > "$S/q3.out" 2>&1; rc=$?; ck "queue: dry run all (rc $rc)" $([ $rc = 0 ] && echo 0 || echo 1)
H0=$(sha256sum "$S/stages.txt" | cut -d' ' -f1)
LEADS_D=$S "$PYB" "$S/q4d/q4d_queue.py" --group all --expect-last z > "$S/q4.out" 2>&1; ck "queue: install all" $?
sed -n 1,3p "$S/stages.txt" | grep -q "^q4dpreset" 2>/dev/null; [ "$(sed -n 2p "$S/stages.txt" | cut -d'|' -f1)" = q4dpreset ] && [ "$(sed -n 3p "$S/stages.txt" | cut -d'|' -f1)" = q4dmkfp8 ] && [ "$(sed -n 4p "$S/stages.txt" | cut -d'|' -f1)" = q4dnan ] && [ "$(sed -n 5p "$S/stages.txt" | cut -d'|' -f1)" = nbft-q4-p2 ]; ck "queue: front lines sit before nbft-q4-p2" $?
[ "$(tail -n 1 "$S/stages.txt" | cut -d'|' -f1)" = q4dmkopt ]; ck "queue: tail ends with q4dmkopt" $?
! cut -d'|' -f3 "$S/stages.txt" | grep -q -e abtest -e strata -e cmake -e ninja -e ctest -e clang; ck "no gate word in any stage line" $?
[ "$(cut -d'|' -f1 "$S/stages.txt" | sort | uniq -d | wc -l)" = 0 ]; ck "no duplicate names" $?
LEADS_D=$S "$PYB" "$S/q4d/q4d_queue.py" --group all --expect-last q4dmkopt > "$S/q5.out" 2>&1; [ $? = 2 ]; ck "queue: a second install is refused" $?
LEADS_D=$S "$PYB" "$S/q4d/q4d_queue.py" --undo > "$S/q6.out" 2>&1; ck "queue: undo" $?
H1=$(sha256sum "$S/stages.txt" | cut -d' ' -f1); [ "$H0" = "$H1" ]; ck "queue: undo restores stages.txt byte-identical" $?
printf '2026-12-05 10:00:00 START nbft-q4-p2\n' > "$S/run.log"
LEADS_D=$S "$PYB" "$S/q4d/q4d_queue.py" --dry-run --group front --expect-last z > "$S/q7.out" 2>&1; [ $? = 2 ]; ck "queue: --before the RUNNING stage refused" $?
[ "${Q4D_TEST_KEEP:-0}" = 1 ] && echo "kept: $S" || rm -rf "$S"
echo "RESULT fail=$FAIL"
[ "$FAIL" = 0 ]
