#!/bin/sh
# ft_run_d1r.sh q4-d1r [--check]   stage nbft-q4-d1r  = COPY of ft_run.sh (2026-12-06, owner click: REDUCE nbft-q4-d1), the original is untouched and still runs the full q4-d1.
#   Reduced d1: arms fastdec0 + hcsplit0 (+ trace only when FT_Q4PROFILE names an existing traced profile: the queued stage never set it, so its trace arm was an unreplaced placeholder = void).
#   Dropped (owner): spec2, spec4, minp35, minp70 (inert: the Qwen4 kind strips --spec-min-p) and the base start, IF d1r_base.py finds a COMPARABLE earlier base (q4dspec k3, else q4dnan s3stock); else the stage keeps its own base start.
#   The summary / verdict read the injected base with its provenance printed (D1R_BASE / D1R_INJECT lines).  Everything else = ft_run.sh below.
# ft_run.sh SLICE [--check]      stage nbft-SLICE      PC-written 2026-12-05, NOT RUN on the box.  Gate words live only in this file, never in a stage line.
# ONE SCREEN SLICE of the flag-tuning program (SCREEN-PLAN.md): one spec (ft_gen_specs.py), arms = warmup + base + 3-8 flag arms + base-late, one binary, one abtest run, hard cap 45 min.
#   SLICE: iq2-d1 iq2-p1 iq2-p2 iq2-p3 iq2-l1 (IQ2_XS stack) | iq3-w (IQ3_S winners spec made by ft_gen_iq3.py) | q36-d1 q36-p1 (Qwen3.6 Q4_K_XL; FT_STACK=q36orn for the Ornith winners) | q4-d1 q4-p1 q4-p2 (Qwen4, after the q4 package)
# Binary: $D/build-dev27-102/strata (q4: $D/build-q4l-102/strata); run it through the redirect shim:  RD_STAGE=nbft-SLICE RD_LABEL=ft-SLICE sh $D/nb/rd_run.sh build-dev27-102 sh $D/ft/ft_run.sh SLICE
# Guards (rc 2/3, nothing started): nbmake-dev27-102.rc 0 (q4: q4make.rc and q4proof.rc 0), binary present, tool tree + base preset present, disk floor 25 GiB, box not busy, no old result file.
# Steps: spec -> spec_lint (the repo linter of the tool tree) -> copy into bench/specs -> abtest screen under `timeout` (45 min) with the ENVIRON sampler -> ft_sum.py -> results/ft-SLICE.{jsonl,stdout,summary.txt,sum.json,rc}.
# Results never overwritten (rc 2 when ft-SLICE.jsonl exists).  --check: guards + spec + lint + the command line, nothing started.
# Overrides (stub tests ONLY): FT_D FT_NB FT_HOME FT_PY FT_EXE FT_TREE FT_CAP_S FT_PMIN FT_EVERY FT_NOGATE FT_STACK FT_Q4PRESET FT_Q4PROFILE FT_Q4TABLE FT_Q36VRAM FT_SPECDIR.
set -u
FT_D=${FT_D:-/home/dan/clone-of-d/pancake-box/leads-test}
NB_D=${NB_D:-$FT_D}; export NB_D
. "${FT_NB:-$FT_D/nb}/nb_common.sh"          # D N R NR say finish free_gib need_floor busy (the new-base package)
SL=${1:-}; CHECK=0; [ "${2:-}" = "--check" ] && CHECK=1
case "$SL" in q4-d1r) ;; *) echo "usage: ft_run_d1r.sh q4-d1r [--check]"; exit 2;; esac
STAGE=nbft-$SL; RCNAME=$STAGE
FT=${FT_HOME:-$D/ft}; PY=${FT_PY:-python3}; CAPS=${FT_CAP_S:-2700}
TREE=${FT_TREE:-$D/dev27wt}; ENVF=$D/env-dev27-102.sh
case "$SL" in
  iq2-*) STACK=iq2xs;; iq3-*) STACK=iq3s;; q36-*) STACK=q36q4;; q36o-*) STACK=q36orn;; q4-*) STACK=q4;; stack-*) STACK=${SL#stack-};;
esac
SLN=q4-d1        # Ornith winners-only slice = the q36 slice with only the arms that PROMOTED on Q4_K_XL
PREGEN=0; GENMARK=""
case "$SL" in iq3-w) PREGEN=1; GENMARK=$R/ft-iq3gen.none;; stack-*) PREGEN=1; GENMARK=$R/ft-stackgen-${SL#stack-}.none;; esac
if [ $PREGEN = 1 ] && [ -f "$GENMARK" ]; then say "SKIPPED $SL: the generator found no winners ($GENMARK)"; finish 0; fi
case "$STACK" in q4) EXE=${FT_EXE:-$D/build-q4l-102/strata};; *) EXE=${FT_EXE:-$D/build-dev27-102/strata};; esac
if [ "${FT_NOGATE:-0}" != 1 ]; then
  if [ "$STACK" = q4 ]; then
    [ "$(cat "$R/q4make.rc" 2>/dev/null)" = 0 ] || { say "ERROR results/q4make.rc is not 0 (stage q4make)"; finish 2; }
    [ "$(cat "$R/q4proof.rc" 2>/dev/null)" = 0 ] || { say "ERROR results/q4proof.rc is not 0: the MTP acceptance proof (drafts accepted > 0) did not pass: every Qwen4 arm would be void"; finish 2; }
    [ "$(cat "$R/q4base.rc" 2>/dev/null)" = 0 ] || say "WARN results/q4base.rc is not 0: no clean Qwen4 baseline yet (the screen has its own base arm; read q4base first)"
  else
    [ "$(cat "$R/nbmake-dev27-102.rc" 2>/dev/null)" = 0 ] || { say "ERROR results/nbmake-dev27-102.rc is not 0 (stage nbmake-dev27-102): the build is not USABLE"; finish 2; }
  fi
fi
[ -x "$EXE" ] || { say "ERROR binary $EXE missing"; finish 2; }
[ -f "$TREE/tools/pancake/abtest.py" ] || { say "ERROR no abtest tool in $TREE"; finish 2; }
need_floor "${FT_NVME:-/home/dan/clone-of-d}"
[ $CHECK = 1 ] || { busy && { say "ERROR box busy (a foreign measured job): refusing to start"; finish 3; }; }
# data guards per stack
case "$STACK" in
  iq2xs) s1=$(ls "${FT_DATA:-/home/dan/clone-of-d/Strata-data}"/models/IQ2_XS/*-00001-of-00002.gguf 2>/dev/null | head -1); [ -n "$s1" ] && [ ! -L "$s1" ] || { say "ERROR IQ2_XS shard 1 missing or parked (symlink)"; finish 2; };;
  iq3s)  s1=$(ls "${FT_DATA:-/home/dan/clone-of-d/Strata-data}"/models/IQ3_S/*-00001-of-00002.gguf 2>/dev/null | head -1); [ -n "$s1" ] && [ ! -L "$s1" ] || { say "ERROR IQ3_S shard 1 missing or parked (symlink): unpark first"; finish 2; };;
  q36q4) m=/home/dan/clone-of-d/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf; [ -f "${FT_Q36MODEL:-$m}" ] || { say "ERROR Qwen3.6 model file missing"; finish 2; };;
  q36orn) m=/home/dan/clone-of-d/Strata-data/models-new/ornith-Q4_K_M/Ornith-1.5-35B-Q4_K_M.gguf; [ -f "${FT_Q36MODEL:-$m}" ] || { say "ERROR Ornith model file missing"; finish 2; }; [ -L "${FT_Q36MODEL:-$m}" ] && say "WARN the Ornith file is a symlink (HDD): cold-load penalty, slow first starts are discarded by the regime canary";;
esac
case "$STACK" in q36*) P36=configs/pancake/qwen36-ud-q4_k_xl-q36-box.json
  if [ ! -f "$TREE/$P36" ]; then
    src=$D/p24wt/$P36; [ -f "$src" ] || src=$D/dev27wt/$P36
    [ -f "$src" ] && [ "$src" != "$TREE/$P36" ] && cp "$src" "$TREE/$P36" && say "copied the q36 base preset into $TREE/configs/pancake (a new file, nothing overwritten)"
    [ -f "$TREE/$P36" ] || { say "ERROR base preset $P36 missing in the tree (stage tfa_q36prep of the q36 package writes it)"; finish 2; }
  fi;;
  *) [ -f "$TREE/configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json" ] || { say "ERROR base preset missing in $TREE"; finish 2; };;
esac
SPECDIR=${FT_SPECDIR:-$R/ft-spec}; mkdir -p "$SPECDIR" "$R/ft-logs"
SLICE_ARG=$SL; GENX=""
if [ $PREGEN = 1 ]; then
  [ -s "$SPECDIR/ft-$SL.json" ] || { say "ERROR $SPECDIR/ft-$SL.json missing: made by ft_stack.sh (iq3gen / stackgen STACK) from the screen summaries"; finish 2; }
else
  [ "$STACK" = q4 ] && { GENX="--q4-preset ${FT_Q4PRESET:-$R/q4/q4-preset-bf16.json}"; [ -n "${FT_Q4PROFILE:-}" ] && GENX="$GENX --q4-profile $FT_Q4PROFILE"; [ -n "${FT_Q4TABLE:-}" ] && GENX="$GENX --q4-table $FT_Q4TABLE"; [ -f "${FT_Q4PRESET:-$R/q4/q4-preset-bf16.json}" ] || { say "ERROR the Qwen4 preset is missing (stage q4proof writes it)"; finish 2; }; }
  [ "$STACK" = q36q4 -o "$STACK" = q36orn ] && [ -n "${FT_Q36VRAM:-}" ] && GENX="$GENX --q36-expert-vram $FT_Q36VRAM"
  # shellcheck disable=SC2086
  ARMSX="--arms fastdec0,hcsplit0"
  [ -n "${FT_Q4PROFILE:-}" ] && [ -f "$FT_Q4PROFILE" ] && ARMSX="$ARMSX,trace"
  if [ "$STACK" = q36orn ]; then
    ARMSX=$("$PY" -I - "$R/ft-$SLN.sum.json" <<'PYEOF'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(0)
print(",".join(a for a, v in d["arms"].items() if v.get("verdict") == "PROMOTE"))
PYEOF
)
    [ -n "$ARMSX" ] || { say "SKIPPED $SL: no PROMOTE arm on Qwen3.6 Q4_K_XL in results/ft-$SLN.sum.json (winners-only slice)"; finish 0; }
    ARMSX="--arms $ARMSX"
  fi
  GENDIR=$SPECDIR/gen-$SL; mkdir -p "$GENDIR"
  # shellcheck disable=SC2086
  "$PY" "$FT/ft_gen_specs.py" --slice "$SLN" --exe "$EXE" --out "$GENDIR" --log-dir "$R/ft-logs" $GENX $ARMSX >> "$NR/$STAGE.log" 2>&1 || { say "ERROR spec generation failed"; finish 2; }
  cp "$GENDIR/ft-$SLN.json" "$SPECDIR/ft-$SL.json" || { say "ERROR spec copy"; finish 2; }
  # d1r: drop the base start when a comparable earlier base exists (d1r_base.py pick: full spec kept as ft-q4-d1r.full.json for the summary)
  "$PY" -I "$FT/d1r_base.py" pick --spec "$SPECDIR/ft-$SL.json" --full "$SPECDIR/ft-$SL.full.json" --meta "$R/ft-$SL.base-meta.json" --d "$D" 2>&1 | tee -a "$NR/$STAGE.log" | grep -a "D1R_BASE" 
  [ -s "$R/ft-$SL.base-meta.json" ] || { say "ERROR d1r_base.py pick wrote no meta"; finish 2; }
  if [ "$STACK" = q36orn ]; then
    # the Ornith stack is the q36 generator with the Ornith base args: ft_gen_specs.py has the stack in the plan; re-render through the plan
    "$PY" - "$SPECDIR/ft-$SL.json" <<'PYEOF' || { say "ERROR ornith spec patch"; finish 2; }
import json, sys
p = sys.argv[1]; s = json.load(open(p))
orn = "/home/dan/clone-of-d/Strata-data/models-new/ornith-Q4_K_M/Ornith-1.5-35B-Q4_K_M.gguf"
for a in s["arms"].values():
    a["args"]["--native"] = orn
    a.setdefault("config", {})["model_name"] = "ornith-1.5-35b-a3b"
json.dump(s, open(p, "w"), indent=1)
PYEOF
  fi
fi
SPEC=$SPECDIR/ft-$SL.json
[ -s "$SPEC" ] || { say "ERROR no spec $SPEC"; finish 2; }
mkdir -p "$SPECDIR/lint"; rm -f "$SPECDIR/lint/"*.json; cp "$SPEC" "$SPECDIR/lint/"
"$PY" "$TREE/tools/pancake/spec_lint.py" --dir "$SPECDIR/lint" >> "$NR/$STAGE.log" 2>&1 || { say "ERROR spec_lint found a phantom arm reference (see $NR/$STAGE.log)"; finish 2; }
# regime canary floor (--regime-prefill-min): read from the cold long-prompt row, so 0 (off) when the spec has no prefill case (the s1 screens do the same: PMIN=0 for decode-only specs);
# per stack otherwise: IQ2_XS / IQ3_S 1000 (nbtrio default; stock cold 64K is 2000-3100 tok/s), q36 200 (q36 packages use 200; Q4_K_XL 64K = 761 tok/s MEASURED T-2131), Ornith 50 (lean2 FIX: 64K = 72.3 / 72.5 / 73.4 / 73.6 tok/s MEASURED, q36pf-scr-orn.jsonl 2026-12-05 00:12-00:43, four starts, build-q36pf; the 169.6 of tfa-ornq4 was NOT reproduced; a floor of 100 flagged every one of those starts SLOW and the run hit its cap), Qwen4 300 (UNVERIFIED: no number on this card)
HASPF=$("$PY" -I -c 'import json,sys;s=json.load(open(sys.argv[1]));print(1 if any(c.startswith("long") and not c.startswith("longdec") for c in s["cases"]) else 0)' "$SPEC")
if [ -n "${FT_PMIN:-}" ]; then PMIN=$FT_PMIN; elif [ "$HASPF" = 0 ]; then PMIN=0; else case "$STACK" in iq2xs|iq3s) PMIN=1000;; q36q4) PMIN=200;; q36orn) PMIN=50;; q4) PMIN=300;; *) PMIN=1000;; esac; fi
say "regime canary floor PMIN=$PMIN (spec has a prefill case: $HASPF)"
[ ! -s "$R/ft-$SL.jsonl" ] || { say "ERROR $R/ft-$SL.jsonl exists (never overwritten: move it away by hand)"; finish 2; }
set +u; [ -f "$ENVF" ] && . "$ENVF"; set -u          # cd dev27wt, ROCm 10.2 on LD_LIBRARY_PATH, ABTEST_PYTHON ...
PY=${ABTEST_PYTHON:-$PY}
cd "$TREE" || { say "ERROR no tree $TREE"; finish 2; }
cp "$SPEC" "bench/specs/ft-$SL.json" || { say "ERROR cannot copy the spec into $TREE/bench/specs"; finish 2; }
# BUG FIX (MEASURED 2026-12-05 from the harness source): abtest rejects '--outlier robust' with '--tier screen' (ap.error, rc 2): every nbft-* stage of the box copy of this file failed at once.  Robust belongs to the confirm tier (LEAN_BLOCK).
PFH=${PF_HERE:-$D/pf}
TAIL="--tier screen --reps 1 --no-early-stop --regime-all --regime-prefill-min $PMIN --regime-retries 2 --regime-pause 10"
if [ "${PREREAD:-0}" = 1 ]; then
  [ -f "$PFH/pf_lean.py" ] && [ -f "$PFH/pf_preread.sh" ] || { say "ERROR PREREAD=1 but $PFH/pf_lean.py / pf_preread.sh missing"; finish 2; }
  TAIL=$("$PY" "$PFH/pf_lean.py" args --pmin "$PMIN" ${LEAN_BLOCK:+--block $LEAN_BLOCK} --retries "${LEAN_RETRIES:-2}") || { say "ERROR lean args"; finish 2; }
  export ABTEST_PREREAD=1
fi
CMD="$PY tools/pancake/abtest.py bench/specs/ft-$SL.json $TAIL --out $R/ft-$SL.jsonl"
[ ! -f "$PFH/pf_harness_args.py" ] || "$PY" "$PFH/pf_harness_args.py" --abtest "$TREE/tools/pancake/abtest.py" -- bench/specs/ft-$SL.json $TAIL --out "$R/ft-$SL.jsonl" > /dev/null 2>&1 || { say "ERROR the harness rejects: $TAIL"; finish 2; }
if [ $CHECK = 1 ]; then say "check ok $SL: $CMD"; echo "FT_CHECK ok"; exit 0; fi
[ "$STACK" = iq3s ] && export CAP=58G
if [ "${PREREAD:-0}" = 1 ]; then sh "$PFH/pf_preread.sh" $("$PY" "$PFH/pf_lean.py" packs "$SPEC") 2>&1 | tail -3 | tee -a "$NR/$STAGE.log"; fi
STOPF=$NR/$STAGE.sampler.stop; rm -f "$STOPF"
FT_EXE=$EXE FT_OUT=$R/ft-$SL.environ FT_STOP=$STOPF sh "$FT/ft_envsample.sh" > /dev/null 2>&1 &
SAMP=$!
sha1sum "$EXE" > "$R/ft-$SL.exe.sha1" 2>&1
timeout -k 60 "$CAPS" $CMD > "$R/ft-$SL.stdout" 2>&1; rc=$?
: > "$STOPF"; sleep 1; wait "$SAMP" 2>/dev/null
echo $rc > "$R/ft-$SL.rc.run"; say "abtest rc=$rc (124 = the cap of $CAPS s cut the run: read what ran)"
sha1sum "$EXE" >> "$R/ft-$SL.exe.sha1" 2>&1
[ "$(cut -d' ' -f1 "$R/ft-$SL.exe.sha1" | sort | uniq -c | awk '$1!=2' | wc -l | tr -d ' ')" = 0 ] || say "WARN the binary changed during the run"
grep -a -i -E "verdict|PROMOTE|MUDDY|DRIFT|PROOF PROBLEM|INERT" "$R/ft-$SL.stdout" | tail -12 | tee -a "$NR/$STAGE.log"
ENVARG="--env-samples $R/ft-$SL.environ"; [ "${FT_NOENVPROOF:-0}" = 1 ] && ENVARG=""
JL=$R/ft-$SL.jsonl; SUMSPEC=$SPEC
"$PY" -I "$FT/d1r_base.py" inject --meta "$R/ft-$SL.base-meta.json" --jsonl "$R/ft-$SL.jsonl" --out "$R/ft-$SL.joined.jsonl" > "$R/ft-$SL.summary.txt" 2>&1 && { JL=$R/ft-$SL.joined.jsonl; SUMSPEC=$SPECDIR/ft-$SL.full.json; }
{ echo "NOTE the abtest verdict above (stdout) judges against the FIRST arm of the reduced spec: ignore it; this summary + the pf verdict read the injected / own base."; } >> "$R/ft-$SL.summary.txt"
"$PY" -I "$FT/ft_sum.py" "$SUMSPEC" "$JL" $ENVARG --logs "$R/ft-logs" --out-json "$R/ft-$SL.sum.json" >> "$R/ft-$SL.summary.txt" 2>&1
tail -26 "$R/ft-$SL.summary.txt" | tee -a "$NR/$STAGE.log"
if [ "${PREREAD:-0}" = 1 ]; then
  PM=screen1; [ -n "${LEAN_BLOCK:-}" ] && PM=block
  VX=""; [ "$STACK" = q36orn ] && VX="--needs-block-scope best --partial-floor"     # lean2: Ornith floors are SEEDED for the cases that were measured (short, long64k) only: other cases are not judged, a loss there still blocks a PROMOTE
  "$PY" -I "$PFH/pf_verdict.py" "$JL" --pack "ft-$STACK" --file "$R/noise-floor.json" --mode $PM $VX --out "$R/ft-$SL.pfverdict.txt" --sum-json "$R/ft-$SL.sum.json" 2>&1 | tee -a "$NR/$STAGE.log"
fi
finish $rc
