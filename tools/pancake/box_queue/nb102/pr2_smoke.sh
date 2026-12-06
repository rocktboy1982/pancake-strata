#!/bin/sh
# pr2_smoke.sh   (stage nbposinksmoke)   THE INKLING PARITY SMOKE of the FINAL positives line on build-pos27.   PC-written 2026-12-05, NOT RUN on the box, NOT queued.
# Binary under test: $D/bin/ink-pos27.bin (stage nbposinkbin; build-pos27 = origin/positives-v0227 = be191c5ba).  Base: $D/bin/ink-up27.bin = the Inkling engine of STOCK v0.2.27 when build-up27 exists
# (nbposinkbin.base = up27), else the SIBLING mode: the same pos27 binary twice with every switch unset (it proves run-to-run reproducibility and nothing about stock: LIMIT, printed in the report).
# Harness = the one of stage inkcmbparity (ink_cmb_parity.sh, read on the box 2026-12-05, same sha256 as the PC copy): ONE process per arm with the engine's --tail-gen mode (chunked prefill + greedy decode, 64
#   tokens after a prompt of L real-text ids from results/ink/inkcmb/ids, stage inkcmbids rc 0 on 2026-12-04) and, per length, `--bench --prompt-len L --gen 24` with STRATA_INK_HASH=1: the ctx hash = md5 of the [HASH]
#   lines (hidden-state hashes at every visit).  Lengths PR2_CTXS (default "3000 12000 32768").  --draft off (the one-token decode path; the verify windows are PART H, over HTTP).  Every arm runs with EVERY
#   STRATA_INK_* switch removed from the environment first (envrun), then the arm's own words.
# ARMS (PR2_ARMS)   name: binary, env  -> criterion
#   base   : up27 (stock), nothing set                      -> the reference of every pos27 arm (skipped in sibling mode: u1 is then the reference)
#   u1 u2  : pos27, nothing set                             -> (1) tokens + ctx hash EQUAL to the reference; u2 = the control (u2 vs u1 must be equal, else every verdict at that length is INVALID)
#   f1 f2 f4 f8 f16 f31 : pos27, STRATA_INK_DEC_FUSE=n      -> (2) tokens + ctx hash EQUAL to the reference (bit-exact by construction).  [kv] line must say fp16 (bit 2 needs the FP16 KV layout: the source
#                              excludes FP8); the line 'the ticket buffer could not be allocated' (bits 4 8 16 fall back) is recorded per arm: when it appears the arm is INERT for those bits, never judged exact
#   gqa    : pos27, STRATA_INK_GQA_SHARED=1                 -> (3) NEAR: not bit-exact (reduction order); greedy common prefix >= PR2_AGREE_MIN (60) of 64 tokens at every valid length (the earlier measured value
#                              on the old ink-all binary: 64/64 at 4096 12000 32768 65536, inkcmbgate Part B).  Gate lines: 'STRATA_INK_GQA_SHARED=1: global-visit attention' present, the 'off' line (taken on the generic
#                              gfx1100..gfx1103 path with 24 q / 8 kv heads of 128 only) ABSENT; the gfx arch lines of the log are copied into the report.
#   fp8base gqafp8 : pos27 with --kv fp8, nothing set / GQA_SHARED=1 -> (3b) on FP8 KV (e4m3 pool, e4m3fn decode in the kernel): same NEAR criterion against fp8base; [kv] line must say fp8 (not k8v8 / k8v4: no int8 codec)
#   s8 s16 : pos27, STRATA_INK_DEC_SPLITS=8 | 16 (default MIN_CTX 8192: at a prompt below 8192 - 64 the split decode attention is INACTIVE and reported as inactive, never as exact)
#   s8m s16m : the same with STRATA_INK_DEC_SPLITS_MIN_CTX=$PR2_MINCTX (default 1024: acts at every length)   -> (4) NEAR as gqa (the engine says 'not bit-exact (reduction order)')
#   prof   : pos27 with EXACTLY the env `setup --profile pancake-inkling-longctx` writes = INK_ENV of $WT/terminal/strata_control/pancake_profile.py read as text (expected STRATA_INK_DEC_FUSE=31 STRATA_INK_DEC_SPLITS=16
#            STRATA_INK_GQA_SHARED=1 and nothing else; a different set is printed as PROFILE-ENV-DRIFT and still run)  -> (5) NEAR; the log must carry the three combination rules and
#            'combination: bit-exact against the stock build = NO' (the 'combination ... = NO' lines), and the three switch lines.
# PART F (6) the profile unit test: `python3 -m unittest tools.test_setup_pancake_profile` in $WT/terminal; an ImportError / missing module = PC-ONLY (it passed 60 tests OK on the PC), a failing test = FAIL.
# PART H (PR2_HTTP=1, default) the DFlash 2 VERIFY WINDOWS: GQA_SHARED runs its verify kernels only with the drafter on, which the engine's tail-gen path cannot do, so this part uses the HTTP server of the tree $WT
#   with drafting dflash2 (ink_cmb_agree.py of the inkcmbgate Part C): arms v1 (reference binary, unset), v2 (pos27, unset = the floor), vgqa, vprof; same prompt text for every arm, 2 prompts x lengths PR2_AGH_LENS
#   (default 4096,32768), 64 tokens, temperature 0.  Result = common-prefix characters vs v1 (the harness compares TEXT: there is no token criterion over HTTP); RECORDED, NOT JUDGED here: the earlier measured worst
#   cases on the old binary were gqa 48% (one 4096 prompt, a near-tie flip) and 83% (32768), dec16 83%, f31 100%, floor 100%.  Needs the tree $WT to start its server with the cmb-gate config (UNVERIFIED for the
#   v0.2.27 tree; PR2_WT=$D/inkwt takes the old chain's tools tree).  The part never changes the rc of PARTS T/F; it adds rc 1 only when a server does not start or an arm is INERT.
# CLASSES: EXACT arms PASS = tokens and ctx hash equal at every valid length;  NEAR arms PASS = prefix >= PR2_AGREE_MIN at every valid length (the ctx hash difference is expected and only recorded).
# rc 0 = guard ok, controls valid, every run finished, every proof present / absent as required, every EXACT arm PASS, every NEAR arm PASS, unit test not FAIL (PC-ONLY counts as ok), part H started its servers.
#    1 = otherwise (the report names which).  2 = guard.  Verdict lines:  PARITY arm= L= ...   VERDICT arm= class= result= ...   (results/pr2/smoke/*.txt)
# ESTIMATE (UNMEASURED; the old stage inkcmbparity: ~6 s per short run, 1 tail-gen process ~40 s, 3 bench runs 10-45 s): 17 arms x about 2-3 min = 35-50 min, part H 4 servers x about 8-12 min = 30-50 min, part F < 1 min:
#   total 70-100 min.  Trim with PR2_ARMS / PR2_CTXS / PR2_HTTP=0 in the stage line (not queued so).
# Output: results/pr2/smoke/ (logs, answers), results/pr2/smoke-report.txt, results/nbposinksmoke.rc.   Last line NBPOSINKSMOKE_DONE rc=N
set -u
PR2_CTXS=${PR2_CTXS:-"3000 12000 32768"}
. "${PR2_P:-${NB_D:-/home/dan/clone-of-d/pancake-box/leads-test}/nb102}/pr2_common.sh"
STAGE=nbposinksmoke; RCNAME=$STAGE
ARMS=${PR2_ARMS:-"base u1 u2 f1 f2 f4 f8 f16 f31 gqa s8 s16 s8m s16m prof fp8base gqafp8"}
AGREE_MIN=${PR2_AGREE_MIN:-60}; MINCTX=${PR2_MINCTX:-1024}; GENN=${PR2_GEN:-64}
HTTPON=${PR2_HTTP:-1}; AGH_LENS=${PR2_AGH_LENS:-4096,32768}; PORT=${PR2_PORT:-8099}
LOGD=$PR2R/smoke; REP=$PR2R/smoke-report.txt; RT=$LOGD/results.tmp
rep() { echo "$*" | tee -a "$REP"; }
pr2_guard needids || finish 2
busy && { say "ERROR box busy (engine / test / tuner running): not starting"; finish 3; }
[ ! -d "$LOGD" ] || mv "$LOGD" "$LOGD.old-$(date +%Y%m%d-%H%M%S)"   # never mix two runs: the old logs are moved aside, not deleted
mkdir -p "$LOGD"; : > "$REP"; : > "$RT"
REFNEED=u1; [ "$BASEMODE" = stock ] && REFNEED="base u1"
for _r in $REFNEED; do case " $ARMS " in *" $_r "*) ;; *) say "ERROR PR2_ARMS lacks the reference / control arm $_r (needed: $REFNEED)"; finish 2;; esac; done
case " $ARMS " in *" u2 "*) ;; *) say "ERROR PR2_ARMS lacks the control arm u2"; finish 2;; esac
case " $ARMS " in *" gqafp8 "*) case " $ARMS " in *" fp8base "*) ;; *) say "ERROR gqafp8 needs fp8base in PR2_ARMS"; finish 2;; esac;; esac
T="timeout -k 30"
rc=0
MAXL=$(max_of "$PR2_CTXS")
make_tsv "$PR2_CTXS" "$LOGD/prompts.tsv" "$GENN"
PROFENV=$(pr2_profile_env) || PROFENV=""
rep "== pr2 smoke $(date '+%F %T')  pos27 $(sha256sum "$POSBIN" | cut -c1-16)  base-mode $BASEMODE$( [ "$BASEMODE" = stock ] && echo " up27 $(sha256sum "$BASEBIN" | cut -c1-16)")  lengths [$PR2_CTXS]  arms [$ARMS]"
[ "$BASEMODE" = stock ] || rep "LIMIT: no stock Inkling engine (nbmake-up27 missing / not usable): the reference is the pos27 binary with every switch unset; 'unset equals base' is then NOT shown, only reproducibility"
rep "profile env read from pancake_profile.py: [$PROFENV]"
[ "$PROFENV" = "STRATA_INK_DEC_FUSE=31 STRATA_INK_DEC_SPLITS=16 STRATA_INK_GQA_SHARED=1" ] || rep "PROFILE-ENV-DRIFT: expected exactly STRATA_INK_DEC_FUSE=31 STRATA_INK_DEC_SPLITS=16 STRATA_INK_GQA_SHARED=1"
[ -n "$PROFENV" ] || { rep "ERROR no INK_ENV in $WT/terminal/strata_control/pancake_profile.py"; finish 2; }
{ date; sha256sum "$POSBIN"; [ "$BASEMODE" = stock ] && sha256sum "$BASEBIN"; rocm-smi --showproductname --showmeminfo vram 2>&1 | grep -E "Card Series|Total Memory|Used Memory" | head -4; uname -r; readlink -f "$MODEL"; } > "$LOGD/header.txt" 2>&1
P_GQA="STRATA_INK_GQA_SHARED=1: global-visit attention"
P_RGD="combination rule: STRATA_INK_GQA_SHARED=1 wins over STRATA_INK_DEC_SPLITS"
P_RGF="combination rule: STRATA_INK_GQA_SHARED=1 replaces the split-KV"
P_RDF="combination rule: STRATA_INK_DEC_SPLITS>4 wins over STRATA_INK_DEC_FUSE bit 4"
P_NO="combination: bit-exact against the stock build = NO"
GQA_OFF="STRATA_INK_GQA_SHARED=1 is taken on the generic gfx1100..gfx1103 path with 24 q / 8 kv heads of 128 only: off"
TICKET="the ticket buffer could not be allocated"
# arm_def NAME -> ABINK(pos|base) AENV AARGS AGREPL AABSENT AEXPECT(ref|exact|near) AREF AKV
arm_def() {
  ABINK=pos; AENV=""; AARGS=""; AGREPL=""; AABSENT=""; AEXPECT=exact; AREF=$REFARM; AKV=fp16
  case "$1" in
    base)  ABINK=base; AEXPECT=ref; AREF=base;;
    u1)    AEXPECT=exact;;
    u2)    AEXPECT=exact; AREF=u1;;
    f1|f2|f4|f8|f16|f31) _n=${1#f}; AENV="STRATA_INK_DEC_FUSE=$_n"; AGREPL="STRATA_INK_DEC_FUSE=$_n: exact decode fusions on (|combination: bit-exact against the stock build = yes";;
    gqa)   AENV="STRATA_INK_GQA_SHARED=1"; AGREPL="$P_GQA|$P_NO"; AABSENT=$GQA_OFF; AEXPECT=near;;
    fp8base) AARGS="--kv fp8"; AKV=fp8; AEXPECT=ref; AREF=fp8base;;
    gqafp8)  AENV="STRATA_INK_GQA_SHARED=1"; AARGS="--kv fp8"; AKV=fp8; AGREPL="$P_GQA|$P_NO"; AABSENT=$GQA_OFF; AEXPECT=near; AREF=fp8base;;
    s8|s16) _n=${1#s}; AENV="STRATA_INK_DEC_SPLITS=$_n"; AGREPL="STRATA_INK_DEC_SPLITS=$_n: decode attention of the global visits uses $_n KV splits from position 8192 on|$P_NO"; AEXPECT=near;;
    s8m|s16m) _n=${1#s}; _n=${_n%m}; AENV="STRATA_INK_DEC_SPLITS=$_n STRATA_INK_DEC_SPLITS_MIN_CTX=$MINCTX"; AGREPL="STRATA_INK_DEC_SPLITS=$_n: decode attention of the global visits uses $_n KV splits from position $MINCTX on|$P_NO"; AEXPECT=near;;
    prof)  AENV=$PROFENV; AGREPL="$P_GQA|STRATA_INK_DEC_SPLITS=16: decode attention|STRATA_INK_DEC_FUSE=31: exact decode fusions on (|$P_RGD|$P_RGF|$P_RDF|$P_NO"; AABSENT=$GQA_OFF; AEXPECT=near;;
    *) return 1;;
  esac
  return 0
}
# the reference arm of the pos27 arms: base (stock) when it exists, else u1
REFARM=u1; [ "$BASEMODE" = stock ] && REFARM=base
binof() { [ "$ABINK" = base ] && echo "$BASEBIN" || echo "$POSBIN"; }
run_tg() { # tag bin envwords args
  envrun "$3" $T 3000 "$2" --native "$MODEL" --max-context "$(MAXC_FOR "$MAXL")" --vram-experts-gb "$VRAM_EXPERTS_GIB" $4 --draft off --tail-gen "$LOGD/prompts.tsv" --tail-gen-out "$LOGD/$1.tg.tsv" \
    > "$LOGD/$1.tg.out" 2> "$LOGD/$1.tg.err"
  echo "$?" > "$LOGD/$1.tg.rc"
  split_answers "$LOGD/$1.tg.tsv" "$LOGD/ans.$1" 2>/dev/null
}
run_ctx() { # tag bin envwords args L
  envrun "$3 STRATA_INK_HASH=1" $T 1500 "$2" --bench --native "$MODEL" --max-context "$(MAXC_FOR "$5")" --vram-experts-gb "$VRAM_EXPERTS_GIB" $4 --draft off --prompt-len "$5" --gen 24 \
    > "$LOGD/$1.L$5.ctx.out" 2> "$LOGD/$1.L$5.ctx.err"
  echo "$?" > "$LOGD/$1.L$5.ctx.rc"
}
hashes() { grep '^\[HASH\]' "$1" > "$1.hash"; md5sum < "$1.hash" | cut -c1-32; }
# do_arm NAME : both probes of one arm; sets A_OK A_MISS A_PRES A_TICKET A_KV ; the notes go to the report
do_arm() {
  A_OK=1; A_MISS=""; A_PRES=""; A_TICKET=no; A_KV=""
  arm_def "$1" || { say "unknown arm $1"; return 1; }
  EXE=$(binof)
  say "RUN arm=$1 bin=$(basename "$EXE") env [$AENV] args [$AARGS]"
  run_tg "$1" "$EXE" "$AENV" "$AARGS"
  [ "$(cat "$LOGD/$1.tg.rc")" = 0 ] || { say "  tail-gen rc=$(cat "$LOGD/$1.tg.rc"): $(tail -2 "$LOGD/$1.tg.err" | tr '\n' ' ' | cut -c1-240)"; return 1; }
  for L in $PR2_CTXS; do
    run_ctx "$1" "$EXE" "$AENV" "$AARGS" "$L"
    [ "$(cat "$LOGD/$1.L$L.ctx.rc")" = 0 ] || { say "  ctx L=$L rc=$(cat "$LOGD/$1.L$L.ctx.rc"): $(tail -2 "$LOGD/$1.L$L.ctx.err" | tr '\n' ' ' | cut -c1-240)"; return 1; }
    sleep 2
  done
  [ -z "$AGREPL" ] || A_MISS=$(proofs_missing "$AGREPL" "$LOGD/$1.tg.err" "$LOGD/$1.L$MAXL.ctx.err")
  [ -z "$AABSENT" ] || A_PRES=$(present_any "$AABSENT" "$LOGD/$1.tg.err" "$LOGD/$1.L$MAXL.ctx.err")
  grep -q -a -F "$TICKET" "$LOGD/$1.tg.err" "$LOGD/$1.L$MAXL.ctx.err" && A_TICKET=YES
  A_KV=$(grep -a -h -o '\[kv\] hip: K/V cache [a-z0-9]*' "$LOGD/$1.tg.err" | head -1 | sed 's/.*cache //')
  { echo "-- $1 log lines of interest:"; grep -a -h -i -E 'gfx1[0-9]+|\[kv\]|STRATA_INK_|combination' "$LOGD/$1.tg.err" | head -14 | cut -c1-300; } > "$LOGD/$1.interest.txt"
  grep -q -a -E "NaN|[Hh]ip error|hipError" "$LOGD/$1.tg.err" "$LOGD/$1.L$MAXL.ctx.err" && { say "  ERROR-IN-LOG"; return 1; }
  A_OK=0
  return 0
}
FAILED_ARMS=""
for arm in $ARMS; do
  if [ "$arm" = base ] && [ "$BASEMODE" != stock ]; then rep "SKIP arm=base (sibling mode, no stock engine)"; continue; fi
  if ! do_arm "$arm"; then rep "ARM arm=$arm FAILED-RUN"; FAILED_ARMS="$FAILED_ARMS $arm"; echo "$arm 0 FAILED - - - - - -" >> "$RT"; rc=1; continue; fi
  echo "$arm $A_OK $A_MISS" > "$LOGD/$arm.meta"; echo "$A_PRES" > "$LOGD/$arm.pres"; echo "$A_TICKET $A_KV" > "$LOGD/$arm.tk"
done
# ---- controls: u2 vs u1 per length; run-to-run validity
for L in $PR2_CTXS; do
  ct=same; cx=same
  if [ -s "$LOGD/ans.u1/L$L.ans" ] && [ -s "$LOGD/ans.u2/L$L.ans" ]; then
    cmp -s "$LOGD/ans.u1/L$L.ans" "$LOGD/ans.u2/L$L.ans" || ct=DIFF
    [ "$(hashes "$LOGD/u1.L$L.ctx.err")" = "$(hashes "$LOGD/u2.L$L.ctx.err")" ] || cx=DIFF
  else ct=MISSING; cx=MISSING; fi
  n=$(tr ',' '\n' < "$LOGD/ans.u1/L$L.ans" 2>/dev/null | grep -c .)
  rep "CONTROL L=$L u2-vs-u1 tokens=$ct ctx_hash=$cx answer_tokens=$n ctx_hash_lines=$(wc -l < "$LOGD/u1.L$L.ctx.err.hash" 2>/dev/null | tr -d ' ')"
  echo "$ct $cx" > "$LOGD/ctrl.$L"
  [ "$ct" = same ] || { rep "CONTROL tokens differ or missing at L=$L: every verdict at this length is INVALID"; rc=1; }
  [ "$cx" = same ] || rep "NOTE ctx hash not reproducible u1-vs-u2 at L=$L: ctx-hash verdicts at this length are INVALID (tokens still judged)"
  [ "${n:-0}" -ge "$AGREE_MIN" ] || { rep "the reference answer at L=$L has only ${n:-0} tokens"; rc=1; }
done
# ---- per arm / length lines + verdicts
for arm in $ARMS; do
  [ "$arm" = base ] && [ "$BASEMODE" != stock ] && continue
  arm_def "$arm" || continue
  if [ "$AEXPECT" = ref ]; then rep "REFERENCE arm=$arm (compared by the arms that name it)"; continue; fi
  [ -s "$LOGD/$arm.meta" ] || { rep "VERDICT arm=$arm class=$AEXPECT result=FAILED-RUN"; continue; }
  read -r _a _ok _miss < "$LOGD/$arm.meta"; _pres=$(cat "$LOGD/$arm.pres"); read -r _tk _kv < "$LOGD/$arm.tk"
  res=PASS; why=""
  [ -z "${_miss:-}" ] || { res=INERT; why="$why proofs-missing:${_miss}"; }
  [ -z "$_pres" ] || { res=INERT; why="$why must-be-absent-but-present:$_pres"; }
  [ -z "$AKV" ] || [ "$_kv" = "$AKV" ] || { res=INERT; why="$why kv-line-says:${_kv:-none}-expected:$AKV"; }
  case "$arm" in f4|f8|f16|f31) [ "$_tk" != YES ] || { res=INERT; why="$why ticket-buffer-fallback-logged(bits-4-8-16-off)"; };; esac
  if [ "$AREF" = "$arm" ]; then rep "REFERENCE arm=$arm (sibling mode: the reference of the others; u2 is its control)"; continue; fi
  nj=0
  for L in $PR2_CTXS; do
    read -r ct cx < "$LOGD/ctrl.$L"
    inact=no
    case "$AENV" in *STRATA_INK_DEC_SPLITS_MIN_CTX=*) ;; *STRATA_INK_DEC_SPLITS=*) case "$AENV" in *STRATA_INK_GQA_SHARED=1*) ;; *) [ $(( L + 64 )) -lt 8192 ] && inact=yes;; esac;; esac
    vt=same; kd="-"; k=$GENN
    if [ ! -s "$LOGD/ans.$arm/L$L.ans" ] || [ ! -s "$LOGD/ans.$AREF/L$L.ans" ]; then vt=MISSING; kd=no-answer; k=0
    elif ! cmp -s "$LOGD/ans.$AREF/L$L.ans" "$LOGD/ans.$arm/L$L.ans"; then vt=DIFF; k=$(tokdiff "$LOGD/ans.$AREF/L$L.ans" "$LOGD/ans.$arm/L$L.ans" | awk '{print $1}'); kd="prefix=${k}_of_$GENN"; fi
    vx=same
    if [ "$(hashes "$LOGD/$arm.L$L.ctx.err")" != "$(hashes "$LOGD/$AREF.L$L.ctx.err")" ]; then vx=DIFF; kd="$kd first_ctx_diff:$(diff "$LOGD/$AREF.L$L.ctx.err.hash" "$LOGD/$arm.L$L.ctx.err.hash" | head -1 | cut -c1-60)"; fi
    nx=$(wc -l < "$LOGD/$arm.L$L.ctx.err.hash" | tr -d ' ')
    [ "${nx:-0}" -ge 20 ] || { kd="$kd TOO-FEW-CTX-HASH-LINES($nx)"; res=INERT; why="$why few-hash-lines@$L"; }
    rep "PARITY arm=$arm L=$L ref=$AREF tokens=$vt ctx_hash=$vx dec_splits_inactive=$inact ctx_hash_lines=$nx control_tokens=$ct control_ctx=$cx $kd"
    [ "$ct" = same ] || { why="$why control-invalid@$L"; [ "$res" = PASS ] && res=INVALID; continue; }
    [ "$inact" = no ] || continue
    nj=$((nj + 1))
    if [ "$AEXPECT" = exact ]; then
      [ "$vt" = same ] || { res=FAIL; why="$why tokens-differ@$L"; }
      if [ "$cx" = same ]; then [ "$vx" = same ] || { res=FAIL; why="$why ctx-hash-differs@$L"; }; fi
    else
      [ "${k:-0}" -ge "$AGREE_MIN" ] || { res=FAIL; why="$why prefix-${k}-below-${AGREE_MIN}@$L"; }
    fi
  done
  [ "$nj" -gt 0 ] || { [ "$res" != PASS ] || { res=INACTIVE; why="$why not-exercised-at-any-length"; }; }
  rep "VERDICT arm=$arm class=$AEXPECT result=$res judged_lengths=$nj ref=$AREF env=[$AENV] args=[$AARGS]$why"
  [ "$res" = PASS ] || [ "$res" = INACTIVE ] || rc=1
done
rep "== interest lines (gfx arch / [kv] / switch lines of the first log of gqa, gqafp8, prof):"
for a in gqa gqafp8 prof; do [ -s "$LOGD/$a.interest.txt" ] && { cat "$LOGD/$a.interest.txt" | tee -a "$REP"; }; done
# ---- PART F: profile unit test
rep "== PART F: profile unit test (tools.test_setup_pancake_profile) in $WT/terminal"
if [ -d "$WT/terminal/tools" ]; then
  ( cd "$WT/terminal" && $T 600 "$PYV" -m unittest tools.test_setup_pancake_profile ) > "$LOGD/unit.out" 2>&1; ur=$?
  tail -4 "$LOGD/unit.out" | tee -a "$REP"
  if [ $ur -eq 0 ]; then rep "UNIT test_setup_pancake_profile: OK ($(grep -E '^Ran ' "$LOGD/unit.out" | head -1))"
  elif grep -q -E "ModuleNotFoundError|ImportError|No module named" "$LOGD/unit.out"; then rep "UNIT test_setup_pancake_profile: PC-ONLY (the box python cannot import the setup tree: it passed 60 OK on the PC); not a failure"
  else rep "UNIT test_setup_pancake_profile: FAIL rc=$ur"; rc=1; fi
else rep "UNIT: no $WT/terminal/tools: PC-ONLY"; fi
# ---- PART H: DFlash 2 verify windows over HTTP
if [ "$HTTPON" = 1 ]; then
  rep "== PART H: DFlash 2 verify windows over HTTP (text agreement, RECORDED not judged), lengths [$AGH_LENS]"
  HD=$LOGD/http; mkdir -p "$HD"
  SRV=""
  stop_srv() { if [ -n "$SRV" ] && kill -0 "$SRV" 2>/dev/null; then kill -TERM "$SRV" 2>/dev/null; i=0; while kill -0 "$SRV" 2>/dev/null && [ $i -lt 60 ]; do sleep 2; i=$((i + 1)); done; kill -KILL "$SRV" 2>/dev/null; fi; SRV=""; }
  trap 'stop_srv' EXIT INT TERM
  REFHB=$POSBIN; [ "$BASEMODE" = stock ] && REFHB=$BASEBIN
  http_arm() { # tag bin envwords proofs
    tag=http-$1; CFG=$HD/$tag.config.json
    "$PYV" -I - "$CFG" "$2" "$MODEL" "$VISION" "$VRAM_EXPERTS_GIB" "$TOK" "$WT" "$INK_ROCM" "$PORT" dflash2 "$HD/$tag.engine.log" SQ-10 <<'PY'
import json, sys
out, exe, model, vision, vexp, tok, wt, rocm, port, draft, log, mname = sys.argv[1:13]
cfg = {"exe": exe, "args": ["--native", model, "--max-context", "131072", "--vram-experts-gb", vexp, "--vision", vision],
       "cwd": wt, "tokenizer": tok, "model_name": "inkling-2-mini-" + mname.lower(), "arch": "inkling2_loop", "log": log,
       "lib_dirs": [rocm + "/lib"], "port": int(port), "drafting": draft, "parallel": 1, "backend": "hip", "open_browser": False}
json.dump(cfg, open(out, "w"), indent=1)
PY
    say "== http arm $1: bin $(basename "$2") env [$3]"
    cd "$WT" || { rep "HTTP arm=$1 no $WT"; rc=1; return 1; }
    env $INK_ENVU $3 STRATA_TUNED_FLAGS=0 "$PYV" terminal/serve/server.py --engine strata --config "$CFG" --port "$PORT" > "$HD/$tag.server.log" 2>&1 &
    SRV=$!; cd "$D"
    t0=$(date +%s); ready=0
    while [ $(( $(date +%s) - t0 )) -lt 1500 ]; do
      grep -q "ready: http" "$HD/$tag.server.log" 2>/dev/null && { ready=1; break; }
      kill -0 "$SRV" 2>/dev/null || break
      sleep 3
    done
    if [ $ready -ne 1 ]; then rep "HTTP arm=$1 server not ready ($(tail -2 "$HD/$tag.server.log" | tr '\n' ' ' | cut -c1-200))"; stop_srv; rc=1; return 1; fi
    miss=""; [ -z "$4" ] || miss=$(proofs_missing "$4" "$HD/$tag.engine.log" "$HD/$tag.server.log")
    grep -a -h "engine started" "$HD/$tag.server.log" "$HD/$tag.engine.log" 2>/dev/null | head -2 | cut -c1-200 > "$HD/$tag.started.txt"
    grep -q -F "$(basename "$2")" "$HD/$tag.started.txt" 2>/dev/null || rep "NOTE http arm=$1: the 'engine started' line does not name $(basename "$2") (line shape unverified for this tree): $(head -1 "$HD/$tag.started.txt")"
    if [ -n "$miss" ]; then rep "HTTP arm=$1 INERT: $miss"; stop_srv; rc=1; return 1; fi
    "$PYV" -I "$IK/cmb/ink_cmb_agree.py" run --url "http://127.0.0.1:$PORT" --ik "$IK" --corpus "$WT/bench/corpus/src" --label "$1" --lens "$AGH_LENS" --prompts 2 --gen 64 \
      --cache "$HD/prompts" --out "$HD/$tag.json" 2>&1 | tee "$HD/$tag.txt"
    [ -s "$HD/$tag.json" ] || rc=1
    stop_srv; sleep 15
    return 0
  }
  http_arm v1 "$REFHB" "" ""
  http_arm v2 "$POSBIN" "" ""
  http_arm vgqa "$POSBIN" "STRATA_INK_GQA_SHARED=1" "$P_GQA"
  http_arm vprof "$POSBIN" "$PROFENV" "$P_GQA|$P_RGD|$P_RGF|$P_RDF"
  "$PYV" -I "$IK/cmb/ink_cmb_agree.py" report --dir "$HD" --prefix http- --arms "v2 vgqa vprof" --base v1 --floor v2 | tee -a "$REP"
  rep "PART H note: v1 = $(basename "$REFHB") unset, v2 = pos27 unset (floor); the criterion is the owner's call (earlier measured worst cases in the header of this part)"
fi
rep "report: $REP   arms failed to run:${FAILED_ARMS:- none}"
echo "NBPOSINKSMOKE_DONE rc=$rc"; finish $rc
