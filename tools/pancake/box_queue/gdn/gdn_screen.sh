#!/bin/sh
# gdn_screen.sh PACK [--check]   PACK = iq2xs | iq3s   (stages gdnscr-iq2 / gdnscr-iq3)  GDN_CHUNKED CLEAN CONFIRM SCREEN.  Prepared on the PC 2026-12-04, NOT RUN, NOT queued.
# Owner order 2026-12-04: a clean confirm screen of STRATA_GDN_CHUNKED=1 (default off on gfx11; chunked WMMA gated-delta-net scan, FP16 operands, NOT bit-exact by the source comment).
# Evidence so far, all n=1 (64K PREFILL): IQ2_XS +5.8% (tfa-l1 spec 1454, T-2133), Q2_0 +9..+12% (tfa-l2 spec 1455, T-2126), IQ3_S -12.7% (T-2073, noisy, no new run); decode 32K -3.1% / -1.8%.
# Q2_0 is SKIPPED on purpose: it needs the shard window (tlret / tlpark) and already has tfa-l2.
# Spec (gdn/1480-gdn-chunked-iq2xs.json: arms warmup, base, gdn, base-late, gdn-late; cases short, edit, long64k, longdec32k)
#       (gdn/1481-gdn-chunked-iq3s.json: arms warmup, base, gdn, base-late; cases short, edit, long64k).  ONE binary build-dm for every arm (the binary that holds the counter pf.gdn.rec.wmma_chunked).
# Confirm tier: A B B A rounds (odd rounds reversed), GDN_REPS (default 3) independent engine starts per arm, 1 pass per start, --outlier robust, regime canary on EVERY start (cold 64K prefill floor
#       GDN_PMIN: iq2xs 2000 = the screen() floor, slow-state starts measured 1266-1674 vs fast 3074; iq3s 1600: slow 960-1338, fast 1940-2928), a slow start is redone (max 2).
# PROOF: there is NO engine log line for the chunked scan on gfx11 (the tfa-l1 gdn-chunked engine log is line for line the default log).  Proof = the served-path census: ABTEST_DISPATCH_REPORT=1 gives every start a
#       <work>/<arm>-r<rep>-a<att>.dispatch.json; gdn_sum.py requires pf.gdn.rec.wmma_chunked > 0 in gdn arms and == 0 in base arms (a base start with > 0 = VOID: the scan is already on by default).
# Estimate (LABELLED, not measured): iq2xs 13 starts x 3-4 min = 40-50 min (over the 45 min screen budget if a start is redone: each redo +3-4); iq3s 10 starts x 3.5-4.5 min = 35-45 min.
# Needs: results/dmmake.rc = 0 (build-dm), the dm-policy tree $D/dmwt (harness with ABTEST_DISPATCH_REPORT + dispatch_report.py), the REAL pack shard (a symlink to the HDD = refuse, rc 2).  No copy; spill 2 GiB per engine.
# Results: $D/results/gdnscr-<iq2|iq3>.{jsonl,stdout,rc,exe.sha1}, gdnscr-<..>-summary.txt (gdn_sum.py), engine logs + dispatch reports in $D/results/gdnscr-<..>/.  Never overwrites (a non-empty jsonl = rc 2).
# Overrides (stub dry run / probe only): GDN_D, GDN_ENVFILE, GDN_TREE, GDN_EXE, GDN_DATA, GDN_NVME, GDN_FLOOR_GIB (25), GDN_REPS, GDN_PMIN, GDN_TIMEOUT (4500 s), GDN_NOPROOF=1 (skip the dispatch guards; proof then UNVERIFIED).
# Follow-up (documented, NOT queued; owner rule: one follow-up per feature per model): none can check text identity at 32K / 64K (every long prompt starts with a unique run line), so the identity check IS the
#       short / edit reply hashes of this run (gdn_sum.py: gdn hashes inside the set of base hashes?).  If GAIN holds on IQ2_XS: ONE quality gate (token forcing) belongs to the exact-class decision, not to this screen.
# --check: guards + spec + the command line; starts nothing.
set -u
PACK=${1:-}
case "$PACK" in
  iq2xs) LABEL=gdnscr-iq2; SPECN=1480-gdn-chunked-iq2xs; PMIN_DEF=2000; SHARDREL=models/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf; PACKREL=packs/iq2_xs; WANT_ARMS="warmup,base,gdn,base-late,gdn-late"; NSTART=13;;
  iq3s)  LABEL=gdnscr-iq3; SPECN=1481-gdn-chunked-iq3s;  PMIN_DEF=1600; SHARDREL=models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf;  PACKREL=packs/iq3_s;  WANT_ARMS="warmup,base,gdn,base-late"; NSTART=10;;
  *) echo "usage: $0 iq2xs|iq3s [--check]"; exit 2;;
esac
ENVFILE=${GDN_ENVFILE:-/home/dan/clone-of-d/pancake-box/leads-test/env-p24.sh}
[ -f "$ENVFILE" ] || { echo "no env file $ENVFILE"; exit 2; }
if [ "$PACK" = iq3s ]; then CAP=58G; export CAP; else unset CAP; fi     # the arena size of the IQ3_S stack (as tl_pack / tfa-b2)
unset STRATA_RAM_KEEP_GIB                                               # every arm sets its own keep (iq3s: 2) or none
set +u; . "$ENVFILE" || exit 1; set -u                                  # D, ABTEST_PYTHON, ROCm env (cd p24wt)
D=${GDN_D:-$D}
HERE=$(cd "$(dirname "$0")" && pwd)
R=$D/results; W=${GDN_W:-$HERE}
TREE=${GDN_TREE:-$D/dmwt}
EXE=${GDN_EXE:-$D/build-dm/strata}
DATA=${GDN_DATA:-/home/dan/clone-of-d/Strata-data}; NVME=${GDN_NVME:-/home/dan/clone-of-d}
FLOOR=${GDN_FLOOR_GIB:-25}; REPS=${GDN_REPS:-3}; PMIN=${GDN_PMIN:-$PMIN_DEF}
SHARD=$DATA/$SHARDREL; PACKDIR=$DATA/$PACKREL
mkdir -p "$R" 2>/dev/null
fail() {   # a refusal never overwrites the rc / stdout of a finished run (a non-empty jsonl): it goes to results/LABEL.refused.HHMMSS
  if [ -s "$R/$LABEL.jsonl" ]; then echo "ERROR $LABEL rc=$1: $2" > "$R/$LABEL.refused.$(date +%H%M%S)"
  else echo "ERROR $LABEL: $2" > "$R/$LABEL.stdout"; echo "$1" > "$R/$LABEL.rc"; fi
  echo "$LABEL DONE rc=$1: $2"; exit "$1"
}
free_gib() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc 0-9; }
PY=${ABTEST_PYTHON:-python3}
grep -qx 0 "$R/dmmake.rc" 2>/dev/null || fail 2 "results/dmmake.rc is not 0 (build-dm not built)"
[ -x "$EXE" ] || fail 2 "missing executable $EXE (stage dmmake)"
[ -f "$W/$SPECN.json" ] && [ -f "$W/gdn_sum.py" ] || fail 2 "missing $W/$SPECN.json or gdn_sum.py"
[ -f "$TREE/tools/pancake/abtest.py" ] && [ -d "$TREE/bench/specs" ] || fail 2 "no harness in $TREE (the dm-policy tree of dmmake)"
[ ! -L "$SHARD" ] && [ -f "$SHARD" ] || fail 2 "pack shard $SHARD missing or a symlink to the HDD"
[ -d "$PACKDIR" ] || fail 2 "pack dir $PACKDIR missing"
f=$(free_gib "$NVME"); [ "${f:-0}" -ge "$FLOOR" ] || fail 3 "free space ${f:-?} GiB on $NVME < $FLOOR GiB floor"
# the switch and (for the proof) its served-path counter must be in the binary; the harness must know the census
for s in "STRATA_GDN_CHUNKED"; do
  n=$(grep -a -c -F -- "$s" "$EXE"); [ "${n:-0}" -ge 1 ] || fail 2 "string '$s' not in $EXE: the arm would be inert"
done
if [ "${GDN_NOPROOF:-0}" != 1 ]; then
  n=$(grep -a -c -F -- "pf.gdn.rec.wmma_chunked" "$EXE"); [ "${n:-0}" -ge 1 ] || fail 2 "counter 'pf.gdn.rec.wmma_chunked' not in $EXE: no proof possible (GDN_NOPROOF=1 runs without it)"
  grep -q "ABTEST_DISPATCH_REPORT" "$TREE/tools/pancake/abtest.py" || fail 2 "$TREE harness has no ABTEST_DISPATCH_REPORT (GDN_NOPROOF=1 runs without the proof)"
fi
$PY - "$W/$SPECN.json" "$EXE" "$WANT_ARMS" <<'PYEOF' || fail 2 "spec check failed (exe of an arm != $EXE, arms / cases / env wrong)"
import json, sys
s = json.load(open(sys.argv[1])); exe = sys.argv[2]
want = sys.argv[3].split(",")
assert list(s["arms"]) == want, list(s["arms"])
assert s["cases"][:3] == ["short", "edit", "long64k"], s["cases"]
for n, a in s["arms"].items():
    assert a["exe"] == exe, (n, a["exe"])
    e = a["env"]
    assert ("STRATA_GDN_CHUNKED" in e) == n.startswith("gdn"), (n, e)
    assert not n.startswith("gdn") or e["STRATA_GDN_CHUNKED"] == "1", n
    # nothing else may differ: every arm shares the same other keys
base = {k: v for k, v in s["arms"]["base"]["env"].items()}
for n, a in s["arms"].items():
    e = {k: v for k, v in a["env"].items() if k != "STRATA_GDN_CHUNKED"}
    assert e == base, (n, "env differs from base beyond STRATA_GDN_CHUNKED")
print("spec ok: arms", ",".join(s["arms"]), "cases", ",".join(s["cases"]), "exe", exe)
PYEOF
ABTEST_DISPATCH_REPORT=1; export ABTEST_DISPATCH_REPORT
[ "${GDN_NOPROOF:-0}" = 1 ] && unset ABTEST_DISPATCH_REPORT
OUTP=$R/$LABEL.jsonl
CMD="$PY tools/pancake/abtest.py bench/specs/$SPECN.json --tier confirm --reps $REPS --block 0 --outlier robust --reclaim-max 3 --no-early-stop --regime-all --regime-prefill-min $PMIN --regime-retries 2 --regime-pause 10 --out $OUTP"
if [ "${1:-}" = "$PACK" ] && [ "${2:-}" = "--check" ]; then echo "check ok. harness tree $TREE. command: $CMD"; exit 0; fi
[ -s "$OUTP" ] && fail 2 "$OUTP already has content (never overwritten: move it away by hand or pick a new label)"
cd "$TREE" || fail 2 "cannot cd $TREE"
cp "$W/$SPECN.json" bench/specs/ || fail 2 "cannot copy the spec into $TREE/bench/specs"
sha1sum "$EXE" > "$R/$LABEL.exe.sha1" 2>&1
timeout -k 100 "${GDN_TIMEOUT:-4500}" $CMD > "$R/$LABEL.stdout" 2>&1
rc=$?
echo $rc > "$R/$LABEL.rc"
sha1sum "$EXE" >> "$R/$LABEL.exe.sha1" 2>&1
$PY "$W/gdn_sum.py" "$OUTP" "$R/$LABEL" "$R/$LABEL-summary.txt" >> "$R/$LABEL.stdout" 2>&1
grep -q "PROOF PROBLEM" "$R/$LABEL-summary.txt" 2>/dev/null && PROOF=PROBLEM || PROOF=ok
echo "GDNSCR_DONE rc=$rc proof=$PROOF pack=$PACK reps=$REPS pmin=$PMIN starts_planned=$NSTART" >> "$R/$LABEL.stdout"
exit $rc
