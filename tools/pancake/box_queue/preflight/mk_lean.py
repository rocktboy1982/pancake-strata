#!/usr/bin/env python3
"""mk_lean.py - builds the lean/ patched COPIES of the generators from the originals and writes lean/lean.diff (unified diff original -> lean).  PC only; originals are never written.
Sources (read-only): newdev/box102/nb102/nb_trio.sh, nb_trio_sum.py; newdev/box102/live/bx/q4/q4_spec.py, q4_base.sh; newdev/flagtune/ft_plan.py, ft_run.sh, ft_sum.py (ft_run.sh = the file that is on the box).
Every replacement asserts that the original text is present exactly once."""
import difflib, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
NEWDEV = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "lean")
SRC = {
    "nb_trio.sh": os.path.join(NEWDEV, "box102", "nb102", "nb_trio.sh"),
    "nb_trio_sum.py": os.path.join(NEWDEV, "box102", "nb102", "nb_trio_sum.py"),
    "q4_spec.py": os.path.join(NEWDEV, "box102", "live", "bx", "q4", "q4_spec.py"),
    "q4_base.sh": os.path.join(NEWDEV, "box102", "live", "bx", "q4", "q4_base.sh"),
    "ft_plan.py": os.path.join(NEWDEV, "flagtune", "ft_plan.py"),
    "ft_run.sh": os.path.join(NEWDEV, "flagtune", "ft_run.sh"),
}
EDITS = {}

EDITS["nb_trio.sh"] = [
("# nb_trio.sh iq2xs|iq3s [--check]   (stages nbtrio-iq2xs, nbtrio-iq3s)",
 "# LEAN (owner 2026-12-05, PREREAD=1): no warmup start, no late arms (stock-late and abtest's base-late), pack pre-read (pf_preread.sh) before the run, verdict from the stored noise floor (pf_verdict.py);\n"
 "#   LEAN_BLOCK=K (4..6) = tier confirm with K passes per start, 2 starts per arm (A B C C B A, the ABBA order is the drift control).  Without PREREAD=1 this file behaves as nb102/nb_trio.sh.\n"
 "#   The old CMD's '--outlier robust' with '--tier screen' was rejected by abtest (rc 2); the nb102 copy had already dropped it, and block mode uses it only with the confirm tier.\n"
 "# nb_trio.sh iq2xs|iq3s [--check]   (stages nbtrio-iq2xs, nbtrio-iq3s)"),
('SPEC=$R/nbtrio-spec/nbtrio-$TAGS.json\ncp "$SPEC" bench/specs/ || { say "ERROR copy spec"; finish 2; }\n',
 'SPEC=$R/nbtrio-spec/nbtrio-$TAGS.json\n'
 'PFH=${PF_HERE:-$D/pf}; LEANBLK=${LEAN_BLOCK:-0}; NARMS_START=5\n'
 'if [ "${PREREAD:-0}" = 1 ]; then\n'
 '  [ -f "$PFH/pf_lean.py" ] && [ -f "$PFH/pf_preread.sh" ] || { say "ERROR PREREAD=1 but $PFH/pf_lean.py / pf_preread.sh missing"; finish 2; }\n'
 '  BARG=""; [ "$LEANBLK" != 0 ] && BARG="--block $LEANBLK"\n'
 '  "$PY" "$PFH/pf_lean.py" spec "$SPEC" "$R/nbtrio-spec/nbtrio-$TAGS.lean.json" $BARG || { say "ERROR lean spec"; finish 2; }\n'
 '  SPEC=$R/nbtrio-spec/nbtrio-$TAGS.lean.json; NARMS_START=3; [ "$LEANBLK" != 0 ] && NARMS_START=6\n'
 '  "$PY" -I "$PFH/pf_noise.py" has "iq-$TAGS" --file "$R/noise-floor.json" || say "WARN no noise floor of pack iq-$TAGS for today (stage pfnoise-iq-$TAGS): the verdict will be UNJUDGED"\n'
 'fi\n'
 'cp "$SPEC" "bench/specs/nbtrio-$TAGS.json" || { say "ERROR copy spec"; finish 2; }\n'),
('CMD="$PY tools/pancake/abtest.py bench/specs/nbtrio-$TAGS.json --tier screen --reps 1 --no-early-stop --regime-all --regime-prefill-min $PMIN --regime-retries 2 --regime-pause 10 --out $R/nbtrio-$TAGS.jsonl"',
 'TAIL="--tier screen --reps 1 --no-early-stop --regime-all --regime-prefill-min $PMIN --regime-retries 2 --regime-pause 10"\n'
 'if [ "${PREREAD:-0}" = 1 ]; then\n'
 '  BARG=""; [ "$LEANBLK" != 0 ] && BARG="--block $LEANBLK"\n'
 '  TAIL=$("$PY" "$PFH/pf_lean.py" args --pmin "$PMIN" $BARG --retries "${LEAN_RETRIES:-2}") || { say "ERROR lean args"; finish 2; }\n'
 'fi\n'
 'CMD="$PY tools/pancake/abtest.py bench/specs/nbtrio-$TAGS.json $TAIL --out $R/nbtrio-$TAGS.jsonl"\n'
 '"$PY" "$PFH/pf_harness_args.py" --abtest "$TREE/tools/pancake/abtest.py" -- bench/specs/nbtrio-$TAGS.json $TAIL --out "$R/nbtrio-$TAGS.jsonl" > /dev/null 2>&1 || [ ! -f "$PFH/pf_harness_args.py" ] || { say "ERROR the harness rejects: $TAIL"; finish 2; }'),
('[ $TAGS = iq3s ] && export CAP=58G\n',
 '[ $TAGS = iq3s ] && export CAP=58G\n'
 'if [ "${PREREAD:-0}" = 1 ]; then export ABTEST_PREREAD=1; sh "$PFH/pf_preread.sh" $("$PY" "$PFH/pf_lean.py" packs "$SPEC") 2>&1 | tail -3 | tee -a "$NR/nbtrio.log"; fi\n'),
('"$PY" -I "$N/nb_trio_sum.py" "$R/nbtrio-$TAGS.jsonl" > "$R/nbtrio-$TAGS.summary.txt" 2>&1; cat "$R/nbtrio-$TAGS.summary.txt" | tee -a "$NR/nbtrio.log"',
 '"$PY" -I "$N/nb_trio_sum.py" "$R/nbtrio-$TAGS.jsonl" > "$R/nbtrio-$TAGS.summary.txt" 2>&1; cat "$R/nbtrio-$TAGS.summary.txt" | tee -a "$NR/nbtrio.log"\n'
 'if [ "${PREREAD:-0}" = 1 ]; then\n'
 '  PM=screen1; [ "$LEANBLK" != 0 ] && PM=block\n'
 '  "$PY" -I "$PFH/pf_verdict.py" "$R/nbtrio-$TAGS.jsonl" --pack "iq-$TAGS" --file "$R/noise-floor.json" --mode $PM --base stock --out "$R/nbtrio-$TAGS.pfverdict.txt" 2>&1 | tee -a "$NR/nbtrio.log"\nfi'),
('say "ROCM_ROOT proof lines in the stdout: $nroot (expect >= 5: one per engine start)"; [ "$nroot" -ge 5 ] ||',
 'say "ROCM_ROOT proof lines in the stdout: $nroot (expect >= $NARMS_START: one per engine start)"; [ "$nroot" -ge "$NARMS_START" ] ||'),
('say "PROOF: fewer than 5 ROCM_ROOT lines: the arms',
 'say "PROOF: fewer than $NARMS_START ROCM_ROOT lines: the arms'),
]

EDITS["nb_trio_sum.py"] = [
('    if not d.get("clean", True):\n        continue\n',
 '    # LEAN fix (MEASURED 2026-12-05: nbtrio-iq3s.summary.txt printed \'-\' for pos / dev / stock-late and still said TRIO_VERDICT ok, because 4 of 6 starts had clean=False (the noise proxies are advisory)):\n'
 '    # every start counts; the proxies\' flag is carried only as a note, and a missing arm makes the verdict INCOMPLETE instead of ok.\n'
 '    if d.get("regime", {}) and d["regime"].get("discarded"):\n        continue\n'),
('print("TRIO_VERDICT %s" % ("REGRESS" if bad else "MUDDY" if mud else "ok"))',
 'have = {a for arms in rows.values() for a in arms}\n'
 'missing = [a for a in ("stock", "pos", "dev") if a not in have]\n'
 'print("TRIO_VERDICT %s" % ("REGRESS" if bad else "INCOMPLETE(missing %s)" % ",".join(missing) if missing else "MUDDY" if mud else "ok"))'),
]

EDITS["q4_spec.py"] = [
('def base_spec(preset_path, route, which):\n    arms, proof = {}, {}\n',
 'def base_spec(preset_path, route, which):\n    # LEAN (PREREAD=1): the late control arm is dropped here too (pf_lean.py does the same to any spec); drift_check is False\n'
 '    if os.environ.get("PREREAD") == "1":\n        which = [x for x in which if x != "late"]\n    arms, proof = {}, {}\n'),
('            "drift_check": True, "lossy": False, "prefill": True,\n            "cases": ["short", "edit", "longdec32k", "long3k", "long64k"], "reps": 1,',
 '            "drift_check": os.environ.get("PREREAD") != "1", "lossy": False, "prefill": True,\n            "cases": ["short", "edit", "longdec32k", "long3k", "long64k"], "reps": 1,'),
]

EDITS["q4_base.sh"] = [
('export PATH=$ROCM/bin:$PATH LD_LIBRARY_PATH=$ROCM/lib ROCM_PATH=$ROCM HIP_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 ABTEST_PYTHON=$PY ABTEST_PREREAD=0 TMPDIR=$D/tmp',
 'PFH=${PF_HERE:-$D/pf}\n'
 'export PATH=$ROCM/bin:$PATH LD_LIBRARY_PATH=$ROCM/lib ROCM_PATH=$ROCM HIP_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 ABTEST_PYTHON=$PY ABTEST_PREREAD=${PREREAD:-0} TMPDIR=$D/tmp'),
('( cd "$H" && timeout -k 100 2900 "$PY" tools/pancake/abtest.py "$SPEC" --tier screen --out "$QR/q4base-$STAMP.jsonl" > "$QR/q4base-$STAMP.stdout" 2>&1 ); arc=$?',
 'TAIL="--tier screen"\n'
 'if [ "${PREREAD:-0}" = 1 ]; then\n'
 '  # LEAN: arms without late (q4_spec.py), noise-gate repeats off (--retries 0: q4base ran nomtp 3 times = 3 of 9 starts), pre-read of the packs, verdict from the stored floor\n'
 '  TAIL=$("$PY" "$PFH/pf_lean.py" args --pmin 0 ${LEAN_BLOCK:+--block $LEAN_BLOCK} --retries "${LEAN_RETRIES:-0}") || { say "ERROR lean args"; finish 2; }\n'
 '  sh "$PFH/pf_preread.sh" $("$PY" "$PFH/pf_lean.py" packs "$SPEC") 2>&1 | tail -3 | tee -a "$QR/q4base.log"\n'
 'fi\n'
 '"$PY" "$PFH/pf_harness_args.py" --abtest "$H/tools/pancake/abtest.py" -- "$SPEC" $TAIL --out "$QR/q4base-$STAMP.jsonl" > /dev/null 2>&1 || [ ! -f "$PFH/pf_harness_args.py" ] || { say "ERROR the harness rejects: $TAIL"; finish 2; }\n'
 '( cd "$H" && timeout -k 100 2900 "$PY" tools/pancake/abtest.py "$SPEC" $TAIL --out "$QR/q4base-$STAMP.jsonl" > "$QR/q4base-$STAMP.stdout" 2>&1 ); arc=$?'),
('NS=$(grep -c "^START " "$QR/q4base-$STAMP.summary"); WANT=$(echo "$ARMS" | tr \',\' \'\\n\' | grep -c .)',
 'NS=$(grep -c "^START " "$QR/q4base-$STAMP.summary"); WANT=$(echo "$ARMS" | tr \',\' \'\\n\' | grep -c .); [ "${PREREAD:-0}" = 1 ] && WANT=$(echo "$ARMS" | tr \',\' \'\\n\' | grep -v "^late$" | grep -c .)\n'
 'if [ "${PREREAD:-0}" = 1 ]; then "$PY" -I "$PFH/pf_verdict.py" "$QR/q4base-$STAMP.jsonl" --pack q4-iq4xs --file "$R/noise-floor.json" --mode "$([ -n "${LEAN_BLOCK:-}" ] && echo block || echo screen1)" --out "$QR/q4base-$STAMP.pfverdict.txt" 2>&1 | tee -a "$QR/q4base.log"; fi'),
]

EDITS["ft_plan.py"] = [
('    return spec\n\n\ndef slice_minutes(sl):',
 '    # LEAN (PREREAD=1): no warmup start, no late arm, drift_check False (pf_lean.py; owner order 2026-12-05).  LEAN_BLOCK=K (4..6): confirm tier with K passes per start.\n'
 '    if os.environ.get("PREREAD") == "1":\n'
 '        import sys as _sys\n'
 '        _sys.path.insert(0, os.environ.get("PF_HERE", D + "/pf"))\n'
 '        import pf_lean\n'
 '        spec, _dropped = pf_lean.lean_spec(spec, int(os.environ.get("LEAN_BLOCK", "0") or 0))\n'
 '    return spec\n\n\ndef slice_minutes(sl):'),
]

EDITS["ft_run.sh"] = [
('CMD="$PY tools/pancake/abtest.py bench/specs/ft-$SL.json --tier screen --reps 1 --outlier robust --no-early-stop --regime-all --regime-prefill-min $PMIN --regime-retries 2 --regime-pause 10 --out $R/ft-$SL.jsonl"',
 '# BUG FIX (MEASURED 2026-12-05 from the harness source): abtest rejects \'--outlier robust\' with \'--tier screen\' (ap.error, rc 2): every nbft-* stage of the box copy of this file failed at once.  Robust belongs to the confirm tier (LEAN_BLOCK).\n'
 'PFH=${PF_HERE:-$D/pf}\n'
 'TAIL="--tier screen --reps 1 --no-early-stop --regime-all --regime-prefill-min $PMIN --regime-retries 2 --regime-pause 10"\n'
 'if [ "${PREREAD:-0}" = 1 ]; then\n'
 '  [ -f "$PFH/pf_lean.py" ] && [ -f "$PFH/pf_preread.sh" ] || { say "ERROR PREREAD=1 but $PFH/pf_lean.py / pf_preread.sh missing"; finish 2; }\n'
 '  TAIL=$("$PY" "$PFH/pf_lean.py" args --pmin "$PMIN" ${LEAN_BLOCK:+--block $LEAN_BLOCK} --retries "${LEAN_RETRIES:-2}") || { say "ERROR lean args"; finish 2; }\n'
 '  export ABTEST_PREREAD=1\n'
 'fi\n'
 'CMD="$PY tools/pancake/abtest.py bench/specs/ft-$SL.json $TAIL --out $R/ft-$SL.jsonl"\n'
 '[ ! -f "$PFH/pf_harness_args.py" ] || "$PY" "$PFH/pf_harness_args.py" --abtest "$TREE/tools/pancake/abtest.py" -- bench/specs/ft-$SL.json $TAIL --out "$R/ft-$SL.jsonl" > /dev/null 2>&1 || { say "ERROR the harness rejects: $TAIL"; finish 2; }'),
('STOPF=$NR/$STAGE.sampler.stop; rm -f "$STOPF"',
 'if [ "${PREREAD:-0}" = 1 ]; then sh "$PFH/pf_preread.sh" $("$PY" "$PFH/pf_lean.py" packs "$SPEC") 2>&1 | tail -3 | tee -a "$NR/$STAGE.log"; fi\n'
 'STOPF=$NR/$STAGE.sampler.stop; rm -f "$STOPF"'),
('tail -22 "$R/ft-$SL.summary.txt" | tee -a "$NR/$STAGE.log"',
 'tail -22 "$R/ft-$SL.summary.txt" | tee -a "$NR/$STAGE.log"\n'
 'if [ "${PREREAD:-0}" = 1 ]; then\n'
 '  PM=screen1; [ -n "${LEAN_BLOCK:-}" ] && PM=block\n'
 '  "$PY" -I "$PFH/pf_verdict.py" "$R/ft-$SL.jsonl" --pack "ft-$STACK" --file "$R/noise-floor.json" --mode $PM --out "$R/ft-$SL.pfverdict.txt" --sum-json "$R/ft-$SL.sum.json" 2>&1 | tee -a "$NR/$STAGE.log"\n'
 'fi'),
]


def main():
    os.makedirs(OUT, exist_ok=True)
    diffs = []
    for name, src in SRC.items():
        text = open(src, encoding="utf-8").read().replace("\r\n", "\n")
        new = text
        for old, rep in EDITS.get(name, []):
            n = new.count(old)
            if n != 1:
                print("mk_lean: %s: edit text found %d times (need 1): %r" % (name, n, old[:70]))
                return 1
            new = new.replace(old, rep)
        with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(new)
        d = list(difflib.unified_diff(text.splitlines(True), new.splitlines(True), "orig/" + name, "lean/" + name))
        diffs += d
        print("%-16s %4d -> %4d lines, %d diff lines" % (name, text.count("\n"), new.count("\n"), len(d)))
    with open(os.path.join(OUT, "lean.diff"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(diffs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
