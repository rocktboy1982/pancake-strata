#!/bin/sh
# ink_cmb_ids.sh (stage inkcmbids): token-id prompt files for the parity and gate stages ($CRES/ids/ids-N.txt, N = INK_CMB_IDS_LENS, default "3000 4096 12000 32768 65536 118000").
# CPU only (python tokenizer of the pack, no engine, no GPU).  Idempotent: when every file exists and the manifest is there, nothing is rewritten (delete $CRES/ids to redo).
# Box job, NOT RUN.  Last line INKCMBIDS_DONE rc=N.  ESTIMATE (not measured): 1-3 min (pure-python BPE of about 120k tokens).
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/cmb/ink_cmb_common.sh
LENS=${INK_CMB_IDS_LENS:-"3000 4096 12000 32768 65536 118000"}
finish() { echo "INKCMBIDS_DONE rc=$1"; echo "$1" > "$CRES/inkcmbids.rc"; exit "$1"; }
[ -d "$WT/terminal/tools" ] && [ -s "$TOK/vocab.json" ] && [ -s "$TOK/merges.txt" ] && [ -s "$TOK/token_type.json" ] || { say "ERROR: tokenizer dir $TOK incomplete or $WT/terminal/tools missing"; finish 2; }
ls "$WT"/terminal/tools/*_tokenizer.py >/dev/null 2>&1 || { say "ERROR: tokenizer module missing in $WT/terminal/tools"; finish 2; }
all=1; for n in $LENS; do [ -s "$CRES/ids/ids-$n.txt" ] || all=0; done
[ "$all" = 1 ] && [ -s "$CRES/ids/ids.manifest.txt" ] && { say "ids files already there: $CRES/ids"; finish 0; }
"$PYV" -I "$IKCMB/ink_cmb_ids.py" --wt "$WT" --ik "$IK" --tok "$TOK" --corpus "$WT/bench/corpus/src" --lens "$LENS" --out "$CRES/ids" || { say "ERROR: id build failed"; finish 1; }
for n in $LENS; do
  c=$(tr ',' '\n' < "$CRES/ids/ids-$n.txt" | grep -c .)
  [ "$c" = "$n" ] || { say "ERROR: ids-$n.txt holds $c ids"; finish 1; }
done
cat "$CRES/ids/ids.manifest.txt"
finish 0
