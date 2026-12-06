# ink_cmb_common.sh - sourced by every stage script of the Inkling COMBINATION program (stages inkcmb*).  NOT RUN until installed (PC session 2026-12-04).
# Sources chain2/ink_chain_common.sh (-> ink_common.sh: D IK RES OUT MODEL VISION DF2 TOK PYV VRAM_EXPERTS_GIB say free_bytes; BIN STOCK_BIN WT IKC pack_where) and the chain2 arm table, then adds
#   IKCMB   = $IK/cmb (these scripts)        CRES = $RES/inkcmb (EVERY result of the program lives here; no chain2 / inkhttpall2 / inkparityall2 path is reused)
#   cmb_guard_common: the checks every stage makes before it touches the GPU (binaries, hashes, pack on the nvme, disk floor, tools).
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/chain2/ink_chain_common.sh
. $IKC/ink_chain_arms.sh
IKCMB=$IK/cmb
CRES=$RES/inkcmb
mkdir -p "$CRES"
. $IKCMB/ink_cmb_arms.sh
FLOOR_GIB=${INK_CMB_FLOOR_GIB:-25}
STOCK_SHA=5d0e28b7ff2b1655153c6de321a5738ac85db4e76ad1665bf46dfb5a09d5ed9e   # sha256 of bin/stock-inkling.bin (results/ink/ink_bin.sha256, inkbuildall2 log)
MAXC_FOR() { m=$(( $1 + 512 )); [ "$m" -ge 8192 ] || m=8192; echo "$m"; }   # --max-context for a prompt of $1 tokens
# cmb_guard_common [needids]: returns 1 (after saying why) when the stage must not run.  needids = also require $CRES/ids/ids-N.txt for the N in $CMB_NEED_LENS.
cmb_guard_common() {
  for _t in sha256sum md5sum cmp awk sed tr df grep timeout; do command -v "$_t" >/dev/null 2>&1 || { say "ERROR: tool $_t missing"; return 1; }; done
  [ -x "$BIN" ] || { say "ERROR: $BIN missing (the chain binary of stage inkbuildall2)"; return 1; }
  [ -x "$STOCK_BIN" ] || { say "ERROR: $STOCK_BIN missing"; return 1; }
  if [ -z "${INK_BIN:-}" ]; then
    _want=$(cut -d' ' -f1 "$RES/ink_all_bin.sha256" 2>/dev/null); _have=$(sha256sum "$BIN" | cut -d' ' -f1)
    [ -n "$_want" ] && [ "$_want" = "$_have" ] || { say "ERROR: sha256 of $BIN ($_have) is not the one recorded by inkbuildall2 ($_want): the binary changed"; return 1; }
  fi
  [ "$(sha256sum "$STOCK_BIN" | cut -d' ' -f1)" = "$STOCK_SHA" ] || { say "ERROR: $STOCK_BIN is not the recorded stock binary ($STOCK_SHA)"; return 1; }
  grep -q -a -F "combination: bit-exact against the stock build = " "$BIN" || { say "ERROR: $BIN has no ink-all code"; return 1; }
  [ -f "$MODEL.ok" ] || { say "ERROR: pack not verified ($MODEL.ok missing)"; return 1; }
  pack_where
  [ "$HDDPACK" = 0 ] || [ "${INK_ALLOW_HDD:-0}" = 1 ] || { say "ERROR: pack / vision / drafter is still a symlink to the HDD: run stage inkcmbunpark first (INK_ALLOW_HDD=1 overrides: loads would be cold)"; return 1; }
  for _f in "$VISION" "$DF2" "$TOK/vocab.json" "$WT/terminal/serve/server.py" "$WT/bench/corpus/src" "$IK/bench_ink.py" "$IK/ink_native_summary.py"; do [ -e "$_f" ] || { say "ERROR: $_f missing"; return 1; }; done
  _free=$(free_bytes "$OUT")
  [ "$_free" -ge $((FLOOR_GIB * 1073741824)) ] || { say "ERROR: free disk $((_free / 1048576)) MiB is below the floor of $FLOOR_GIB GiB"; return 1; }
  if [ "${1:-}" = needids ]; then
    for _n in $CMB_NEED_LENS; do [ -s "$CRES/ids/ids-$_n.txt" ] || { say "ERROR: $CRES/ids/ids-$_n.txt missing (stage inkcmbids)"; return 1; }; done
  fi
  return 0
}
# ---- helpers shared by the parity and gate stages
# make_tsv "LENS" OUT NGEN : the --tail-gen prompt file (name<TAB>ids<TAB>n_gen, name = L<len>) from $CRES/ids/ids-<len>.txt
make_tsv() { : > "$2"; for _n in $1; do { printf 'L%s\t' "$_n"; tr -d '\r\n' < "$CRES/ids/ids-$_n.txt"; printf '\t%s\n' "$3"; } >> "$2"; done; }
# split_answers TSV DIR : the answer part (ids after the prompt) of every line of a --tail-gen-out file -> DIR/L<len>.ans (one comma separated line)
split_answers() { mkdir -p "$2"; awk -F'\t' -v dir="$2" '{ p = substr($1, 2) + 0; n = split($2, a, ","); s = ""; for (i = p + 1; i <= n; i++) s = s (i > p + 1 ? "," : "") a[i]; print s > (dir "/" $1 ".ans") }' "$1"; }
# tokdiff A B -> "common_prefix_tokens tokens_in_A tokens_in_B" for two one-line comma separated id lists
tokdiff() { awk -F, 'NR==FNR { if (NF > n) n = NF; for (i = 1; i <= NF; i++) a[i] = $i; next } { m = NF; k = 0; for (i = 1; i <= NF && i <= n; i++) { if ($i != a[i]) break; k++ } print k, n, m }' "$1" "$2"; }
# max_of "LENS" -> the largest number
max_of() { _m=0; for _n in $1; do [ "$_n" -gt "$_m" ] && _m=$_n; done; echo "$_m"; }
