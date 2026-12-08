# ink_fast_common.sh - sourced by the stage scripts of the Inkling GFX11_FAST decomposition package (stages inkfast*).  NOT RUN until installed (PC session 2026-12-04).
# The engine of this package is bin/ink-fast.bin (branch tx-inkfast, built by stage inkfastbuild); the chain common file takes BIN from INK_BIN, so BIN = ink-fast.bin here.
#   FRES = $RES/inkfast  (EVERY result of the package lives here; nothing of chain2 / inkcmb paths is written)
D0=/home/dan/clone-of-d/pancake-box/leads-test
INK_BIN=$D0/bin/ink-fast.bin; export INK_BIN
. $D0/inkling/chain2/ink_chain_common.sh
IKF=$IK/fast
FRES=$RES/inkfast
mkdir -p "$FRES"
. $IKF/ink_fast_arms.sh
FLOOR_GIB=${INK_FAST_FLOOR_GIB:-25}
STOCK_SHA=5d0e28b7ff2b1655153c6de321a5738ac85db4e76ad1665bf46dfb5a09d5ed9e   # sha256 of bin/stock-inkling.bin (same value as ink_cmb_common.sh)
MAXC_FOR() { m=$(( $1 + 512 )); [ "$m" -ge 8192 ] || m=8192; echo "$m"; }
# ff_guard: returns 1 (after saying why) when a stage must not touch the GPU
ff_guard() {
  for _t in sha256sum cmp awk sed tr df grep timeout; do command -v "$_t" >/dev/null 2>&1 || { say "ERROR: tool $_t missing"; return 1; }; done
  [ -x "$BIN" ] || { say "ERROR: $BIN missing (stage inkfastbuild)"; return 1; }
  [ -x "$STOCK_BIN" ] || { say "ERROR: $STOCK_BIN missing"; return 1; }
  [ "$(sha256sum "$STOCK_BIN" | cut -d' ' -f1)" = "$STOCK_SHA" ] || { say "ERROR: $STOCK_BIN is not the recorded stock binary"; return 1; }
  _want=$(cut -d' ' -f1 "$RES/ink_fast_bin.sha256" 2>/dev/null); _have=$(sha256sum "$BIN" | cut -d' ' -f1)
  [ -n "$_want" ] && [ "$_want" = "$_have" ] || { say "ERROR: sha256 of $BIN ($_have) is not the one recorded by inkfastbuild ($_want)"; return 1; }
  grep -q -a -F "STRATA_INK_FAST_ATTN_SWA" "$BIN" || { say "ERROR: $BIN has no STRATA_INK_FAST_* code (wrong binary)"; return 1; }
  [ -f "$MODEL.ok" ] || { say "ERROR: pack not verified ($MODEL.ok missing)"; return 1; }
  pack_where
  [ "$HDDPACK" = 0 ] || [ "${INK_ALLOW_HDD:-0}" = 1 ] || { say "ERROR: pack / vision / drafter is a symlink to the HDD: run stage inkfastunpark first"; return 1; }
  for _f in "$VISION" "$IK/bench_ink.py" "$IK/ink_native_summary.py"; do [ -e "$_f" ] || { say "ERROR: $_f missing"; return 1; }; done
  _free=$(free_bytes "$OUT")
  [ "$_free" -ge $((FLOOR_GIB * 1073741824)) ] || { say "ERROR: free disk $((_free / 1048576)) MiB is below the floor of $FLOOR_GIB GiB"; return 1; }
  return 0
}
