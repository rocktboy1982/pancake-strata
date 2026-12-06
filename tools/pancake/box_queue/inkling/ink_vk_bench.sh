#!/bin/sh
# ink_vk_bench.sh (stages inkvkbench / qwenvkbench): llama.cpp Vulkan llama-bench as the EXTERNAL yardstick on the RX 7900 XT.
#  INK_VK_TARGET=ink (default, stage inkvkbench): Inkling-2-Mini GSQ-RCO IQ3_S GGUF (11.43 GB, Strata-data/inkling2-mini/, stage inkdlgguf), -ngl 99.
#  INK_VK_TARGET=qwen (stage qwenvkbench, optional): our Qwen3.8-Flash-Next GSQ-RCO IQ3_S shards (arch qwen4exp, supported by the pinned llama.cpp; 52 GB on a 20 GB card: experts to the host
#     with -ncmoe N, N from INK_VK_NCMOE, default "30 40"; a model that fails to load is reported, not hidden).
# Arms: fa0-f16 (flash attention off, f16 KV), fa1-f16, fa1-q8 (flash attention on, q8_0 KV: what the issue #7032 llama.cpp number used).  Per arm one llama-bench call:
#   -ngl 99 -p 512 -n 128 -d 0,4096,32768,118000 -r 2    (pp512 and tg128 measured AFTER a context of d tokens; `-d` is checked in --help, else only d 0).
# The full 118000 depth needs the KV of that context in VRAM next to the model: an out-of-memory there is reported and the shorter depths are repeated alone.
# Output: $RES/vk-<target>-<arm>.md (llama-bench -o md), a joined table $RES/vk-<target>.txt. Per-arm timeout 3600 s. Last line: INKVKBENCH_DONE rc=N.   Box job, NOT RUN (PC session 2026-12-03).
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/ink_common.sh
V=$D/llama-vk; LB=$V/build/bin/llama-bench; TGT=${INK_VK_TARGET:-ink}
finish() { echo "INKVKBENCH_DONE rc=$1"; echo "$1" > "$RES/inkvkbench-$TGT.rc"; exit "$1"; }
[ -x "$LB" ] || { say "ERROR: $LB missing (stage inkvk)"; finish 2; }
case $TGT in
  ink) M=$OUT/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf; [ -f "$M.ok" ] || { say "ERROR: $M not downloaded/verified (stage inkdlgguf)"; finish 2; }; NCS="";;
  qwen) M=/home/dan/clone-of-d/Strata-data/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf; [ -f "$M" ] || { say "ERROR: $M missing"; finish 2; }; NCS=${INK_VK_NCMOE:-"30 40"};;
  *) say "INK_VK_TARGET must be ink or qwen"; finish 2;;
esac
DEPTHS="0,4096,32768,118000"; grep -q "n-depth" "$RES/llama-bench-help.txt" 2>/dev/null || { say "llama-bench has no --n-depth: depth 0 only"; DEPTHS=0; }
[ "$TGT" = qwen ] && DEPTHS=${INK_VK_QWEN_DEPTHS:-"0,4096,32768"}
GGUF_ARCH=$("$PYV" -I - "$M" <<'PY'
import sys
d = open(sys.argv[1], "rb").read(4000000)
i = d.find(b"general.architecture")
print(d[i + 24 + 8: i + 24 + 8 + 20].split(b"\x0c")[0].decode("latin1", "replace") if i >= 0 else "?")
PY
)
say "target $TGT model $M arch-bytes: $GGUF_ARCH"
{ date; rocm-smi --showproductname 2>&1 | grep "Card Series"; grep -E "deviceName|driverInfo" "$RES/vulkaninfo.txt" 2>/dev/null | head -3; } > "$RES/vk-$TGT.env.txt"
OUTT=$RES/vk-$TGT.txt; : > "$OUTT"; rc_all=0
run_arm() { # run_arm NAME EXTRA_ARGS...
  name=$1; shift
  say "== arm $name: $*"
  timeout -k 60 3600 "$LB" -m "$M" -ngl 99 -p 512 -n 128 -d "$DEPTHS" -r 2 -o md "$@" > "$RES/vk-$TGT-$name.md" 2> "$RES/vk-$TGT-$name.err"
  rc=$?
  if [ $rc -ne 0 ] || ! grep -q "|" "$RES/vk-$TGT-$name.md"; then
    say "arm $name FAILED rc=$rc: $(tail -4 "$RES/vk-$TGT-$name.err" | tr '\n' ' ' | cut -c1-300)"
    if [ "$DEPTHS" != "0,4096,32768" ] && [ "$DEPTHS" != 0 ]; then   # the deepest depth likely did not fit: retry without it
      say "retry $name with depths 0,4096,32768"
      timeout -k 60 3600 "$LB" -m "$M" -ngl 99 -p 512 -n 128 -d 0,4096,32768 -r 2 -o md "$@" > "$RES/vk-$TGT-$name.md" 2> "$RES/vk-$TGT-$name.err2" || { rc_all=1; return; }
    else rc_all=1; return; fi
  fi
  { echo "### $name ($*)"; cat "$RES/vk-$TGT-$name.md"; echo; } >> "$OUTT"
}
if [ "$TGT" = ink ]; then
  run_arm fa0-f16 -fa 0
  run_arm fa1-f16 -fa 1
  run_arm fa1-q8 -fa 1 -ctk q8_0 -ctv q8_0
else
  for n in $NCS; do
    run_arm "ncmoe$n-fa1-f16" -fa 1 -ncmoe "$n"
  done
fi
cat "$OUTT"
finish $rc_all
