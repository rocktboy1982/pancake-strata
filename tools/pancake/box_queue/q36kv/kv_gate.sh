#!/bin/sh
# kv_gate.sh STAGE KEY MODE : the KV-width QUALITY gate on one model.  WRITTEN ONLY, NOT RUN.
#   MODE ang : serve-protocol run, one engine start per KV width (fp32, fp16, fp8, + fp32 repeat as the determinism control):
#              greedy text agreement at 10K/32K/64K (128 tokens) and needle-in-haystack at 32K/64K (3 depths x seeds).
#   MODE kl  : the engine's own one-shot mode (--tokens/--force/--dump-full-logits): teacher-forced KL(fp32 || kv) and top-1 agreement at 4K and 16K prompts
#              (the one-shot mode takes the prompt on the command line: <= ~120 KB, i.e. about 18K tokens; see q36_tokens_file.patch for 32K+).
# Every arm runs with the SAME fixed --expert-vram so that fp16/fp8 cannot change which experts are resident (that would add CPU/GPU numeric differences that are not the KV width).
. "$(dirname "$0")/q36kv_common.sh"
ST=${1:?stage}; KEY=${2:?key}; MODE=${3:?mode}
q36kv_guard "$ST" "$KEY"
need_file "$ST" "$K/q36kv_gate.py"
G=$(model_gguf "$KEY")
OUT=$R/$ST.d; mkdir -p "$OUT" 2>/dev/null
EV=${Q36KV_EXPERT_VRAM:-4.0}
if [ "${Q36KV_DRY:-0}" = 1 ]; then
  say "DRY: . env-p24.sh; export Q36KV_EXE; python q36kv_gate.py --mode $MODE --gguf $G --out $OUT --expert-vram $EV ..."
  echo 0 > "$R/$ST.rc"; echo "$ST DONE rc=0"; exit 0
fi
. "$D/env-p24.sh" || fail "$ST" 2 "env-p24.sh"
cd "$D/p24wt" || fail "$ST" 2 "no p24wt"
export Q36KV_EXE=$(exe_p24)
$ABTEST_PYTHON -c "import regex" 2>/dev/null || fail "$ST" 2 "python has no 'regex' (the tokenizer needs it)"
if [ "$MODE" = kl ]; then $ABTEST_PYTHON -c "import numpy" 2>/dev/null || fail "$ST" 2 "python has no numpy (KL needs it)"; fi
case "$MODE" in
  ang) A="--mode serve --agree-lens 10000,32768,65536 --agree-n 128 --needle-lens 32768,65536 --needle-depths 0.1,0.5,0.9 --needle-seeds 2:1 --control-repeat";;
  kl)  A="--mode kl --kl-lens 4096,16000 --kl-steps 64";;
  *) fail "$ST" 2 "unknown mode $MODE";;
esac
timeout -k 100 10800 $ABTEST_PYTHON "$K/q36kv_gate.py" $A --gguf "$G" --corpus "$D/p24wt/bench/corpus/src" --tools-dir "$D/p24wt/terminal/tools" \
  --expert-vram "$EV" --out "$OUT" --name "$ST" > "$R/$ST.stdout" 2>&1
rc=$?
echo "GATE_DONE rc=$rc" >> "$R/$ST.stdout"
echo "$rc" > "$R/$ST.rc"; echo "$ST DONE rc=$rc"; exit $rc
