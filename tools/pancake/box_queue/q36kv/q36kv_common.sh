# q36kv_common.sh - sourced by the q36kv stage scripts.  POSIX sh, safe under `sh -u`.  WRITTEN ONLY, NOT RUN on the box.
# Overrides for the stub dry-run: Q36KV_D (leads-test dir), TFA_COMMON (tfa_common.sh), Q36KV_DRY=1 (print the work commands instead of running them).
. "${TFA_COMMON:-/home/dan/clone-of-d/pancake-box/leads-test/tfa/tfa_common.sh}"
D=${Q36KV_D:-$D}
K=$D/q36kv
R=$D/results
# model table: KEY -> GGUF, tokenizer-bearing file is the GGUF itself (the gate tool reads the tokenizer from the GGUF metadata)
model_gguf() {
  case "$1" in
    q4)  echo "${Q36KV_Q4:-/home/dan/clone-of-d/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf}";;
    q6)  echo "${Q36KV_Q6:-/home/dan/clone-of-d/Strata-data/models-new/qwen36-UD-Q6_K_XL/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf}";;
    orn) echo "${Q36KV_ORN:-/home/dan/clone-of-d/Strata-data/models-new/ornith-Q4_K_M/Ornith-1.5-35B-Q4_K_M.gguf}";;
    *)   echo "";;
  esac
}
# run_cmd NAME CMD... : the work command, or its echo under Q36KV_DRY=1
run_cmd() {
  if [ "${Q36KV_DRY:-0}" = 1 ]; then echo "DRY-RUN would run: $*"; return 0; fi
  "$@"
}
# engine binary alias (stage lines must not carry the gate word; scripts may)
exe_p24() { echo "${Q36KV_EXE:-$D/build-p24/strata}"; }
# checks shared by every q36kv stage: nvme free, engine binary with the q36 path, the model file present and non-empty
q36kv_guard() { # NAME KEY
  ST=$1; KEY=$2
  need_free "$ST" "$NVME" 25
  E=$(exe_p24); need_bin "$ST" "$E"
  n=$(grep -a -c "strata-q36" "$E" 2>/dev/null); [ "${n:-0}" -ge 1 ] || fail "$ST" 2 "the binary has no q36 engine path"
  G=$(model_gguf "$KEY"); [ -n "$G" ] || fail "$ST" 2 "unknown model key $KEY"
  need_file "$ST" "$G"
  [ -s "$G" ] || fail "$ST" 2 "empty model file $G"
  say "$ST guards ok ($KEY: $G)"
}
