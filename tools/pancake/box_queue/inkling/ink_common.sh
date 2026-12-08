# ink_common.sh - sourced by the Inkling box scripts (stage helpers). Box paths. NOT RUN (PC session 2026-12-03).
# Overridable env: INK_MODEL (SQ-10|SQ-15), INK_ROCM (default /opt/rocm/core-10.0), INK_OUT (data folder), INK_PORT.
D=/home/dan/clone-of-d/pancake-box/leads-test
IK=$D/inkling
RES=$D/results/ink
WT=$D/p24wt
OUT=${INK_OUT:-/home/dan/clone-of-d/Strata-data/inkling2-mini}
INK_ROCM=${INK_ROCM:-/opt/rocm/core-10.0}
BIN=$D/build-p24/src/inkling2/strata-inkling
INK_MODEL=${INK_MODEL:-SQ-10}
INK_PORT=${INK_PORT:-8099}
PYV=/home/dan/clone-of-d/src/Strata-win/.venv/bin/python
[ -x "$PYV" ] || PYV=python3
export PATH=$INK_ROCM/bin:$PATH LD_LIBRARY_PATH=$INK_ROCM/lib ROCM_PATH=$INK_ROCM HIP_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp
mkdir -p "$RES" "$D/tmp"
case "$INK_MODEL" in
  SQ-10) MODEL_FILE=Inkling-2-Mini-SQ-10.strata; VRAM_EXPERTS_GIB=9.81;;    # = what inkling_fit.place + setup.inkling_expert_flags write for a 20 GiB card (computed on the PC): ceil((10.47 / 1.0737 + 0.05) * 100) / 100
  SQ-15) MODEL_FILE=Inkling-2-Mini-SQ-15.strata; VRAM_EXPERTS_GIB=13.42;;   # same rule, 14.35 GB
  *) echo "INK_MODEL must be SQ-10 or SQ-15"; exit 2;;
esac
MODEL=$OUT/$MODEL_FILE
VISION=$OUT/Inkling-2-Mini-Vision-v2.strata
DF2=$OUT/dflash2.safetensors
TOK=$OUT/tokenizer
say() { echo "$(date '+%F %T') $*"; }
free_bytes() { df -B1 --output=avail "$1" | tail -1 | tr -d ' '; }
ink_make_tok() { # builds the serve tokenizer directory exactly as setup.inkling_tokenizer_dir step 1 does (Section 0 manifest + companion tokenizer.json)
  if [ -s "$TOK/vocab.json" ] && [ -s "$TOK/chat_template.jinja" ]; then say "tokenizer dir present: $TOK"; return 0; fi
  [ -s "$MODEL" ] && [ -s "$OUT/tokenizer.json" ] || { say "tokenizer: model or tokenizer.json missing"; return 1; }
  "$PYV" -I "$WT/terminal/tools/inkling_tokenizer.py" --strata "$MODEL" --hf-json "$OUT/tokenizer.json" --out "$TOK"
}
