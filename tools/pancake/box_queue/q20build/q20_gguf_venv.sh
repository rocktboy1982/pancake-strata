#!/bin/sh
# q20_gguf_venv.sh (first half of stage q20r2compat2): a throwaway python venv with gguf + numpy under $D/tmp-gguf-venv, and the checkout that carries the repo's gguf tools.
# NOT RUN (PC session 2026-12-03).  The ONLY thing it writes outside results/ is $D/tmp-gguf-venv (pip runs with --no-cache-dir: no ~/.cache/pip; no bytecode files).
#   rc 0  venv ready: `import gguf, numpy` works; results/q20gguf.txt has the versions; results/q20gguf-tools.txt has the checkout's terminal/tools directory
#   rc 2  infrastructure problem, stated on the line "Q20GGUF_DONE rc=2: ...": no python3 / no venv module / pip cannot reach the index (the box has no internet?) / import failed / no checkout with the repo tools
# A venv this script created in THIS run is removed again on a failure (so a later run starts clean); an already working venv is reused untouched.
# NOTE (found while preparing this stage, 2026-12-03): the PyPI package `gguf` (gguf-py) has NO member for ggml type 42 (Q2_0): gguf.GGUFReader on the Q2_0 shard raises.  The first attempt
# (q20r2compat) would have failed even with gguf installed.  q20r2_compat2.py therefore reads BOTH files' tensor tables with the repo's own terminal/tools/gguf_reader.py and uses
# gguf-py only to dequantise the DONOR pack's types (IQ2_XS / IQ3_S ...) via gguf.quants.dequantize; Q2_0 is dequantised with a numpy version checked against the repo's gguf_writer.dequantize_q2_0.
D=/home/dan/clone-of-d/pancake-box/leads-test
V=$D/tmp-gguf-venv
R=$D/results; mkdir -p "$R"; LOG=$R/q20gguf.txt
say() { echo "$*" | tee -a "$LOG"; }
done_rc() { echo "$1" > "$R/q20gguf.rc"; say "Q20GGUF_DONE rc=$1${2:+: $2}"; exit "$1"; }
: > "$LOG"
say "q20_gguf_venv $(date '+%F %T')"
export PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
PY=$(command -v python3) || done_rc 2 "no python3 on PATH"
say "python3 = $PY ($($PY -V 2>&1))"
CREATED=0
if [ -x "$V/bin/python" ] && "$V/bin/python" -c "import gguf, numpy" >/dev/null 2>&1; then
  say "venv $V already works: reused untouched"
else
  if [ -e "$V" ]; then say "venv $V exists but does not import gguf/numpy: it is rebuilt (it is this stage's own directory)"; rm -rf "$V" || done_rc 2 "cannot remove the broken $V"; fi
  "$PY" -m venv --system-site-packages "$V" >> "$LOG" 2>&1 || { rm -rf "$V"; done_rc 2 "python3 -m venv failed (the python3-venv package missing? needs sudo apt install python3-venv: NOT done by this script)"; }
  CREATED=1
  # numpy of the system python is reused when present (--system-site-packages); pip only fetches what is missing.  Short timeouts: no internet must fail fast, not hang the queue.
  "$V/bin/python" -m pip install --retries 1 --timeout 20 gguf numpy >> "$LOG" 2>&1 || { tail -5 "$LOG"; rm -rf "$V"; done_rc 2 "pip install gguf numpy FAILED (no internet on the box, or the index is unreachable): nothing else was changed; the venv was removed"; }
fi
"$V/bin/python" - >> "$LOG" 2>&1 <<'PYEOF' || { [ $CREATED = 1 ] && rm -rf "$V"; done_rc 2 "import gguf / numpy failed after the install"; }
import gguf, numpy, sys
print("gguf", getattr(gguf, "__version__", "?"), gguf.__file__)
print("numpy", numpy.__version__)
t = gguf.GGMLQuantizationType
print("type 42 in gguf-py enum:", 42 in [int(x) for x in t])
print("IQ2_XS dequantize available:", hasattr(gguf, "quants") and hasattr(gguf.quants, "dequantize"))
PYEOF
tail -4 "$LOG"
# the checkout with the repo's gguf tools: first one that has gguf_reader.py and a gguf_writer.py defining dequantize_q2_0 (read-only use)
TOOLS=""
for w in "$D/q20wt" "$D/wt" "$D/p24wt" "$D/d24wt" "$D/mrgwt"; do
  if [ -f "$w/terminal/tools/gguf_reader.py" ] && grep -q "def dequantize_q2_0" "$w/terminal/tools/gguf_writer.py" 2>/dev/null; then TOOLS=$w/terminal/tools; break; fi
done
[ -n "$TOOLS" ] || { [ $CREATED = 1 ] && rm -rf "$V"; done_rc 2 "no checkout with terminal/tools/gguf_reader.py + gguf_writer.dequantize_q2_0 (tried q20wt wt p24wt d24wt mrgwt under $D)"; }
echo "$TOOLS" > "$R/q20gguf-tools.txt"
say "repo tools: $TOOLS"
done_rc 0
