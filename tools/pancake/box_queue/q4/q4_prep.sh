#!/bin/sh
# q4_prep.sh (stage q4prep; NOT in the owner's list of four but REQUIRED: the engine cannot read the Unsloth shards directly): the install steps of upstream v0.2.27 setup.py (qwen4_gguf_prepare + qwen4_gguf_mtp_rt), run with the tools of the q4lwt tree.  PC-written 2026-12-05, NOT RUN.
# Everything goes to the HDD ($HDDROOT); nothing to the nvme except tool temp files (nvme floor 25 GiB checked; HDD keep 30 GiB).
#  1. trunk view   python tools/qwen4_split_gguf.py --gguf SHARD1 --out trunk40-UD-IQ4_XS.gguf          (40-block view, byte-exact slices; ~20 GB ESTIMATE = vendor's 20,000,000,000 B for IQ4_XS, 'not run')
#  2. pack         python tools/iq_pack.py --gguf trunk40-UD-IQ4_XS.gguf --out pack-UD-IQ4_XS --compat-bf16  (~0.8 GB: vendor 800,000,000 B)
#  3. profile      qwen4_family.write_uniform_profile -> expert-profile-40x256.bin  (uniform STRP, 81,944 B at 40 x 256 per the family file)
#  4. MTP route A (upstream v0.2.27 DEFAULT, #7779): tools/mtp_fetch.py fetch --repo https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/849378c8db0d4537b7c6731738147378729d8920/ (range reads of the mtp.* tensors, ~5.2 GB ESTIMATE of qwen4_fit; revision MEASURED to exist)
#                  -> tools/mtp_pack.py --experts q8_0 -> tools/mtp_rt.py -> $HDDROOT/mtp-rt (923 MiB per upstream) ; temp dir mtp-bf16 removed after.  UNVERIFIED: mtp_fetch.py's built-in SHA256 table is Flash-Next's, so these tensors are NOT hash-checked (its own --repo help says so): the proof stage is the check.
#  5. MTP route B (hash-pinned sidecar; docs/QWEN4_35B.md sec.9): tools/mtp_qwen4_rt.py --gguf mtp-Qwen4-35B-A3B-Q8_0.gguf --out $HDDROOT/mtp-rt-sc
# Each step is skipped when its output exists.  Route A or B failing is a warning; BOTH failing = rc 6 (no drafter: the proof cannot pass).  rc: 0 ok | 2 inputs | 3 floors/busy | 6 no drafter | 7 a required step failed.  Last line Q4PREP_DONE rc=N.
# Python deps of the tools (numpy, the gguf lib in the tree) are those of $PY (the Strata-win venv: numpy 2.5.3 MEASURED present).  Wall time: none measured (ESTIMATE 15-45 min incl. the ~5 GB range read).
set -u
STAGE=q4prep
. "${Q4_Q:-${Q4_D:-/home/dan/clone-of-d/pancake-box/leads-test}/q4}/q4_common.sh"
need_nvme
busy && { say "ERROR box busy"; finish 3; }
SH1=$HDDROOT/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf; SH2=$HDDROOT/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf; SC=$HDDROOT/mtp-Qwen4-35B-A3B-Q8_0.gguf
for f in "$SH1" "$SH2" "$SC"; do [ -f "$f" ] && [ -f "$f.ok" ] || { say "ERROR $f (or its .ok) missing: stage q4dl first"; finish 2; }; done
T=$TREE/terminal/tools
for f in qwen4_split_gguf.py iq_pack.py mtp_fetch.py mtp_pack.py mtp_rt.py mtp_qwen4_rt.py; do [ -f "$T/$f" ] || { say "ERROR no $T/$f (stage q4make first)"; finish 2; }; done
[ -x "$PY" ] || { say "ERROR no python $PY"; finish 2; }
TRUNK=$HDDROOT/trunk40-UD-IQ4_XS.gguf; PACK=$HDDROOT/pack-UD-IQ4_XS; PROF=$HDDROOT/expert-profile-40x256.bin
RTA=$HDDROOT/mtp-rt; RTB=$HDDROOT/mtp-rt-sc; WORK=$HDDROOT/mtp-bf16
need_hdd 28
export TMPDIR=$D/tmp; mkdir -p "$TMPDIR"
run() { say "RUN $*"; $IDLE "$@" >> "$QR/q4prep.steps.log" 2>&1; }
if ! { [ -s "$TRUNK" ] && [ "$TRUNK" -nt "$SH1" ]; }; then
  run "$PY" -I "$T/qwen4_split_gguf.py" --gguf "$SH1" --out "$TRUNK" || { say "ERROR trunk view failed (see $QR/q4prep.steps.log)"; finish 7; }
fi
say "trunk view $(stat -c %s "$TRUNK") B"
if [ ! -f "$PACK/native_experts.txt" ] || [ ! -f "$PACK/tokenizer/vocab.json" ]; then
  run "$PY" -I "$T/iq_pack.py" --gguf "$TRUNK" --out "$PACK" --compat-bf16 || { say "ERROR iq_pack failed"; finish 7; }
fi
[ -f "$PACK/native_experts.txt" ] && [ -f "$PACK/tokenizer/vocab.json" ] || { say "ERROR pack incomplete (native_experts.txt / tokenizer/vocab.json)"; finish 7; }
[ -f "$PROF" ] || PYTHONPATH="$TREE/terminal" "$PY" -I -c "
import sys; sys.path.insert(0, '$TREE/terminal')
from strata_control import qwen4_family as q; q.write_uniform_profile('$PROF', 40, 256)" >> "$QR/q4prep.steps.log" 2>&1 || { say "ERROR profile failed"; finish 7; }
say "profile $(stat -c %s "$PROF" 2>/dev/null || echo 0) B; pack $(du -sb "$PACK" | cut -f1) B"
A=bad; B=bad
if [ -f "$RTA/dense.bin" ]; then A=ok; else
  mkdir -p "$WORK"
  if run "$PY" -I "$T/mtp_fetch.py" fetch --out "$WORK" --repo "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/849378c8db0d4537b7c6731738147378729d8920/" \
     && run "$PY" -I "$T/mtp_pack.py" --src "$WORK" --experts q8_0 --out "$WORK/mtp-q8_0.gguf" \
     && run "$PY" -I "$T/mtp_rt.py" --gguf "$WORK/mtp-q8_0.gguf" --out "$RTA" && [ -f "$RTA/dense.bin" ]; then A=ok; rm -rf "$WORK"; else say "WARN route A (BF16 range fetch) failed: see $QR/q4prep.steps.log"; fi
fi
if [ -f "$RTB/dense.bin" ]; then B=ok; else
  if run "$PY" -I "$T/mtp_qwen4_rt.py" --gguf "$SC" --out "$RTB" && [ -f "$RTB/dense.bin" ]; then B=ok; else say "WARN route B (sidecar) failed: see $QR/q4prep.steps.log"; fi
fi
say "MTP runtimes: route A (bf16, upstream default) $A, route B (sidecar) $B"
echo "Q4PREP_USABLE trunk=ok pack=ok profile=ok mtp_a=$A mtp_b=$B" | tee -a "$QR/q4prep.log"
[ "$A" = ok ] || [ "$B" = ok ] || finish 6
say "HDD free after: $(free_gib "$HDDROOT_MNT") GiB"
finish 0
