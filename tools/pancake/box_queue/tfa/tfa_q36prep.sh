#!/bin/sh
# tfa_q36prep.sh : installs the Qwen3.6 box preset into the p24wt worktree and checks the model files.  Read/copy only.  NOT RUN.
# 1. the preset configs/pancake/qwen36-ud-q4_k_xl-q36-box.json -> $D/p24wt/configs/pancake/ (own file, nothing overwritten: refuses when a different file with that name exists)
# 2. the UD-Q4_K_XL GGUF (nvme) has the pinned size 22,853,663,008 B and its .done file carries the pinned sha256 (setup wrote it after verifying; no re-hash)
# 3. the tokenizer dir of the Qwen3.6 pack exists; for Ornith the same dir is used (same tokenizer per docs/MODELS.md: approximation, flagged: fine for speed, NOT for quality gates)
. "${TFA_COMMON:-$(dirname "$0")/tfa_common.sh}"
ST=tfa-q36prep
PRE=qwen36-ud-q4_k_xl-q36-box.json
G=$NVME/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
need_file $ST "$T/$PRE"
mkdir -p "$D/p24wt/configs/pancake" || fail $ST 2 "no p24wt worktree"
if [ -f "$D/p24wt/configs/pancake/$PRE" ] && ! cmp -s "$T/$PRE" "$D/p24wt/configs/pancake/$PRE"; then fail $ST 2 "a different $PRE exists in p24wt: not overwritten"; fi
cp "$T/$PRE" "$D/p24wt/configs/pancake/$PRE" || fail $ST 2 "copy failed"
need_file $ST "$G"
sz=$(stat -c %s "$G" 2>/dev/null)
[ "$sz" = 22853663008 ] || fail $ST 4 "size $sz != 22853663008"
grep -q 55983c5a75a1ab969824077b3bb3de4146e82a9234072b48ad4e8f92ad3fe9f1 "$G.done" 2>/dev/null || fail $ST 4 "$G.done does not carry the pinned sha256"
[ -f "$DATA/packs/qwen36-ud-q4_k_xl/tokenizer/vocab.json" ] || fail $ST 2 "no qwen36 tokenizer dir"
need_bin $ST "$D/build-p24/strata"
n=$(grep -a -c "strata-q36" "$D/build-p24/strata" 2>/dev/null)
say "build-p24 binary 'strata-q36' string matches=$n (the q36 path is compiled in when >= 1)"
[ "${n:-0}" -ge 1 ] || fail $ST 2 "the binary has no q36 engine path"
echo 0 > "$R/$ST.rc"; echo "$ST DONE rc=0"; exit 0
