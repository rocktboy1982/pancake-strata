#!/bin/sh
# read-only look-around (audit3). no builds, no kills.
D=/home/dan/clone-of-d/pancake-box/leads-test; DATA=/home/dan/clone-of-d/Strata-data
chk() { for p in "$@"; do if [ -L "$p" ]; then echo "LINK $p -> $(readlink "$p")"; elif [ -d "$p" ]; then echo "DIR  $p"; elif [ -f "$p" ]; then echo "FILE $p"; elif [ -e "$p" ]; then echo "OTHER $p"; else echo "MISSING $p"; fi; done; }
echo "== dirs"; chk $D/build-p24 $D/build-q20 $D/build-hb-at-102 $D/build-d24 $D/build-d24-102 $D/build-dm $D/build-dm-disp $D/p24wt $D/d24wt $D/q20wt $D/dmwt $D/dmdwt $D/wt $D/tfa $D/dm $D/dualmode $D/dm-disp.bundle $D/tfa-at $D/tune-dm $D/tune102p $D/gates-iq3s $D/state-tfa $D/mrgwt $D/hbatwt $D/results/dm $D/p24wt/.git $D/wt/.git $D/dmwt $DATA/models-new $DATA/packs $DATA/models
echo "== binaries (-x)"; for b in build-p24 build-q20 build-hb-at-102 build-d24 build-d24-102 build-hb-102; do [ -x $D/$b/s* ] 2>/dev/null; for f in $D/$b/*; do case "$f" in */str*ta) [ -x "$f" ] && echo "X $f" ;; esac; done; done
echo "== files"; chk $D/results/q20r2make.rc $D/results/hlatmake-strata.rc $D/results/hlatmake.rc $D/results/q20r2trace.rc $D/state-q20/ret.ok $D/tune102p/gfx1100-hipblaslt-100500.txt $D/d24wt/bench/specs/1175-hl-t5-startup-autotune.json $D/hl/hl_health4.sh $D/build4.sh $D/p24wt/bench/results/2026-12-02-arch/p102_make.sh $D/p24wt/bench/quality/set-v2.json $D/p24wt/bench/tasks/default.json $D/gates-iq3s/repo-history.json $D/q20build/q20r2_trace_cfg.py $D/q20build/q20r2_conv_trace.py $D/q20wt/tools/pancake/conv_trace.py $D/trimspec.py $D/env-p24.sh $D/env-hl102d.sh $D/results/q20gguf-tools.txt $D/tmp-gguf-venv/bin/python $D/q20build/q20r2_compat2.py $D/q20build/q20_gguf_venv.sh
echo "== models"; ls -la $DATA/models/Q2_0 $DATA/models/IQ3_S $DATA/models/IQ2_XS $DATA/models/qwen36-UD-Q4_K_XL $DATA/models-new 2>&1 | head -60
echo "== packs"; ls $DATA/packs | head -50; ls $DATA/packs/qwen36-ud-q4_k_xl $DATA/packs/qwen36-ud-q4_k_xl/tokenizer 2>&1 | head; ls $DATA/models/qwen36-UD-Q4_K_XL 2>&1
echo "== df"; df -h /home/dan/clone-of-d /mnt/hdd1 /home/dan /tmp | cat
echo "== free"; free -g | cat
echo "== which"; for t in setsid nohup curl sha256sum ionice nice ln timeout systemd-run pgrep stat df awk python3 rsync git; do p=$(command -v $t); echo "$t=$p"; done
echo "== sh"; ls -l /bin/sh | cat; echo "== stat of stage names"; grep -E '^(tfa|dm)' $D/stages.txt | cut -c1-80; ls $D/state | grep -E '^(tfa|dm)'; ls $D/results | grep -E '^(tfa|dm)' | head
echo "== git wt"; git -C $D/wt log --oneline -1 | cat; for c in 48e50a926 b9cd0f074 0b30ede83 2c1cddac4 a83106f38; do git -C $D/wt cat-file -t $c 2>&1 | head -1; done; git -C $D/wt worktree list | cat
echo "== ps"; ps -eo pid,etime,args | grep -v grep | grep -E 'waiter|leads-run|abtest|replay|curl|rsync' | cut -c1-200
