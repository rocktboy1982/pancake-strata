D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/results
ls -la kvw-kl-orn.d kvw-kl-orn.* 2>&1 | head -30
echo "== stdout"; cat kvw-kl-orn.stdout | tail -30
echo "== fp32 log head"; head -c 2500 kvw-kl-orn.d/kl4096.fp32.log
echo "== fp16 log grep"; grep -a -n -E 'strata-q36|hybrid|expert|prefill|tuning|elapsed|tok/s' kvw-kl-orn.d/kl16000.fp16.log | head -30 | cut -c1-260
echo "== json"; head -c 1800 kvw-kl-orn.d/kvw-kl-orn.kl.json
