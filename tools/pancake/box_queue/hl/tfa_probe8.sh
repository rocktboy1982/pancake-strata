D=/home/dan/clone-of-d/pancake-box/leads-test
ls $D/results/q20base | head -8
for f in $(ls $D/results/q20base/*.engine.log 2>/dev/null | head -40); do echo "== $f"; grep -a -i 'DECODE_TIMING\|ms/window\|cpu per window\|cpu_ms\|window ' $f | tail -3 | cut -c1-300; done 2>/dev/null | head -60
