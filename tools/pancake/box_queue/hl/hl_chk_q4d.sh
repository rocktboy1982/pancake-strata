D=/home/dan/clone-of-d/pancake-box/leads-test
ls -la $D/build-hb-102/tune_hipblaslt 2>&1 | cut -c1-150
cat $D/results/hlallmake-tune.rc 2>&1
ls $D/results/q4make.rc $D/results/q4proof.rc $D/results/q4base.rc $D/q4/mtp_route.txt $D/q4/ple_io.txt $D/q4/proof_label.txt 2>&1
cat $D/results/q4make.rc $D/results/q4proof.rc $D/results/q4base.rc $D/q4/mtp_route.txt $D/q4/proof_label.txt 2>&1 | tr '\n' ' '; echo
ls $D/pf 2>&1 | head -20; ls $D/pos27wt/tools/pancake/spec_lint.py $D/pos27wt/tools/pancake/abtest.py 2>&1
ls $D/results/q4/q4-preset-bf16.json $D/q4/gen/ 2>&1 | head
ls $D/q4lwt/terminal/tools/hip/gfx1100-hipblaslt-100500.txt 2>&1
git -C $D/pos27wt log --oneline -1
nproc; df -BG --output=avail $D | tail -1; du -sh $D/build-q4l-102 2>/dev/null
ls /opt/rocm/core-10.2/bin/rocprofv3 2>&1
