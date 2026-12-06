# rocprof-gr stage body (sourced by the stage line): kernel traces of one short request, GR_DOWN_PF unset and =2
. /home/dan/clone-of-d/pancake-box/leads-test/env.sh
O=$D/results/rocprof-gr; mkdir -p $O
for t in 0 2; do
  timeout -k 60 1500 rocprofv3 --kernel-trace --output-format csv -d $O/t$t -o trace -- $ABTEST_PYTHON tools/pancake/abtest.py bench/specs/426p$t-v0223-gr-down-pf-kernel-trace.json --tier screen --out $O/t$t.jsonl > $O/t$t.stdout 2>&1
  echo "TRACE t$t rc=$?" >> $O/summary.txt
done
for t in 0 2; do
  echo "== STRATA_GR_DOWN_PF=$t (0 = unset): kernels with gr_down in the name, count" >> $O/summary.txt
  find $O/t$t -name '*kernel_trace.csv' | while read f; do grep -ho 'gr_down[A-Za-z0-9_<>:, ]*' "$f" | sort | uniq -c | sort -rn | head -12; done >> $O/summary.txt
done
