D=/home/dan/clone-of-d/pancake-box/leads-test
for s in pf27cfo pf27cf64 pf27cfq pf27klo pf27klq pf27tgo pf27tgq; do
  echo "== $s"; sh $D/pf27/pf27_gate.sh $s --check 2>&1 | tail -4 | cut -c1-300
done
echo "== postcheck on the finished pf27orn run, spec 1912 (read-only)"
sh $D/pf27/pf27_gate.sh --postcheck $D/results/pf27orn $D/pf27wt/bench/specs/1912-pf27-ornith-route.json orn-def orn-rq orn-pfg orn-rq-fa 2>&1 | cut -c1-260
