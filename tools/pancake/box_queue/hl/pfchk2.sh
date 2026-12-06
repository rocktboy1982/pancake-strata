D=/home/dan/clone-of-d/pancake-box/leads-test
echo "== postcheck, pf27orn logs vs the NEW spec 1913 (def + pfg expected ok; rq-fa expected missing only the FA line: that run used FA_FAST)"
sh $D/pf27/pf27_gate.sh --postcheck $D/results/pf27orn $D/pf27/specs/1913-pf27-ornith-confirm-32k.json orn-def orn-pfg orn-rq-fa 2>&1 | cut -c1-330
echo "== postcheck, pf27tim logs vs spec 1915 (fa log has FAST suffix: expect q36-fa FA line missing; tim-late stands in for q36-def)"
cp $D/results/pf27tim/tim-late-r0-a0.engine.log /tmp/q36-def-r0-a0.engine.log
sh $D/pf27/pf27_gate.sh --postcheck /tmp $D/pf27/specs/1915-pf27-q36-fa-confirm.json q36-def 2>&1 | cut -c1-300
rm -f /tmp/q36-def-r0-a0.engine.log
