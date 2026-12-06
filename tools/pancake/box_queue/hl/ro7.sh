D=/home/dan/clone-of-d/pancake-box/leads-test
sed -n '444,456p' $D/stages.txt | cut -c1-330
S=/home/dan/clone-of-d/Strata-data
ls -la $S/models 2>&1 | head; ls $S/models/Q2_0 | head -4
ls -la /home/dan/clone-of-d/models/qwen36-UD-Q4_K_XL/*.gguf /home/dan/clone-of-d/Strata-data/models-new/ornith-Q4_K_M/*.gguf 2>&1 | head -4
ls $S/packs | head -20
python3 - <<'PY'
import json
s=json.load(open("/home/dan/clone-of-d/pancake-box/leads-test/pos27wt/bench/specs/1500-tl-q20-clean-speed.json"))
print(s["base"], s.get("cases"), list(s["arms"]))
print(json.dumps(s["arms"]["ref"])[:700]); print(json.dumps(s.get("proof"))[:500])
PY
cat $D/q20/q20ret.sh | head -20 | cut -c1-250
