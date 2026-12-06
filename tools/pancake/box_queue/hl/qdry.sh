D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "== audit 10.0 residue in my files"; grep -c -E 'env-p24|core-10\.0|hipblaslt-100401|py102' pf27/pf27_gate.sh pf27/pf_kl.py pf27/pf_proof.py pf27/specs/1913-pf27-ornith-confirm-32k.json pf27/specs/1914-pf27-ornith-confirm-64k.json pf27/specs/1915-pf27-q36-fa-confirm.json hl/pfg27.txt
echo "== now"; date; tail -2 run.log; tail -1 stages.txt | cut -d'|' -f1; ls LEADS_PAUSE 2>&1 | head -1
echo "== qinstall dry-run"
python3 pf/qinstall.py --tag pfg27a --lines hl/pfg27.txt --expect-last q4xple --after nbkvw-c-orn --dry-run 2>&1 | tail -40 | cut -c1-260
echo "dry rc=$?"
ls stages.txt.bak-pfg27a 2>&1 | head -1
