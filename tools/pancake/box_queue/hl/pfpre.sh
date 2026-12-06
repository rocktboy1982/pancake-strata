D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
sh pf/pf_stage.sh --cands hl/pfg27.txt --position nbkvw-c-orn 2>&1 | tail -60 | cut -c1-300
echo "exit=$?"
