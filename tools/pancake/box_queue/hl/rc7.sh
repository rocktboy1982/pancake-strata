D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "== screenp"; cat mrgwt/bench/results/2026-12-02-arch/screenp.sh | cut -c1-300
echo "== env-pf27-102"; cat env-pf27-102.sh | cut -c1-250
echo "== pf27 specs in wt"; ls pf27wt/bench/specs | grep -E '^19[0-9][0-9]'; (cd pf27wt && git log --oneline | head -2)
echo "== q2h run tier lines"; grep -n -E 'tier|--reps|abtest|task_gate' q2h27/q2h_run.sh | cut -c1-260 | head -30
