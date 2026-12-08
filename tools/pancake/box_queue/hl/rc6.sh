D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "== scripts that call the task gate (names)"; grep -l -E 'task_gate' *.sh */*.sh 2>/dev/null | head -30
echo "== gp stage lines w/ tg"; grep -E '^(gp-q20-tg|gp-[a-z0-9-]*tg[a-z0-9-]*|nbft-q36-d1|nbft-q36-p1|nbft-q36o-d1|nbft-q36o-p1)\|' stages.txt | cut -c1-400
echo "== env files"; ls env-pf27* env-pos27* env-dev27* 2>&1 | head
echo "== pf27 dir"; ls pf27 | head -30
echo "== worktrees"; ls -d pf27wt pos27wt dev27wt 2>&1
echo "== tasks sets"; ls pf27wt/bench/tasks pos27wt/bench/tasks 2>&1 | head -30
echo "== tmp dirs"; ls /tmp | head -3; df -h /tmp | tail -1
echo "== shard on nvme?"; ls -la /home/dan/clone-of-d/Strata-data/models-new/ornith-Q4_K_M/ | head; ls -la /home/dan/clone-of-d/models/qwen36-UD-Q4_K_XL/ | head -4
echo "== pf27orn result"; ls -d results/pf27* /home/dan/clone-of-d/pancake-box/leads-test/pf27wt/bench/results/pf27* 2>&1 | head; find $D/results -maxdepth 1 -name 'pf27*' | head
