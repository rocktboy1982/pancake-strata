D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
tail -1 stages.txt | cut -d'|' -f1; wc -l < stages.txt; sed -n '489,497p' stages.txt | cut -d'|' -f1; tail -3 run.log
RD="sh $D/nb102/rd_run.sh build-dev27-102"
L488=$(grep '^nbq36pf27-orn|' stages.txt | cut -d'|' -f3-)
NEW488=$(printf '%s' "$L488" | sed 's/RD_STAGE=nbq36pf27-orn /RD_STAGE=nbq36pf27-orn2 /')
{
echo "nbq36mv|1|sh $D/hl/q36mv.sh"
echo "nbq36pf27-orn2|5|$NEW488"
echo "nbs1-q36fl2|5|PREREAD=1 RD_STAGE=nbs1-q36fl2 RD_LABEL=s1q36fl $RD sh $D/s1/s1_run.sh s1q36fl"
echo "nbs1-q36res2|5|PREREAD=1 RD_STAGE=nbs1-q36res2 RD_LABEL=s1q36res $RD sh $D/s1/s1_run.sh s1q36res"
echo "nbmemfix-rp1|1|sh $D/hl/memfix.sh"
echo "pfnoise2-ft-q36q4|5|PF_ENVF=$D/env-dev27-102.sh RD_STAGE=pfnoise2-ft-q36q4 $RD sh $D/pf/pf_noise.sh ft-q36q4 $D/results/ft-spec/ft-q36-d1.json"
echo "nbft-q36-d1b|5|PREREAD=1 RD_STAGE=nbft-q36-d1b RD_LABEL=ft-q36-d1b $RD sh $D/hl/ftq36b/ft_run.sh q36-d1b"
echo "nbft-q36-p1b|5|PREREAD=1 RD_STAGE=nbft-q36-p1b RD_LABEL=ft-q36-p1b $RD sh $D/hl/ftq36b/ft_run.sh q36-p1b"
echo "nbmemfix-rp2|1|sh $D/hl/memfix.sh"
echo "pfnoise2-ft-iq2xs|5|PF_ENVF=$D/env-dev27-102.sh RD_STAGE=pfnoise2-ft-iq2xs $RD sh $D/pf/pf_noise.sh ft-iq2xs $D/results/ft-spec/ft-iq2-l1.json"
echo "nbmemfix-rp3|1|sh $D/hl/memfix.sh"
echo "pfnoise2-ft-iq3s|5|CAP=58G PF_ENVF=$D/env-dev27-102.sh RD_STAGE=pfnoise2-ft-iq3s $RD sh $D/pf/pf_noise.sh ft-iq3s $D/results/ft-spec/ft-iq3-w.json"
} > hl/rp_cands.txt
wc -l hl/rp_cands.txt; cut -c1-150 hl/rp_cands.txt; sed -n 2p hl/rp_cands.txt | cut -c1-200
sh pf/pf_stage.sh --cands hl/rp_cands.txt --position nbkvw-c-orn 2>&1 | tail -40 | cut -c1-250
