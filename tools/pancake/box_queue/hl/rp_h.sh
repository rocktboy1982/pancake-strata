D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "noise spec packs:"; python3 pf/pf_lean.py packs results/pf-noise-spec/pf-noise-ft-iq2xs.json
echo "ft spec packs:"; python3 pf/pf_lean.py packs results/ft-spec/ft-iq2-l1.json
echo "---pf_lean packs fn"; grep -n "def cmd_packs\|def packs" -A25 pf/pf_lean.py | head -50 | cut -c1-200
