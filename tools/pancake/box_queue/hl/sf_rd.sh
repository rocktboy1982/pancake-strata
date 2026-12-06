D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "== pf_stage.sh"; cat pf/pf_stage.sh
echo "== pf_stage.py usage"; sed -n 1,45p pf/pf_stage.py
echo "== spec_lint"; ls pf27wt/tools/pancake/spec_lint.py; sed -n 1,30p pf27wt/tools/pancake/spec_lint.py
echo "== 1912 files"; ls -d */specs/1912* specs/1912* pf27wt/configs/*/*1912* 2>/dev/null; find . -maxdepth 4 -name '1912*' 2>/dev/null | head
echo "== pf27wt branch"; git -C pf27wt log --oneline | head -3
