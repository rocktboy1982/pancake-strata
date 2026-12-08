#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/hl/ft_stage
for f in *.py *.sh; do n=$(tr -cd '\r' < $f | wc -c); [ "$n" -ne 0 ] && { tr -d '\r' < $f > $f.lf && mv $f.lf $f; echo "stripped CR $f"; }; done
for f in *.py; do python3 -c "import sys;compile(open(sys.argv[1],encoding='utf-8').read(),sys.argv[1],'exec')" $f || echo "PYFAIL $f"; done
cd $D
sh hl/install_ft.sh --install 2>&1 | tail -n 16 | cut -c1-180
ls hl/ft | head -20; ls -la dev27wt/tools/pancake/abtest_ft.py | cut -c20-120
