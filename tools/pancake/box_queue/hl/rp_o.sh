D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/results
grep -a -i "slowload\|regime\|pause\|redo\|timeout\|cap\|killed" ft-stack-iq2xs.stdout | cut -c1-230 | head -25
echo; grep -a -c "REGIME" ft-stack-iq2xs.stdout; grep -a "free RAM in 2 MiB" ft-stack-iq2xs.stdout | head -3 | cut -c1-200
grep -a "engine started" ft-logs/*stack-iq2xs-base*.log 2>/dev/null | wc -l; ls ft-stack-iq2xs 2>/dev/null | head -30
tail -5 ft-stack-iq2xs.stdout | cut -c1-200
