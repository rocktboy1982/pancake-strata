D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/wt && git bundle verify -q $D/nb/rc27.bundle; echo "verify rc=$?"
git log --oneline -1 be191c5ba | cut -c1-100
ls -la $D/nb/rc27.*
