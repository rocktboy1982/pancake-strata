# read-only: emit  file | rate | arm | decode fields   for every start in recent result stdout files (old driver and others)
D=/home/dan/clone-of-d/pancake-box/leads-test
for f in $(ls -t $D/results/*.stdout | head -150); do
  b=$(basename $f)
  grep -a -E '^(STARTLOAD|rep [0-9]+ [A-Za-z0-9_.+-]+ +(short|edit|long))' $f | cut -c1-170 | sed "s#^#$b #"
done
