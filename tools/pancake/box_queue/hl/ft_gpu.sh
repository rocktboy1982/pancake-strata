# read-only: per result stdout file (mtime, name, first gpu clock line fields, first STARTLOAD rate)
D=/home/dan/clone-of-d/pancake-box/leads-test
for f in $(ls -t $D/results/*.stdout | head -120); do
  t=$(date -r $f '+%m-%d %H:%M')
  g=$(grep -o -m1 'gpu [0-9]*/[0-9]* MHz [0-9]*C [0-9]*W' $f)
  r=$(grep -o 'at [0-9.]* GiB/s rate' $f | awk '{printf "%s ", $2}')
  echo "$t $(basename $f) | $g | rates: $r"
done
