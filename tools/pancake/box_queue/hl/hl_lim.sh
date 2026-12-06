for p in /proc/[0-9]*; do
  c=$(cat $p/comm 2>/dev/null)
  case "$c" in leads-run*|sh|bash) 
    a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null | cut -c1-90)
    case "$a" in *leads-run*) echo "$p $a"; grep -i "locked memory" $p/limits;; esac;; esac
done
echo ulimit-l=$(ulimit -l); date; nvidia-smi -L >/dev/null 2>&1; df -BG --output=avail /home/dan/clone-of-d | tail -1; tail -3 /home/dan/clone-of-d/pancake-box/leads-test/run.log | cut -c1-200
