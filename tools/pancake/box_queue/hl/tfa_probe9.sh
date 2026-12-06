D=/home/dan/clone-of-d/pancake-box/leads-test
grep -h '^gpuprof|' $D/stages.txt.bak-* 2>/dev/null | sort -u | cut -c1-700 | head -3
ls $D/profile 2>/dev/null | head -5
which rocprofv3 rocprof 2>/dev/null; ls /opt/rocm/core-10.0/bin | grep -i rocprof | head -3
