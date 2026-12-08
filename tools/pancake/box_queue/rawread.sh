#!/bin/sh
# rawread.sh: read-only raw read test of the data disk: dd iflag=direct bs=16M count=64 (1 GiB) of the pack gguf at 3 offsets x 4 repeats, the same on a second large
# file of the same disk, one buffered 2 GiB read, and the NVMe temperature / sysfs state.  Output: results/rawread/rawread.txt
D=/home/dan/clone-of-d/pancake-box/leads-test
O=$D/results/rawread; mkdir -p $O; OUT=$O/rawread.txt
A=/home/dan/clone-of-d/Strata-data/models/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
B=/home/dan/clone-of-d/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
{ date; echo "readahead $(cat /sys/block/nvme0n1/queue/read_ahead_kb) temp_mC $(cat /sys/class/hwmon/hwmon0/temp1_input)"; } > $OUT
rd() { # file skip(blocks of 16M) label
  t0=$(date +%s.%N); dd if=$1 of=/dev/null bs=16M count=64 skip=$2 iflag=direct 2> $O/dd.err; t1=$(date +%s.%N)
  echo "$(date +%T) $3 skip=$2 $(awk -v a=$t0 -v b=$t1 'BEGIN{printf "%.0f MB/s (%.2f s)", 1073.741824/(b-a), b-a}') temp_mC=$(cat /sys/class/hwmon/hwmon0/temp1_input) $(tail -1 $O/dd.err | cut -c1-60)" >> $OUT
}
echo "== pack gguf, direct, 3 offsets x 4 repeats (order: off1 off2 off3 per repeat)" >> $OUT
for r in 1 2 3 4; do for s in 100 1100 2100; do rd $A $s pack; done; done
echo "== second file (Qwen3.6 22 GB, same disk), direct" >> $OUT
for r in 1 2 3 4; do for s in 100 600 1100; do rd $B $s q36; done; done
echo "== buffered 2 GiB read of the pack (page-cache path), no iflag" >> $OUT
t0=$(date +%s.%N); dd if=$A of=/dev/null bs=16M count=128 skip=2190 2> $O/dd.err; t1=$(date +%s.%N)
echo "$(date +%T) buffered skip=2190 $(awk -v a=$t0 -v b=$t1 'BEGIN{printf "%.0f MB/s (%.2f s)", 2147.483648/(b-a), b-a}') $(tail -1 $O/dd.err | cut -c1-60)" >> $OUT
echo "== second buffered 2 GiB read, other offset" >> $OUT
t0=$(date +%s.%N); dd if=$A of=/dev/null bs=16M count=128 skip=1700 2> $O/dd.err; t1=$(date +%s.%N)
echo "$(date +%T) buffered skip=1700 $(awk -v a=$t0 -v b=$t1 'BEGIN{printf "%.0f MB/s (%.2f s)", 2147.483648/(b-a), b-a}')" >> $OUT
echo "== sysfs" >> $OUT
for f in model state queue_count numa_node address transport serial firmware_rev; do echo "nvme0/$f: $(cat /sys/class/nvme/nvme0/$f 2>/dev/null | head -1)" >> $OUT; done
ls /sys/class/nvme/nvme0 >> $OUT 2>&1
for t in /sys/class/hwmon/hwmon0/temp*; do echo "$(basename $t) $(cat $t 2>/dev/null)" >> $OUT; done
cat /sys/block/nvme0n1/queue/nr_requests /sys/block/nvme0n1/queue/max_sectors_kb /sys/block/nvme0n1/queue/optimal_io_size 2>/dev/null >> $OUT
echo RAWREAD_DONE >> $OUT
cat $OUT | tail -45
