#!/bin/sh
# kres.sh (stage m102res, BEST EFFORT, never fails the chain): per-kernel register use of the gfx1100 code in build-mrg/strata (LLVM 23, ROCm 10.0 tools) against build-102/strata
# (LLVM 24, ROCm 10.2 tools), read from the code-object metadata (.vgpr_count, .sgpr_count, .vgpr_spill_count, .sgpr_spill_count, .private_segment_fixed_size, .group_segment_fixed_size).
# Why: the VGPR count sets the occupancy of a wave32 RDNA3 kernel (<=64 VGPRs = 16 waves per SIMD, 96 = 12, 128 = 12/8, 192 = 8, 256 = 6); a kernel that grew or started to
# spill (private_segment_fixed_size > 0) is the first suspect for a prefill regression on 10.2.  Reads only: nothing in build-mrg is written.  NOT RUN; written on the PC, the
# extraction method (objcopy .hip_fatbin -> clang-offload-bundler -> llvm-readelf --notes) is untested on this box: if a step fails the script says which and the stage still ends 'true'.
# Output: $D/results/kres/{mrg,102}.tsv (kernel vgpr sgpr vgpr_spill sgpr_spill private lds) and diff.txt (a summary, then the kernels whose VGPR count differs or that spill in one build only).
D=/home/dan/clone-of-d/pancake-box/leads-test
O=$D/results/kres; mkdir -p $O
dump() { # dump NAME BIN ROCM
  n=$1; bin=$2; r=$3; w=$O/$n.work; mkdir -p $w
  objcopy --dump-section .hip_fatbin=$w/fatbin.bundle $bin $w/ignore.o 2>$w/objcopy.err || { echo "kres: $n: objcopy .hip_fatbin failed: $(head -2 $w/objcopy.err)"; return 1; }
  B=$r/lib/llvm/bin/clang-offload-bundler
  $B --type=o --input=$w/fatbin.bundle --output=$w/k.co --targets=hipv4-amdgcn-amd-amdhsa--gfx1100 --unbundle 2>$w/bundler.err \
    || $B --type=o --input=$w/fatbin.bundle --output=$w/k.co --targets=hip-amdgcn-amd-amdhsa--gfx1100 --unbundle 2>>$w/bundler.err \
    || { echo "kres: $n: clang-offload-bundler failed (targets in the bundle: $($B --type=o --input=$w/fatbin.bundle --list 2>&1 | tr '\n' ' ')): $(head -2 $w/bundler.err)"; return 1; }
  $r/lib/llvm/bin/llvm-readelf --notes $w/k.co > $w/notes.txt 2>$w/readelf.err || { echo "kres: $n: llvm-readelf --notes failed"; return 1; }
  awk '
    function flush() { if (name != "") printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n", name, vg, sg, vs, ss, pv, lds; name = "" }
    /^ *- \.agpr_count:/ { flush(); vg = sg = vs = ss = pv = lds = 0; kcol = index($0, ".agpr_count"); inrec = 1; next }
    inrec { match($0, /[^ ]/); if (RSTART != kcol) next }
    inrec && /^ *\.name:/ { name = $2; next }
    inrec && /^ *\.vgpr_count:/ { vg = $2; next }
    inrec && /^ *\.sgpr_count:/ { sg = $2; next }
    inrec && /^ *\.vgpr_spill_count:/ { vs = $2; next }
    inrec && /^ *\.sgpr_spill_count:/ { ss = $2; next }
    inrec && /^ *\.private_segment_fixed_size:/ { pv = $2; next }
    inrec && /^ *\.group_segment_fixed_size:/ { lds = $2; next }
    END { flush() }' $w/notes.txt | sort -u > $O/$n.tsv
  echo "kres: $n: $(wc -l < $O/$n.tsv) kernels in $O/$n.tsv"
}
dump mrg $D/build-mrg/strata /opt/rocm/core-10.0 || true
dump 102 $D/build-102/strata /opt/rocm/core-10.2 || true
if [ -s $O/mrg.tsv ] && [ -s $O/102.tsv ]; then
  awk -F'\t' 'FNR==NR { a[$1]=$0; next }
    ($1 in a) { split(a[$1], x, "\t"); if (x[2]!=$2 || ((x[6]>0)!=($6>0))) printf "%s\tvgpr %s -> %s\tsgpr %s -> %s\tvgpr_spill %s -> %s\tprivate %s -> %s\tlds %s -> %s\n", $1, x[2], $2, x[3], $3, x[4], $4, x[6], $6, x[7], $7 }' $O/mrg.tsv $O/102.tsv | sort > $O/diff-body.txt
  cut -f1 $O/mrg.tsv | sort -u > $O/nmrg.txt; cut -f1 $O/102.tsv | sort -u > $O/n102.txt
  {
    echo "kernels in both: $(comm -12 $O/nmrg.txt $O/n102.txt | wc -l); only in mrg: $(comm -23 $O/nmrg.txt $O/n102.txt | wc -l); only in 102: $(comm -13 $O/nmrg.txt $O/n102.txt | wc -l)"
    echo "differ (vgpr count, or spill state): $(wc -l < $O/diff-body.txt)"
    echo "spilling in 102: $(awk -F'\t' '$6>0' $O/102.tsv | wc -l)  spilling in mrg: $(awk -F'\t' '$6>0' $O/mrg.tsv | wc -l)"
    echo "---"; cat $O/diff-body.txt
  } > $O/diff.txt
  head -6 $O/diff.txt
else
  echo "kres: no comparison (a dump is empty; see $O/*.work/*.err)"
fi
echo KRES_DONE
exit 0
