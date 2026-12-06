#!/bin/sh
# hl_report.sh (stage hlreport): collects the proof / census lines of the T1 screen (stage hlscreen) into results/hlreport.txt.  Read-only, always rc 0.  NOT RUN.
D=/home/dan/clone-of-d/pancake-box/leads-test; R=$D/results; O=$R/hlreport.txt
{ echo "hlreport $(date '+%F %T')"
  echo "== ROCM_ROOT proof lines in the screen stdout: 10.2 $(grep -c 'ROCM_ROOT /opt/rocm/core-10.2' $R/hlscreen.stdout 2>/dev/null) (expect >= 6 starts of 10.2: 3 arms + late), 10.0 $(grep -c 'ROCM_ROOT /opt/rocm/core-10.0' $R/hlscreen.stdout 2>/dev/null)"
  echo "== census / policy lines (stdout and any engine log beside it)"
  grep -rhE "hipBLASLt summary|Lt fallback|WARN_MISSING|HEURISTIC: (no tuning|dtype)|tuning enabled|version mismatch|cannot open tuning" $R/hlscreen.stdout $R/hlscreen* 2>/dev/null | sort | uniq -c | sort -rn | head -80
  echo "== verdict lines"; grep -hE "VERDICT|verdict|SCREEN_DONE|REGIME" $R/hlscreen.stdout 2>/dev/null | tail -40
} > "$O" 2>&1
echo "HLREPORT_DONE rc=0"; exit 0
