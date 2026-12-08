#!/usr/bin/env python3
# kill-by-bound HOLD (owner click 2026-12-05 'HOLD only'): move the 10 pending stages whose ceiling is below noise / measured no-gain / inert to stages.held.txt with a reason line (NOT deleted). backup stages.txt.bak-hold, atomic; never touches a stage with a marker or the running stage.
import os, shutil, sys, time
D = "/home/dan/clone-of-d/pancake-box/leads-test"; ST = D + "/stages.txt"; HD = D + "/stages.held.txt"; BK = ST + ".bak-hold"
R = {"nbq36pf27-qw": "MEASURED T-2144: PF_GROUPED gives no gain on Qwen3.6 Q4 prefill (bound 0)",
     "nbcl-adapt": "ADAPT_MID is a NO-OP on HIP by default (spec 1510 note): ceiling ~0",
     "nbcl-hsa": "HSA/queue env: robustness/idle power only, no speed claim",
     "nbcl-health": "diagnostic only; the regime canary already discards slow starts",
     "nbgdn-iq3": "earlier IQ3_S results negative (T-2073, T-2133); run only if nbgdn-iq2 confirms a gain",
     "nbb4-screen": "telemetry overhead check, ceiling 0% gain; only if telemetry is to ship",
     "nbmp-minp": "--spec-min-p is INERT on the daily DFlash2 stack (MEASURED in dmscreen logs); MTP stays off",
     "nbb4-trace": "diagnostic follow-up of nbb4-screen, 0% gain",
     "nbft-iq2-p1": "prefill kernel variants: ESTIMATE 0.6% end to end; T-2018 'low prospects'",
     "nbft-iq2-p3": "NH_DYNQ/DESC_CACHE/PF_DISPATCH: every arm bounded < 1.5% (T-2019)"}
cur = [l.rstrip("\n") for l in open(ST, encoding="utf-8")]
run = [l for l in open(D + "/run.log", errors="replace") if " START " in l or " END " in l or " FAIL " in l or " INTERRUPT " in l]
last = run[-1] if run else ""
keep, held = [], []
for l in cur:
    n = l.split("|")[0]
    if n in R and not os.path.exists("%s/state/%s.done" % (D, n)) and not os.path.exists("%s/state/%s.failed" % (D, n)) and (" START %s" % n) not in last:
        held.append("# held %s kill-by-bound (owner click 2026-12-05): %s" % (time.strftime("%F %T"), R[n])); held.append(l)
    else: keep.append(l)
if len(held) != 2 * len(R): print("WARNING: held %d of %d" % (len(held) // 2, len(R)))
if os.path.exists(BK): sys.exit("backup exists")
shutil.copyfile(ST, BK)
open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(keep) + "\n"); os.replace(ST + ".tmp", ST)
open(HD, "a", encoding="utf-8", newline="\n").write("\n".join(held) + "\n")
print("held", len(held) // 2, "stages:", [h.split("|")[0] for h in held if not h.startswith("#")])
