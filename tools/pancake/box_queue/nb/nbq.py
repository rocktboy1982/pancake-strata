#!/usr/bin/env python3
"""nbq.py - install the NEW-BASE queue (re-base onto upstream v0.2.27) into stages.txt.  Runs ON THE BOX (python3).  PC-written 2026-12-05, NOT RUN, NOT installed.

    python3 nbq.py --dry-run --expect-last NAME [--groups build,trio,q20,screens,ink,followups] [--skip NAME,NAME]   print everything (anchor, running stage, moved lines, new lines, estimates, full diff); write nothing
    python3 nbq.py --expect-last NAME [--groups ...] [--skip ...]                                              install
    python3 nbq.py --undo [--dry-run] [--force]                                                                restore stages.txt (and stages.held.txt) BYTE-IDENTICAL from the backups of the install

--expect-last NAME is REQUIRED for an install (and for its dry run): the last stage line of stages.txt right now (the queue moves: `tail -n 1 stages.txt` first).  An install:
  (a) backs up stages.txt  to stages.txt.bak-nbq-<stamp>  (and stages.held.txt if it exists), records both sha256 + the sha256 of the new stages.txt in stages.nbq.state,
  (b) MOVES the old PENDING stages (no .done / .failed marker) that are redirected / obsolete into $D/stages.held.txt - NOTHING is deleted: each held line is preceded by a reason line;
      the KEEP stages (q36pf-scr-qw, s1-mem) and every line that already carries a marker stay where they are; a pending stage that is in neither table = REFUSED (never guessed; --allow-unknown overrides),
      the stage that is RUNNING at install stays in place (finishes on the old binary); `--groups none` only moves (holds) and appends nothing,
  (c) appends the new order (below) after the real last line, atomically (tmp + rename), never touching the running stage (the last START without END/FAIL in run.log): a MOVE of the running stage is refused,
  (d) re-reads the result and checks: running line + every kept line byte-identical and in order, no duplicate name, no marker clash, no waiter gate word in a new line; otherwise it restores the backup at once.
--undo restores the backups (refused when stages.txt is not the file this install wrote, i.e. someone appended since: --force restores anyway and prints what is lost).
Missing files a new stage needs (checked at install: package scripts, bundles, heads) = REFUSED, listing them: copy the packages first (README-nb.txt).  Env: LEADS_D overrides the leads-test directory (stub tests).
Estimates in the tables are LABELLED: E = from a package / plan estimate, M = measured on the box, none = not found (never invented)."""
import difflib, hashlib, json, os, re, shutil, sys, time

D = os.environ.get("LEADS_D", "/home/dan/clone-of-d/pancake-box/leads-test")
STG = D + "/stages.txt"; HELD = D + "/stages.held.txt"; STATE_F = D + "/stages.nbq.state"; SDIR = D + "/state"
FORBIDDEN = ["abtest", "strata", "ctest", "ninja", "cmake", "clang", "bench-", "quality_gate", "server.py", "force_check", "replay_turns", "build.sh", "smoke.py", "task_gate", "pkill"]
GROUPS = ["build", "trio", "q20", "screens", "ink", "followups"]

def rd(stage, build, cmd, label="", subst=""):
    pre = "RD_STAGE=%s " % stage
    if label: pre += "RD_LABEL=%s " % label
    if subst: pre += "RD_SUBST='%s' " % subst
    q = "'%s'" % cmd if (" && " in cmd or "'" not in cmd and cmd.startswith(("MP_", "HDD"))) else cmd
    return "%ssh $D/nb/rd_run.sh %s %s" % (pre, build, q)

NBF = ["nb/nb_common.sh", "nb/rd_run.sh", "nb/rd_patch.py", "nb/rd_proof.py"]
# name, quiet, command ($D = leads-test), estimate (min lo, hi, label), group, binary, needs (files below $D), replaces (old stage), note
NEW = [
 ("nbmake-up27", 30, "sh $D/nb/nb_make.sh up27", (15, 35, "E: half of the p27 package's 25-60 min for two trees"), "build", "build-up27 (stock v0.2.27)", ["nb/nb_make.sh", "nb/nb_env.sh", "nb/pos27.bundle", "nb/up27.head", "build4.sh"], None, "stock control build (no stock v0.2.27 build exists on the box: build-stock = v0.2.23)"),
 ("nbmake-pos27", 30, "sh $D/nb/nb_make.sh pos27", (15, 35, "E"), "build", "build-pos27 (positives-v0227 FINAL)", ["nb/nb_make.sh", "nb/pos27.bundle", "nb/pos27.head", "build4.sh"], None, ""),
 ("nbmake-dev27", 30, "sh $D/nb/nb_make.sh dev27", (15, 45, "E"), "build", "build-dev27 (dev-v0227)", ["nb/nb_make.sh", "nb/dev27.bundle", "nb/dev27.head", "build4.sh"], None, "the dev27 head is an input file: rebuild the bundle (bundle_make.sh) if the branch moved"),
 ("nbtest", 10, "sh $D/nb/nb_tests.sh", (30, 75, "E: p27 package 10-25 min per tree x 3"), "build", "host tests of the 3 trees", ["nb/nb_tests.sh"], None, ""),
 ("nbmake-pos27-102", 30, "sh $D/nb/nb_make.sh pos27 102", (20, 45, "E: tpmake estimate"), "build", "build-pos27-102 (ROCm 10.2 + tuning folder)", ["nb/nb_make.sh", "p24wt/bench/results/2026-12-02-arch/p102_make.sh"], None, ""),
 ("nbmake-dev27-102", 30, "sh $D/nb/nb_make.sh dev27 102", (20, 45, "E"), "build", "build-dev27-102 (ROCm 10.2)", ["nb/nb_make.sh", "p24wt/bench/results/2026-12-02-arch/p102_make.sh"], None, ""),
 ("nbink-dev27", 1, "sh $D/nb/nb_inkbin.sh dev27", (1, 2, "E: a copy + sha256"), "build", "bin/ink-dev27.bin", ["nb/nb_inkbin.sh"], None, "the Inkling engine of build-dev27 for the Inkling stages"),
 ("nbtrio-iq2xs", 5, "sh $D/nb/nb_trio.sh iq2xs", (25, 45, "E: p27 20-25 min for 4 arms, 5 arms here; cap 45"), "trio", "up27 vs pos27 vs dev27", ["nb/nb_trio.sh", "nb/nb_trio_sum.py"], None, "no-regression, IQ2_XS stack"),
 ("nbtrio-iq3s", 5, "sh $D/nb/nb_trio.sh iq3s", (25, 45, "E"), "trio", "up27 vs pos27 vs dev27", ["nb/nb_trio.sh", "nb/nb_trio_sum.py"], None, "no-regression, IQ3_S stack (shard 1 must be a real file: it is, 2026-12-05)"),
 ("nbtlret", 5, "sh $D/q20/q20ret.sh", None, "q20", "-", ["q20/q20ret.sh"], "tlret", "Q2_0 shard back to the nvme (28.8 GB; owner 2026-12-05: Q2_0 ECAP confirm right after the trio; box 2026-12-05: shard 1 is a symlink to the HDD)"),
 ("nbtl-q20-speed", 1, rd("nbtl-q20-speed", "build-pos27", "sh $D/tailgate/tl_speed.sh", "tl-q20-speed", "longdec32k=longdec64k"), (40, 75, "E: owner 40-60 min; package 45-75 min (21 starts x 2-3 min)"), "q20", "build-pos27", ["tailgate/tl_speed.sh", "tailgate/tl_speedsum.py"], "tl-q20-speed", "Q2_0 ECAP CONFIRM (owner 2026-12-05, the ONE follow-up of this feature on this model): spec 1500 = ECAP lowered gate (ECAP=0 + MIN_ROWS 5) and ecap1 vs exact ref, n=4 starts per arm, A B B A, ref-late/ecap-late, regime canary floor 1500, cases short, edit (cold + warm per start), longdec32k RENAMED to longdec64k by RD_SUBST (the 64K decode case of T-2121); build-pos27 because ECAP / MIN_ROWS are positives members"),
 ("nbtlpark", 1, "HDDPARK_REUSE=1 sh $D/q20/hddpark.sh /home/dan/clone-of-d/Strata-data/models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf", None, "q20", "-", ["q20/hddpark.sh"], "tlpark", "Q2_0 shard to the HDD after the last Q2_0 stage"),
 # ---- screens (one screen per feature per model)
 ("nbkn-screen", 5, rd("nbkn-screen", "build-dev27", "sh $D/kn/kn_run.sh screen", "knscreen"), (60, 115, "E: package A+B 10-25 + C 50-90, UNMEASURED"), "screens", "build-dev27", ["kn/kn_run.sh", "kn/kn_spec.py", "kn/1700-kn-screen.json"], None, "R12 / R15 kernels: byte parity on the card first, then microbench, then ONE speed screen"),
 ("nbs1-q36fl", 5, rd("nbs1-q36fl", "build-dev27", "sh $D/s1/s1_run.sh s1q36fl", "s1q36fl"), (15, 30, "E"), "screens", "build-dev27", ["s1/s1_run.sh", "s1/cfg/s1q36fl.json"], "s1-q36fl", "Q36_FA / ATT_GROUPED / DENSE_MMQ / FA_HEAVY_FIRST, Qwen3.6 Q4_K_XL"),
 ("nbs1-q36res", 5, rd("nbs1-q36res", "build-dev27", "sh $D/s1/s1_run.sh s1q36res", "s1q36res"), (15, 30, "E"), "screens", "build-dev27", ["s1/s1_run.sh", "s1/cfg/s1q36res.json"], "s1-q36res", "resident-expert lever, Qwen3.6"),
 ("nbq36pf27-orn", 5, rd("nbq36pf27-orn", "build-dev27", "sh $D/q36pf/q36pf_pre.sh q36pf-scr-orn nvme25 built hddlink:ornith-Q4_K_M && cp $D/q36pf/1470-q36pf-screen-ornith.json $D/p24wt/bench/specs/ && sh $D/tfa/tfa_q36prep.sh && . $D/env-p24.sh && . $D/mrgwt/bench/results/2026-12-02-arch/screenp.sh && screenp q36pf-scr-orn 1470-q36pf-screen-ornith 100", "q36pf27-orn", "q36pf-scr-orn=q36pf27-orn;q36pf-scr-qw=q36pf27-qw"), (25, 40, "E: spec note; the OLD run of this screen was killed by its 71 min timeout (rc 124, 00:15 box)"), "screens", "build-dev27", ["q36pf/q36pf_pre.sh", "q36pf/1470-q36pf-screen-ornith.json", "tfa/tfa_q36prep.sh"], None, "Q36_PF_GROUPED / REQUANT_DOWN on Ornith: re-screen on the new base (old run failed rc 124, never finished)"),
 ("nbq36pf27-qw", 5, rd("nbq36pf27-qw", "build-dev27", "sh $D/q36pf/q36pf_pre.sh q36pf-scr-qw nvme25 built nvmemodel && cp $D/q36pf/1471-q36pf-screen-qwen.json $D/p24wt/bench/specs/ && sh $D/tfa/tfa_q36prep.sh && . $D/env-p24.sh && . $D/mrgwt/bench/results/2026-12-02-arch/screenp.sh && screenp q36pf-scr-qw 1471-q36pf-screen-qwen 200", "q36pf27-qw", "q36pf-scr-orn=q36pf27-orn;q36pf-scr-qw=q36pf27-qw"), (12, 18, "E: spec note"), "screens", "build-dev27", ["q36pf/q36pf_pre.sh", "q36pf/1471-q36pf-screen-qwen.json", "tfa/tfa_q36prep.sh"], None, "control: Q36_PF_GROUPED must be INERT on Qwen Q4_K_XL"),
 ("nbcl-adapt", 1, rd("nbcl-adapt", "build-dev27", "sh $D/cheapleads/cl_run.sh adapt-scr", "adapt-scr"), (13, 20, "E"), "screens", "build-dev27", ["cheapleads/cl_run.sh"], "cl-adapt-scr", "ADAPT_MID"),
 ("nbcl-hsa", 1, rd("nbcl-hsa", "build-dev27", "sh $D/cheapleads/cl_run.sh hsa-scr", "hsa-scr"), (11, 17, "E"), "screens", "build-dev27", ["cheapleads/cl_run.sh"], "cl-hsa-scr", "GPU_MAX_HW_QUEUES / HSA env"),
 ("nbcl-health", 1, rd("nbcl-health", "build-dev27", "sh $D/cheapleads/cl_run.sh health-scr", "health-scr"), (13, 22, "E"), "screens", "build-dev27", ["cheapleads/cl_run.sh"], "cl-health-scr", "per-start decode health check"),
 ("nbcl-pass", 1, rd("nbcl-pass", "build-dev27", "sh $D/cheapleads/cl_run.sh pass-scr", "pass-scr"), (22, 40, "E"), "screens", "build-dev27", ["cheapleads/cl_run.sh"], "cl-pass-scr", "pass-size KL probe"),
 ("nbs1-r9", 1, rd("nbs1-r9", "build-dev27", "sh $D/s1/s1_run.sh s1r9", "s1r9"), (15, 30, "E"), "screens", "build-dev27", ["s1/s1_run.sh"], "s1-r9", "suffix-draft"),
 ("nbs1-r14", 1, rd("nbs1-r14", "build-dev27", "sh $D/s1/s1_r14.sh", "s1r14"), (28, 32, "E"), "screens", "build-dev27", ["s1/s1_r14.sh"], "s1-r14", "cache stats / swap-block"),
 ("nbs1-recqsa", 1, rd("nbs1-recqsa", "build-dev27", "sh $D/s1/s1_run.sh s1recqsa", "s1recqsa"), (15, 30, "E"), "screens", "build-dev27", ["s1/s1_run.sh"], "s1-recqsa", "QSA_SPLIT_GRID"),
 ("nbs1-record", 1, rd("nbs1-record", "build-dev27", "sh $D/s1/s1_run.sh s1record", "s1record"), (15, 30, "E"), "screens", "build-dev27", ["s1/s1_run.sh"], "s1-record", "DECODE_ORDER_SMALL"),
 ("nbs1-recscan", 1, rd("nbs1-recscan", "build-dev27", "sh $D/s1/s1_run.sh s1recscan", "s1recscan"), (15, 30, "E"), "screens", "build-dev27", ["s1/s1_run.sh"], "s1-recscan", "VERIFY_SHARED_SCAN"),
 ("nbs1-swapclk", 1, rd("nbs1-swapclk", "build-dev27", "sh $D/s1/s1_run.sh s1swapclk", "s1swapclk"), (15, 30, "E"), "screens", "build-dev27", ["s1/s1_run.sh"], "s1-swapclk", "SWAP_BUDGET_CLOCK"),
 ("nbs1-combine", 1, rd("nbs1-combine", "build-dev27", "sh $D/s1/s1_run.sh s1combine", "s1combine"), (15, 30, "E"), "screens", "build-dev27", ["s1/s1_run.sh"], "s1-combine", "COMBINE_CPU / DF2_GEMM_NCOLS"),
 ("nbs1-ecapmr", 1, rd("nbs1-ecapmr", "build-dev27", "sh $D/s1/s1_run.sh s1ecapmr", "s1ecapmr"), (15, 30, "E"), "screens", "build-dev27", ["s1/s1_run.sh"], "s1-ecapmr", "ECAP_MIN_ROWS 4 / 3"),
 ("nbs1-pwr", 10, rd("nbs1-pwr", "build-dev27", "sh $D/s1/s1_pwr.sh", "s1pwr"), (30, 35, "E"), "screens", "build-dev27", ["s1/s1_pwr.sh"], "s1-pwr", "GPU power profile COMPUTE ABBA (sudo helper installed)"),
 ("nbtrnscreen", 5, rd("nbtrnscreen", "build-dev27", "sh $D/trn/trn_run.sh screen", "trnscreen"), (21, 42, "E"), "screens", "build-dev27", ["trn/trn_run.sh"], "trnscreen", "ROUTE_TAIL_SKIP / ROUTE_TAIL_RENORM"),
 ("nbgdn-iq2", 5, rd("nbgdn-iq2", "build-dev27", "sh $D/gdn/gdn_screen.sh iq2xs", "gdnscr-iq2"), (40, 50, "E"), "screens", "build-dev27", ["gdn/gdn_screen.sh"], None, "GDN_CHUNKED confirm screen, IQ2_XS stack (spec 1480)"),
 ("nbgdn-iq3", 5, rd("nbgdn-iq3", "build-dev27", "sh $D/gdn/gdn_screen.sh iq3s", "gdnscr-iq3"), (35, 45, "E"), "screens", "build-dev27", ["gdn/gdn_screen.sh"], None, "GDN_CHUNKED confirm screen, IQ3_S arena (spec 1481)"),
 ("nbb4-screen", 5, rd("nbb4-screen", "build-dev27", "sh $D/b4/b4_screen.sh screen", "b4screen"), (32, 43, "E"), "screens", "build-dev27", ["b4/b4_screen.sh"], None, "B4 telemetry overhead (b4make is obsolete: B4 is in dev27)"),
 ("nbmp-minp", 5, rd("nbmp-minp", "build-dev27", "MP_LEAN=1 sh $D/mp/mp_speed.sh", "mpminp"), (22, 22, "E: --lean about 22 min"), "screens", "build-dev27", ["mp/mp_speed.sh"], None, "spec-min-p cutoff on the MTP drafter (owner answer 9, --lean)"),
 ("nbtpscreen", 1, rd("nbtpscreen", "build-pos27-102", "sh $D/tablepromo/tpscreen.sh", "tpscreen"), (25, 45, "E"), "screens", "build-pos27-102", ["tablepromo/tpscreen.sh", "tablepromo/1190-tp-table-vs-fallback.json"], "tpscreen", "hipBLASLt table vs fallback on the ROCm 10.2 build of positives-v0227 (owner answer 6)"),
 ("nbs1-reccopy", 1, rd("nbs1-reccopy", "build-dev27-102", "sh $D/s1/s1_run.sh s1reccopy", "s1reccopy"), (15, 30, "E"), "screens", "build-dev27-102", ["s1/s1_run.sh"], "s1-reccopy", "DECODE_COPY_BATCH on ROCm 10.2"),
 # ---- Inkling window (one unpark / park)
 ("nbink-unpark", 1, "sh $D/inkling/cmb/ink_cmb_unpark.sh", (3, 3, "E: package figure"), "ink", "-", ["inkling/cmb/ink_cmb_unpark.sh"], "s1-inkunpark", "Inkling pack back to the nvme (one window for all Inkling stages)"),
 ("nbs1-ink", 5, rd("nbs1-ink", "build-dev27", "sh $D/s1/s1_ink.sh", "s1ink"), (22, 30, "E"), "ink", "bin/ink-dev27.bin", ["s1/s1_ink.sh"], "s1-ink", "STRATA_INK_MAX_PREFILL_CHUNK sweep"),
 ("nbinkfast-screen", 5, rd("nbinkfast-screen", "build-dev27", "sh $D/inkling/fast/ink_fast_screen.sh", "inkfastscreen"), (32, 50, "E: package, screen + KL together"), "ink", "bin/ink-dev27.bin", ["inkling/fast/ink_fast_screen.sh"], "inkfastscreen", "the five INK_FAST_* sub-switches"),
 ("nbinkfast-kl", 5, rd("nbinkfast-kl", "build-dev27", "sh $D/inkling/fast/ink_fast_kl.sh", "inkfastkl"), None, "ink", "bin/ink-dev27.bin", ["inkling/fast/ink_fast_kl.sh"], "inkfastkl", "KL at 32768 for the gaining arms (time counted in the line above)"),
 ("nbinkq8-screen", 10, rd("nbinkq8-screen", "build-dev27", "sh $D/inkling/q8t/ink_q8t_screen.sh", "inkq8screen"), (120, 150, "E: package 'at most 2-2.5 h' - the longest single stage; owner may drop it"), "ink", "bin/ink-dev27.bin", ["inkling/q8t/ink_q8t_screen.sh"], None, "STRATA_INK_Q8_TRUNK (lossy) screen"),
 ("nbinkq8-kl", 5, rd("nbinkq8-kl", "build-dev27", "sh $D/inkling/q8t/ink_q8t_kl.sh", "inkq8kl"), (10, 20, "E"), "ink", "bin/ink-dev27.bin", ["inkling/q8t/ink_q8t_kl.sh"], None, "KL of the Q8 trunk"),
 ("nbink-park", 1, "HDDPARK_REUSE=1 sh $D/dualmode/dm_ikpark.sh", (3, 3, "E: package figure"), "ink", "-", ["dualmode/dm_ikpark.sh"], "s1-inkpark", "Inkling pack to the HDD again"),
 # ---- follow-ups (at most ONE per feature per model) and the long gates
 ("nbkvw-g-q4", 1, rd("nbkvw-g-q4", "build-pos27", "sh $D/q36kv/kv_gate.sh kvw-g-q4 q4 ang", "kvw-g-q4"), (50, 50, "E: plan table"), "followups", "build-pos27", ["q36kv/kv_gate.sh"], "kvw-g-q4", "quality gate of --kv fp16/int8 on Qwen3.6 Q4 (owner answer 5)"),
 ("nbkvw-c-q6", 5, rd("nbkvw-c-q6", "build-pos27", "sh $D/q36kv/kv_speed.sh kvw-c-q6 q6 1472-q36kv-conf-q6 200 5400", "kvw-c-q6"), (90, 90, "E: this is the CAP of 5400 s, the real duration is not found"), "followups", "build-pos27", ["q36kv/kv_speed.sh"], "kvw-c-q6", "KV width speed confirm, Q6_K_XL"),
 ("nbkvw-c-orn", 5, rd("nbkvw-c-orn", "build-pos27", "sh $D/q36kv/kv_speed.sh kvw-c-orn orn 1473-q36kv-conf-orn 200 5400", "kvw-c-orn"), (90, 90, "E: this is the CAP of 5400 s, the real duration is not found"), "followups", "build-pos27", ["q36kv/kv_speed.sh"], "kvw-c-orn", "KV width speed confirm, Ornith"),
 ("nbb4-trace", 5, rd("nbb4-trace", "build-dev27", "sh $D/b4/b4_screen.sh trace", "b4trace"), (5, 8, "E"), "followups", "build-dev27", ["b4/b4_screen.sh"], None, "THE ONE B4 follow-up (refuses unless the screen says B4 proof=ok)"),
 ("nbtl-iq2-tgh", 1, rd("nbtl-iq2-tgh", "build-pos27", "sh $D/tailgate/tl_tg.sh iq2xs history", "tl-iq2-tgh"), (60, 96, "E"), "followups", "build-pos27", ["tailgate/tl_tg.sh"], "tl-iq2-tgh", "REDO on the new build (owner answer 4): history gate of ROUTE_TAIL_SKIP; pos27 chosen (OWNER CHECK: dev27 is the alternative)"),
 ("nbtl-iq3-tgh", 1, rd("nbtl-iq3-tgh", "build-pos27", "sh $D/tailgate/tl_tg.sh iq3s history", "tl-iq3-tgh"), (95, 105, "E"), "followups", "build-pos27", ["tailgate/tl_tg.sh"], "tl-iq3-tgh", "REDO on the new build (owner answer 4)"),
]
# old pending stage -> (action, reason, replaced-by).  KEEP = stays in place untouched.
KEEP = {"q36pf-scr-orn": "old build, finish where it is", "q36pf-scr-qw": "old-base control of the q36pf pair; cheap; finishes in place (a dev27 re-screen is queued as nbq36pf27-qw)", "s1-mem": "binary independent (dmidecode): stays"}
MOVE = {}
for n in NEW:
    if n[7]:
        act = "REDIRECT"
        MOVE[n[7]] = (act, "REDIRECT to %s as %s (%s)" % (n[5], n[0], n[8]), n[0])
MOVE.update({
 "trnmake": ("OBSOLETE", "build of tx-tailrenorm: obsolete once D5 is in dev-v0227 (build-dev27 carries it)", None),
 "inkfastbuild": ("OBSOLETE", "build of tx-inkfast: obsolete once D17 is in dev-v0227 (nbink-dev27 copies the engine of build-dev27)", None),
 "inkfastunpark": ("MERGED", "one Inkling unpark window (nbink-unpark) serves all Inkling stages", "nbink-unpark"),
 "inkfastpark": ("MERGED", "one Inkling park (nbink-park) closes the window", "nbink-park"),
})
for k in ("s1-inkunpark", "s1-ink", "s1-inkpark", "inkfastscreen", "inkfastkl"):
    pass

def sha(b): return hashlib.sha256(b).hexdigest()
def name_of(l):
    l = l.strip()
    return None if (not l or l.startswith("#")) else l.split("|")[0]
def read_lines(p):
    return open(p, "rb").read().decode("utf-8").split("\n") if os.path.exists(p) else []
def markers(n):
    return os.path.exists("%s/%s.done" % (SDIR, n)) or os.path.exists("%s/%s.failed" % (SDIR, n))
def running():
    """last START without a later END/FAIL in run.log"""
    p = D + "/run.log"
    if not os.path.exists(p): return None
    last = None
    for l in open(p, errors="replace").read().splitlines()[-400:]:
        m = re.match(r"\S+ \S+ START (\S+)", l)
        if m: last = m.group(1)
        m = re.match(r"\S+ \S+ (?:END|FAIL) (\S+)", l)
        if m and last == m.group(1): last = None
    return last

def build_new(groups, skip):
    out = []
    for (name, q, cmd, est, grp, binary, needs, repl, note) in NEW:
        if grp not in groups or name in skip: continue
        out.append((name, q, cmd.replace("$D", D), est, grp, binary, needs, repl, note))
    return out

def fmt_est(est):
    if not est: return "none (not found)"
    return "%d-%d min [%s]" % (est[0], est[1], est[2]) if est[0] != est[1] else "%d min [%s]" % (est[0], est[2])

def main(argv):
    a = argv[1:]
    dry = "--dry-run" in a; undo = "--undo" in a; force = "--force" in a; allow_unknown = "--allow-unknown" in a
    def opt(f):
        return a[a.index(f) + 1] if f in a and a.index(f) + 1 < len(a) else None
    groups = [g for g in (opt("--groups") or ",".join(GROUPS)).split(",") if g != "none"]; skip = (opt("--skip") or "").split(",")
    if undo: return do_undo(dry, force)
    expect = opt("--expect-last")
    if not expect:
        print("REFUSED: --expect-last NAME is REQUIRED (the last stage of stages.txt right now: tail -n 1 stages.txt)"); return 2
    for g in groups:
        if g not in GROUPS: print("REFUSED: unknown group %s (groups: %s)" % (g, ",".join(GROUPS))); return 2
    raw = open(STG, "rb").read(); text = raw.decode("utf-8"); lines = text.split("\n")
    trail = text.endswith("\n")
    body = lines[:-1] if trail else lines
    names = [name_of(l) for l in body]
    real = [n for n in names if n]
    last = real[-1] if real else None
    print("anchor: last stage of stages.txt = %s (expected %s)" % (last, expect))
    if last != expect: print("REFUSED: the queue moved (last stage is %s, --expect-last says %s): re-read tail -n 1 stages.txt" % (last, expect)); return 2
    run = running(); print("running stage (last START without END/FAIL in run.log): %s" % run)
    if os.path.exists(STATE_F): print("REFUSED: %s exists: an install is recorded; --undo first (or remove the state file by hand after reading it)" % STATE_F); return 2
    new = build_new(groups, skip)
    # ---- classify the pending old stages
    held, keep_p, unknown = [], [], []
    for i, l in enumerate(body):
        n = name_of(l)
        if not n or markers(n): continue
        if n in KEEP: keep_p.append(n)
        elif n in MOVE:
            if n == run:
                keep_p.append(n); KEEP[n] = "RUNNING at install: stays in place and finishes on the OLD binary (never interrupted); its redirected twin is queued (if its group is chosen)"
                continue
            held.append((i, n, l))
        else: unknown.append(n)
    if unknown and not allow_unknown:
        print("REFUSED: pending stages that are in neither the KEEP nor the MOVE table (never guessed): %s  (read them; --allow-unknown leaves them in place)" % ", ".join(unknown)); return 2
    # ---- checks of the new lines
    errs = []
    present = set(n for n in names if n)
    for (name, q, cmd, est, grp, binary, needs, repl, note) in new:
        line = "%s|%s|%s" % (name, q, cmd)
        for w in FORBIDDEN:
            if w in line: errs.append("%s: the line contains the gate word '%s'" % (name, w))
        if name in present: errs.append("%s: already in stages.txt (installed before? undo first)" % name)
        if os.path.exists("%s/%s.done" % (SDIR, name)) or os.path.exists("%s/%s.failed" % (SDIR, name)): errs.append("%s: a state marker exists (name clash)" % name)
        for f in NBF + needs:
            if not os.path.exists("%s/%s" % (D, f)): errs.append("%s: missing file %s/%s" % (name, D, f))
    if errs:
        print("REFUSED:"); [print("  " + e) for e in sorted(set(errs))]; return 2
    # ---- build the new files
    drop = set(i for i, _, _ in held)
    kept = [l for i, l in enumerate(body) if i not in drop]
    newlines = ["%s|%s|%s" % (n[0], n[1], n[2]) for n in new]
    hdr = ["# %s - written by nbq.py %s: stages moved OUT of stages.txt by the re-base onto upstream v0.2.27 (their redirected / obsolete copies are queued under new names). NOTHING IS DELETED:" % (os.path.basename(HELD), time.strftime("%F %T")),
           "# each entry = one reason line (# nbq ...) + the original stages.txt line, byte-identical. To run one again: copy the line (not the comment) back to the END of stages.txt."]
    held_old = read_lines(HELD); held_names = set(name_of(x) for x in held_old if name_of(x))
    hl = []
    if not held_old: hl += hdr
    else: hl += [x for x in held_old if x != ""] 
    stamp = time.strftime("%F %T")
    for i, n, l in held:
        if n in held_names: continue
        act, why, rep = MOVE[n]
        hl.append("# nbq %s | %s | %s -> %s | %s" % (stamp, n, act, rep or "none", why))
        hl.append(l)
    new_stg = "\n".join(kept + [x for x in newlines]) + "\n"
    # keep the original ending style when nothing is appended after a missing newline: always end with \n
    print("\n== PENDING OLD STAGES (%d): KEEP %d, MOVE to held %d" % (len(keep_p) + len(held) + len(unknown), len(keep_p), len(held)))
    for n in keep_p: print("  KEEP  %-18s %s" % (n, KEEP[n]))
    for i, n, l in held: print("  HOLD  %-18s %s | %s" % (n, MOVE[n][0], MOVE[n][1]))
    print("\n== NEW STAGES appended after the real last line (%d), order:" % len(new))
    lo = hi = 0; nm = 0
    for (name, q, cmd, est, grp, binary, needs, repl, note) in new:
        print("  %-18s q=%-3s %-9s %-26s est %s" % (name, q, grp, binary, fmt_est(est)))
        if est: lo += est[0]; hi += est[1]
        else: nm += 1
    print("  SUM of the listed estimates: %d-%d min = %.1f-%.1f h (ESTIMATE; %d stage(s) without a figure: not in the sum; nothing here is measured)" % (lo, hi, lo / 60.0, hi / 60.0, nm))
    print("\n== DIFF stages.txt (old -> new)")
    for d in difflib.unified_diff(body, new_stg.rstrip("\n").split("\n"), "stages.txt", "stages.txt.new", lineterm="", n=1): print(d)
    print("\n== stages.held.txt gets %d lines:" % (len(hl) - len(held_old)))
    for x in hl[len(held_old):]: print("  + " + x)
    if dry: print("\nDRY RUN: nothing written."); return 0
    # ---- install
    stampf = time.strftime("%Y%m%d-%H%M%S")
    bak = "%s.bak-nbq-%s" % (STG, stampf); shutil.copyfile(STG, bak)
    hbak = None
    if os.path.exists(HELD): hbak = "%s.bak-nbq-%s" % (HELD, stampf); shutil.copyfile(HELD, hbak)
    state = {"stamp": stampf, "stages_bak": bak, "stages_bak_sha": sha(raw), "held_bak": hbak, "held_existed": os.path.exists(HELD),
             "held_bak_sha": sha(open(HELD, "rb").read()) if hbak else None}
    tmp = STG + ".nbq.tmp"
    open(tmp, "wb").write(new_stg.encode("utf-8")); os.replace(tmp, STG)
    htmp = HELD + ".nbq.tmp"; open(htmp, "wb").write(("\n".join(hl) + "\n").encode("utf-8")); os.replace(htmp, HELD)
    state["stages_new_sha"] = sha(open(STG, "rb").read()); state["held_new_sha"] = sha(open(HELD, "rb").read())
    open(STATE_F, "w").write(json.dumps(state, indent=1) + "\n")
    # ---- verify
    chk = open(STG, "rb").read().decode("utf-8").split("\n")[:-1]
    ok = True
    expect_kept = kept
    if chk[:len(expect_kept)] != expect_kept: ok = False; print("VERIFY FAIL: kept lines differ")
    if run and not any(name_of(l) == run for l in chk): ok = False; print("VERIFY FAIL: running stage line gone")
    cn = [name_of(l) for l in chk if name_of(l)]
    if len(cn) != len(set(cn)): ok = False; print("VERIFY FAIL: duplicate names")
    for (i, n, l) in held:
        if l in chk: ok = False; print("VERIFY FAIL: held line still in stages.txt: %s" % n)
        if l not in open(HELD, "rb").read().decode("utf-8").split("\n"): ok = False; print("VERIFY FAIL: held line missing in held file: %s" % n)
    if not ok:
        print("restoring the backup at once"); shutil.copyfile(bak, STG)
        if hbak: shutil.copyfile(hbak, HELD)
        else: os.remove(HELD)
        os.remove(STATE_F); return 3
    print("\nINSTALLED: %d old lines held, %d new lines appended; backup %s; state %s; undo: python3 nbq.py --undo" % (len(held), len(newlines), bak, STATE_F))
    return 0

def do_undo(dry, force):
    if not os.path.exists(STATE_F): print("nothing to undo: no %s" % STATE_F); return 2
    st = json.load(open(STATE_F))
    cur = sha(open(STG, "rb").read())
    print("current stages.txt sha256 %s; install wrote %s" % (cur[:12], st["stages_new_sha"][:12]))
    if cur != st["stages_new_sha"]:
        lost = [l for l in open(STG, "rb").read().decode().split("\n") if l and l not in open(st["stages_bak"], "rb").read().decode().split("\n") and l.split("|")[0] not in [n[0] for n in NEW]]
        print("stages.txt changed after the install (lines added by others that the restore would LOSE):"); [print("   " + l[:200]) for l in lost]
        if not force: print("REFUSED: --force restores anyway"); return 2
    if dry: print("DRY RUN: would restore %s -> stages.txt and the held file; nothing written" % st["stages_bak"]); return 0
    if sha(open(st["stages_bak"], "rb").read()) != st["stages_bak_sha"]: print("REFUSED: the backup file changed"); return 2
    shutil.copyfile(st["stages_bak"], STG)
    if st["held_existed"]: shutil.copyfile(st["held_bak"], HELD)
    elif os.path.exists(HELD): os.remove(HELD)
    os.remove(STATE_F)
    print("UNDONE: stages.txt restored byte-identical (sha256 %s)%s" % (sha(open(STG, "rb").read())[:12], "; held file removed" if not st["held_existed"] else "; held file restored"))
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv))
