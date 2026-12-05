#!/usr/bin/env python3
"""gp_queue.py - queue the GATE PROGRAM stages (lossy winners: Q2_0 ECAP, Qwen3.6 KV width, IQ2_XS tail skip) into the box stages.txt.
RUNS ON THE BOX (python3).  PC-written 2026-12-05, NOT RUN on the box (stub-tested on the PC only).  No stage script is new: every line calls an existing script
through the ROCm 10.2 redirect shim nb102/rd_run.sh (or the existing memfix / q20ret / hddpark scripts).

Groups (letters; order = value order, see GATE-PROGRAM.md):
  A  KL probe of the KV widths on Qwen3.6 Q4 (1 stage)                         -> the cheapest decisive KV test
  B  Q2_0 ECAP re-gate on positives-v0227 / ROCm 10.2: shard back, memfix, token forcing, task gate (default + history), shard park
  C  KV width rest: memfix, KL Q6, needle+agreement Q6, KL Ornith, needle+agreement Ornith
  D  IQ2_XS tail-skip token forcing on 10.2 (OPT-IN group: queue it only after the trnscreen speed verdict, see README-gp.txt)
  --all = A,B,C   (D is never part of --all)

  python3 gp_queue.py --groups A,B,C --expect-last NAME [--before STAGE | --after STAGE] [--only n1,n2] [--dry-run]
  python3 gp_queue.py --undo [--groups ...] [--dry-run]       remove the gp-* lines that have NO state marker (backup stages.txt.bak-gp-undo*)
  python3 gp_queue.py --print                                  print the stage lines only (for gp_dry.sh / reading), writes nothing
  python3 gp_queue.py --verify                                 check that every file the lines name exists (run this on the box first), writes nothing

Position: default = after the last stage.  --before / --after STAGE: the anchor must exist, a --before anchor must have no .done/.failed marker and must not be the stage running now
(--after the running stage is allowed: the waiter reads stages.txt again before every START).  RECOMMENDED: --before <the first pending stage after the running one>.
--expect-last NAME is REQUIRED for a write: it must equal the last non-comment stage of stages.txt right now (the queue file you read is the one you change); it is also printed by --dry-run.
Backup stages.txt.bak-gp[.HHMMSS] before every write; atomic os.replace; LF only; a stage line with a waiter gate word (the waiter's PAT words + the box rules' list) is refused.
Idempotent per group: all names present = nothing to do; a partial set = refuse (use --undo).  NO guarded (.go marker) stages: an absent marker would mark the stage .done unrun.
Env GP_D = another leads-test directory (stub test).  Exit 0 ok / nothing to do, 2 refused."""
import os, re, shutil, sys, time

D = os.environ.get("GP_D", "/home/dan/clone-of-d/pancake-box/leads-test")
P = D + "/stages.txt"
# waiter PAT words (leads-run.v4.sh line 33, read 2026-12-05), the box rules' list, and kill-by-pattern: none may appear in a stage line
FORBIDDEN = ["strata --serve", "strata-", "strata", "force_check", "quality_gate", "abtest", "bench-", "ctest", "replay_turns", "task_gate", "cmake", "ninja", "clang", "cc1plus",
             "serve/server.py", "server.py", "night_queue", "run-queue-us", "win-chain", "valu_rate", "wmma_rate", "retained_replay", "rocprofv3", "hipflags-build", "kres-t9",
             "after-gate", "smoke.py", "wait_free", "gate-attrib", "go-when-free", "build.sh", "exl3_kld_check", "exl3-run", "pkill", "pgrep", "kill -f"]
RDS = D + "/nb102/rd_run.sh"
B = "build-pos27-102"
SHARD = "/home/dan/clone-of-d/Strata-data/models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf"


def rd(stage, label, script_args, env=""):
    """a stage that runs an existing script on the 10.2 positives build through the redirect shim"""
    e = (env + " " if env else "") + "RD_STAGE=%s " % stage + ("RD_LABEL=%s " % label if label else "")
    return e, "sh %s %s %s" % (RDS, B, script_args)


def kv(stage, label, key, mode):
    e, c = rd(stage, label, "sh %s/q36kv/kv_gate.sh %s %s %s" % (D, label, key, mode))
    return "%s|1|%s%s" % (stage, e, c)


def q20wbg(stage, tool, extra):
    sub = "wbg-q20-%s=gp-q20-%s;wbg-gates=gp-gates" % ("qg" if tool == "wbg_qg.sh" else "tg", "qg" if tool == "wbg_qg.sh" else "tg")
    e, c = rd(stage, "", "sh %s/wbg/%s q20%s" % (D, tool, extra), "WBG_ARMS=ref,ecap,ecap1 RD_SUBST='%s'" % sub)
    return "%s|1|%s%s" % (stage, e, c)


MEMFIX = lambda n: "%s|1|sh %s/hl/memfix.sh" % (n, D)
GROUPS = {
    "A": [kv("gp-kvl-q4", "kvw-kl-q4", "q4", "kl")],
    "B": ["gp-q20ret|5|sh %s/q20/q20ret.sh" % D,
          MEMFIX("gp-mf-b"),
          q20wbg("gp-q20-qg", "wbg_qg.sh", ""),
          q20wbg("gp-q20-tg", "wbg_tg.sh", ""),
          q20wbg("gp-q20-tgh", "wbg_tg.sh", " history"),
          "gp-q20park|1|HDDPARK_REUSE=1 sh %s/q20/hddpark.sh %s" % (D, SHARD)],
    "C": [MEMFIX("gp-mf-c"),
          kv("gp-kvl-q6", "kvw-kl-q6", "q6", "kl"),
          kv("gp-kvg-q6", "kvw-g-q6", "q6", "ang"),
          kv("gp-kvl-orn", "kvw-kl-orn", "orn", "kl"),
          kv("gp-kvg-orn", "kvw-g-orn", "orn", "ang")],
    "D": [MEMFIX("gp-mf-d"),
          "gp-tl-iq2-qg|1|QG_MODE=fixed TL_ARMS=ref,tail7,tail4 RD_STAGE=gp-tl-iq2-qg RD_LABEL=tl-iq2-qg sh %s %s sh %s/tailgate/tl_qg.sh iq2xs" % (RDS, B, D)],
}
# minutes: (low, high, basis).  MEASURED = taken from a finished box stage; ESTIMATE = derived by me from MEASURED figures (basis named); UNVERIFIED = no measured basis
EST = {
    "gp-kvl-q4": (16, 32, "ESTIMATE: 8 one-shot engine processes (4 per prompt length); MEASURED the ang gate kvw-g-q4 = 31 min for 4 starts incl. 64K prefill + needles"),
    "gp-q20ret": (6, 6, "MEASURED nbtlret2 09:14:59-09:20:55 = 5.9 min"),
    "gp-mf-b": (0.4, 0.4, "MEASURED memfix 10:32:07-10:32:28 = 21 s"),
    "gp-q20-qg": (30, 38, "ESTIMATE: MEASURED wbg-q20-qg 4 arms + fill = 6 starts 12:24-13:02 = 38 min; here 5 starts (fill, ref-a, ref-b, ecap, ecap1)"),
    "gp-q20-tg": (6, 9, "ESTIMATE: MEASURED wbg-q20-tg 4 arms = 8.9 min; here 3 arms"),
    "gp-q20-tgh": (38, 50, "ESTIMATE: MEASURED wbg-q20-tgh 4 arms = 50.5 min (13:11:51-14:02:17); here 3 arms"),
    "gp-q20park": (4, 5, "MEASURED nbtlpark 10:53:30-10:57:36 = 4.1 min"),
    "gp-mf-c": (0.4, 0.4, "MEASURED 21 s"),
    "gp-kvl-q6": (20, 40, "ESTIMATE: as kl-q4 + 3-5 min cold read of the 32.6 GB Q6 file from the HDD symlink"),
    "gp-kvg-q6": (35, 50, "ESTIMATE: MEASURED Q4 31 min scaled by file size (32.6 / 21.x GB) + HDD cold read"),
    "gp-kvl-orn": (16, 32, "ESTIMATE: as kl-q4 (Ornith Q4_K_M, 21.7 GB, HDD symlink)"),
    "gp-kvg-orn": (28, 36, "ESTIMATE: MEASURED Q4 31 min, same size class"),
    "gp-mf-d": (0.4, 0.4, "MEASURED 21 s"),
    "gp-tl-iq2-qg": (24, 30, "ESTIMATE: 4 starts (ref-a, ref-b, tail7, tail4; fixed set) x MEASURED 6 min per IQ2_XS start (dmqg); a fill start would add 6"),
}
ALLN = [l.split("|")[0] for g in "ABCD" for l in GROUPS[g]]


def arg(flag, default=None):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        return sys.argv[i + 1] if i + 1 < len(sys.argv) else default
    return default


def sname(l):
    return l.split("|")[0] if "|" in l else None


def marked(n):
    return any(os.path.exists("%s/state/%s.%s" % (D, n, m)) for m in ("done", "failed"))


def running_now():
    try:
        t = open(D + "/run.log", errors="replace").read().split("\n")[-400:]
    except OSError:
        return None
    cur = None
    for l in t:
        m = re.search(r" START (\S+)", l)
        if m:
            cur = m.group(1)
        m = re.search(r" (?:END|FAIL) (\S+)", l)
        if m and m.group(1) == cur:
            cur = None
    return cur


def lint(lines):
    bad = []
    for l in lines:
        f = l.split("|", 2)
        if len(f) != 3 or not re.match(r"^[A-Za-z0-9._-]+$", f[0]) or not re.match(r"^\d+$", f[1]) or "\r" in l or "\n" in l:
            bad.append("%s: not name|quiet|command, or CR/LF inside" % l[:60]); continue
        hit = [w for w in FORBIDDEN if w in f[2]]
        if hit:
            bad.append("%s: gate word(s) %s" % (f[0], hit))
        if ".go" in f[2] and "state/" in f[2]:
            bad.append("%s: guarded (.go) stage refused" % f[0])
    return bad


NEED = ["nb102/rd_run.sh", "nb102/rd_patch.py", "nb102/rd_proof.py", "nb102/nb_common.sh", "hl/memfix.sh", "q20/q20ret.sh", "q20/hddpark.sh",
        "q36kv/kv_gate.sh", "q36kv/q36kv_gate.py", "q36kv/q36kv_common.sh", "wbg/wbg_qg.sh", "wbg/wbg_tg.sh", "wbg/wbg_common.sh", "wbg/wbg_spec.py", "wbg/wbg_summary.py",
        "wbg/wbg-q20-spec.json", "tailgate/tl_qg.sh", "tailgate/tl_common.sh", "tailgate/tl_spec.py", "tailgate/tl_summary.py", "tailgate/tl-iq2xs-spec.json",
        "gates-iq3s/repo-history.json", "env-pos27-102.sh", "build-pos27-102/strata", "pos27wt/bench/quality/set-v2.json", "pos27wt/bench/tasks/default.json",
        "pos27wt/tools/pancake/task_gate.py", "pos27wt/bench/corpus/src"]


def main():
    dry = "--dry-run" in sys.argv
    if "--print" in sys.argv:
        for g in "ABCD":
            print("# group", g)
            for l in GROUPS[g]:
                print(l)
        return 0
    if "--verify" in sys.argv:
        miss = [f for f in NEED if not os.path.exists("%s/%s" % (D, f))]
        sym = os.path.islink(SHARD)
        print("missing:", miss or "none")
        print("Q2_0 shard is a symlink to the HDD (gp-q20ret copies it back): %s" % sym)
        bad = lint([l for g in "ABCD" for l in GROUPS[g]])
        print("lint:", bad or "all lines clean (no gate words, 3 fields, no CR/LF)")
        return 2 if (miss or bad) else 0
    gl = arg("--groups", "A,B,C" if "--all" in sys.argv else None)
    if not gl and "--undo" not in sys.argv:
        print(__doc__); return 2
    groups = [x for x in (gl or "A,B,C,D").split(",") if x]
    if [g for g in groups if g not in GROUPS]:
        print("REFUSED: unknown group in --groups %r" % gl); return 2
    groups = [g for g in "ABCD" if g in groups]
    new = [l for g in groups for l in GROUPS[g]]
    only = arg("--only")
    if only:
        w = only.split(",")
        if [n for n in w if n not in [sname(l) for l in new]]:
            print("REFUSED: --only names not in the chosen groups"); return 2
        new = [l for l in new if sname(l) in w]
    bad = lint(new)
    if bad:
        print("REFUSED:", *bad, sep="\n  "); return 2
    L = open(P).read().split("\n")
    if "\r" in "\n".join(L):
        print("REFUSED: stages.txt has CR characters (files for the box must be LF)"); return 2
    names = [sname(l) for l in L]
    wanted = [sname(l) for l in new]
    if "--undo" in sys.argv:
        keep, gone, held = [], [], []
        for l in L:
            n = sname(l)
            if n in (wanted if gl else ALLN):
                (held if marked(n) else gone).append(n)
                if marked(n):
                    keep.append(l)
            else:
                keep.append(l)
        print("undo: remove", gone, "; kept (state marker exists):", held)
        if dry or not gone:
            return 0
        bak = P + ".bak-gp-undo"
        if os.path.exists(bak):
            bak += "." + time.strftime("%H%M%S")
        shutil.copy(P, bak)
        open(P + ".tmp", "w", newline="\n").write("\n".join(keep)); os.replace(P + ".tmp", P)
        print("ok (backup %s)" % bak); return 0
    present = [n for n in wanted if n in names]
    if present and len(present) == len(wanted):
        print("already queued:", present); return 0
    if present:
        print("REFUSED: partial set already in stages.txt:", present, "(use --undo first)"); return 2
    clash = [n for n in wanted if any(os.path.exists("%s/state/%s.%s" % (D, n, m)) for m in ("done", "failed")) or os.path.exists("%s/results/%s.rc" % (D, n))]
    if clash:
        print("REFUSED: stale markers / results for new names:", clash); return 2
    ne = [i for i, l in enumerate(L) if l.strip() and not l.startswith("#")]
    last = sname(L[ne[-1]])
    exp = arg("--expect-last")
    if exp and last != exp:
        print("REFUSED: the last stage is %r, --expect-last said %r (the queue moved: re-read it)" % (last, exp)); return 2
    if not exp and not dry:
        print("REFUSED: --expect-last NAME is required for a write (the last stage now is %r)" % last); return 2
    before, after = arg("--before"), arg("--after")
    if before and after:
        print("REFUSED: --before and --after together"); return 2
    if before or after:
        a = before or after
        if a not in names:
            print("REFUSED: anchor %r is not in stages.txt" % a); return 2
        if before and marked(a):
            print("REFUSED: --before anchor %r has a .done/.failed marker" % a); return 2
        if before and running_now() == a:
            print("REFUSED: --before anchor %r is the stage running now" % a); return 2
        pos = names.index(a) + (0 if before else 1)
        where = "%s %s" % ("before" if before else "after", a)
    else:
        pos = ne[-1] + 1
        where = "after the last stage %s" % last
    miss = [f for f in NEED if not os.path.exists("%s/%s" % (D, f))]
    print("position: %s (running now: %s); the new stages go there in this order:" % (where, running_now()))
    lo = hi = 0.0
    for l in new:
        n = sname(l)
        e = EST[n]; lo += e[0]; hi += e[1]
        print("  " + l); print("      [%s-%s min; %s]" % (e[0], e[1], e[2]))
    print("total %.0f-%.0f min (%.1f-%.1f h), LABELLED ESTIMATE where not MEASURED" % (lo, hi, lo / 60, hi / 60))
    if miss:
        print("NOT INSTALLED / MISSING under %s:" % D, miss)
    if "B" in groups and os.path.isfile(SHARD) and not os.path.islink(SHARD):
        print("NOTE: the Q2_0 shard is already a real file: gp-q20ret will find nothing to copy (fine) and gp-q20park still parks it")
    if dry:
        print("dry run: nothing written"); return 0
    if miss:
        print("REFUSED: files missing (run --verify, install first)"); return 2
    bak = P + ".bak-gp"
    if os.path.exists(bak):
        bak += "." + time.strftime("%H%M%S")
    shutil.copy(P, bak)
    out = L[:pos] + new + L[pos:]
    open(P + ".tmp", "w", newline="\n").write("\n".join(out)); os.replace(P + ".tmp", P)
    print("ok: %d lines inserted %s (backup %s)" % (len(new), where, bak))
    return 0


if __name__ == "__main__":
    sys.exit(main())
