#!/usr/bin/env python3
"""install_lean2.py - installs the LEAN copies of the OLD-DESIGN screens (s1 q36, trn, kn, q36pf Ornith, Ornith ft slices; optional kvw Ornith) on the pending part of the live queue.
Runs ON the box (python3 stdlib), by the owner.  PC-written 2026-12-05, NOT RUN on the box.  Starts no engine, touches no GPU, no process, no result.  Modelled on install_speedup.py (same rules).

    python3 $D/pf/lean2/install_lean2.py --expect-last NAME --dry-run     # plan + preflight of every changed / inserted line, writes NOTHING (do this first)
    python3 $D/pf/lean2/install_lean2.py --expect-last NAME               # install: files by atomic rename, then the queue lines
    python3 $D/pf/lean2/install_lean2.py --undo                           # revert exactly what this script did
  --expect-last NAME   REQUIRED (not for --undo): the last REAL stage of stages.txt as you read it  (grep -v '^#' $D/stages.txt | tail -1 | cut -d'|' -f1); another last line = refuse, rc 2
  --tag TAG            backup suffix, default lean3 (stages.txt.bak-lean2 and *.bak-lean of install_speedup.py exist and are NEVER touched); an existing backup of this tag = refuse, rc 2
  --trn-mode block|screen1|old   nbtrnscreen: block = 'PREREAD=1 LEAN_BLOCK=4' (default: 2 starts per arm A B C D E E D C B A, in-screen floor, 10 starts), screen1 = 'PREREAD=1' (5 starts, verdict UNJUDGED / NEEDS-BLOCK on this noisy stack), old = leave the line
  --kn-mode screen1|block|old    nbkn-screen part C only (parts A parity and B microbench are never changed): screen1 default (6 starts, no floor: UNJUDGED), block = 'PREREAD=1 LEAN_BLOCK=4', old = leave the line
  --skip LIST          comma list of families to leave alone: s1 trn kn q36pf ornft
  --kvw-orn            OPT-IN: nbkvw-c-orn gets spec 1473-q36kv-conf-orn-l32 (no 100K case) and the regime floor 50 instead of 200 (see README-lean2 section 6)
  --d DIR --stages-file F --runlog F --state DIR --no-lint --free-gib N --logical-root R --map A=B     stub-test overrides (default: the box paths)

WHAT IT DOES (pending, unmarked lines only; never the running stage; never the NEXT pending stage after the running one; never a stage that already ran):
 1. NEW FILES  $D/pf/pf_seed.py, $D/pf/screen_lean.sh must be placed first (scp: README-lean2 section 8) and byte-identical to the staged copies; a q36kv spec copy is made for --kvw-orn.
 2. FILES by atomic rename after a sha256 check of the LIVE file (built-on table below; a changed live file = refuse, rc 2): s1/s1_run.sh s1/s1_spec.py s1/s1_sum.py kn/kn_run.sh kn/kn_spec.py
    trn/trn_run.sh ft/ft_run.sh pf/pf_verdict.py  from $D/pf/lean2/.  REFUSED (rc 2) while a stage of the family runs (nbs1-* / nbkn-* / nbtrn* / nbft-* / any stage that calls pf_verdict.py).
    Every changed file behaves exactly as before when PREREAD is unset (the other s1 stages use the same s1_run.sh); backup LIVE.bak-TAG, never overwritten.
 3. LINES  env prefix on nbs1-q36fl nbs1-q36res (PREREAD=1), nbtrnscreen, nbkn-screen, nbft-q36o-d1 nbft-q36o-p1 (PREREAD=1); nbq36pf27-orn: screenp -> screen_lean with the regime floor 50 (NOT 100: Ornith 64K prefill
    is 72-74 tok/s MEASURED) and PREREAD=1; INSERT pfseed-s1q36 before nbs1-q36fl and pfseed-ft-q36orn before the first Ornith stage (pf_seed.py: a floor seeded from MEASURED identical starts of the old runs, no GPU).
 4. PREFLIGHT (pf_stage over the NEW queue from the first changed line on): any FAIL in a changed / inserted line = rc 4, nothing written, files rolled back.
 5. ATOMIC write (tmp + os.replace) after re-reading stages.txt (changed in between = rc 5); every untouched line verified byte-identical afterwards (restore + rc 5 otherwise).
 --undo: removes the inserted pfseed-* lines and reverts the prefixes / edits ONLY on lines that are still pending, unmarked and not running; restores the files from LIVE.bak-TAG when the live file is still the lean2 copy.
Exit: 0 ok | 2 refused | 4 preflight FAIL | 5 stages.txt changed / verification failed.
"""
import argparse, hashlib, io, os, re, shutil, sys
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_D = "/home/dan/clone-of-d/pancake-box/leads-test"
for cand in (os.environ.get("PF_STAGE_DIR"), os.path.dirname(HERE), HERE):
    if cand and os.path.isfile(os.path.join(cand, "pf_stage.py")):
        sys.path.insert(0, cand)
        break
import pf_stage  # noqa: E402

# (live path under D, staged path under HERE, sha256 of the LIVE file the lean2 copy was built on: read from the box 2026-12-05 16:57, MEASURED, family prefixes of running stages that block the swap)
FILES = [
    ("s1/s1_run.sh", "s1/s1_run.sh", "087f0097b92023d7fc7749e3da27baebe462dc893375f9aaf6f9216c6d3f0505", ("nbs1-",)),
    ("s1/s1_spec.py", "s1/s1_spec.py", "96ff532c935de7308cbc4909d3ff3ccd810a4bfcd13e8d1a5d2f225b5a1ba3e5", ("nbs1-",)),
    ("s1/s1_sum.py", "s1/s1_sum.py", "0fa48ba837e0c31c727c809951329a11d42256865a634609c78227ace60f5b0d", ("nbs1-",)),
    ("kn/kn_run.sh", "kn/kn_run.sh", "0f7bcd2431d87c916470baac083463fcbc74f3f042e7326afafafb290129e4df", ("nbkn-",)),
    ("kn/kn_spec.py", "kn/kn_spec.py", "69a349d7109daf8bf21a70562ffbae27a18ecbc6a81ccf0ccfa1dafe0f606ba2", ("nbkn-",)),
    ("trn/trn_run.sh", "trn/trn_run.sh", "2c020cf77f354a8514349e6899c5831c1e0d73f8db8394d96f5ee3d707adeb09", ("nbtrn",)),
    ("ft/ft_run.sh", "ft/ft_run.sh", "dda38c0c0acba2fba7e9c937688159c30b42b26fdab031df52c80b2077d69c3c", ("nbft-",)),
    ("pf/pf_verdict.py", "pf/pf_verdict.py", "81fd08a7874be07b4f3c0b8a43309d707131bad4ed55c878bd796b0f872861e8", ("nbft-", "nbs1-q36", "nbtrn", "nbkn-", "nbq36pf", "nbtrio", "q4base")),
]
FILE_FAMILY = {"s1": ("s1/",), "kn": ("kn/",), "trn": ("trn/",), "ft": ("ft/",), "pf": ("pf/",)}
NEWFILES = ["pf/pf_seed.py", "pf/screen_lean.sh"]            # placed by scp before the install (new names: nothing existing is overwritten)
KVSPEC = "q36kv/specs/1473-q36kv-conf-orn-l32.json"

PFX = "PREREAD=1 "
PFX_BLK = "PREREAD=1 LEAN_BLOCK=4 "
PFX_P1 = "PREREAD=1 FT_CAP_S=5400 "          # Ornith prefill slice: ONE cold 64K read is about 15 min at 73 tok/s MEASURED, so the 45-min cap of ft_run.sh cannot hold 2 starts (90 min cap instead)
Q36PF_OLD = ". {D}/mrgwt/bench/results/2026-12-02-arch/screenp.sh && screenp q36pf-scr-orn 1470-q36pf-screen-ornith 100'"
Q36PF_NEW = ". {D}/pf/screen_lean.sh && screen_lean q36pf-scr-orn 1470-q36pf-screen-ornith 50 ft-q36orn'"
KV_OLD = " kvw-c-orn orn 1473-q36kv-conf-orn 200 5400"
KV_NEW = " kvw-c-orn orn 1473-q36kv-conf-orn-l32 50 5400"
SEED_S1 = ("pfseed-s1q36", "python3 {D}/pf/pf_seed.py add {D}/results/s1q36fl.jsonl s1-q36q4 --arms warmup,base,base-late --all-attempts --file {D}/results/noise-floor.json --note seeded-from-s1q36fl-2026-12-05-old-run-4-identical-starts")
SEED_ORN = ("pfseed-ft-q36orn", "python3 {D}/pf/pf_seed.py add {D}/results/q36pf-scr-orn.jsonl ft-q36orn --arms warmup,orn-def --include-discarded --all-attempts --file {D}/results/noise-floor.json --note seeded-from-q36pf-scr-orn-2026-12-05-4-starts-all-slow-regime")
SEED_NAMES = {SEED_S1[0], SEED_ORN[0]}
TARGETS = {"nbs1-q36fl", "nbs1-q36res", "nbtrnscreen", "nbkn-screen", "nbq36pf27-orn", "nbft-q36o-d1", "nbft-q36o-p1", "nbkvw-c-orn"}     # the only lines this script ever rewrites (--undo touches nothing else: install_speedup.py lines carry PREREAD=1 too)


def die(msg, rc=2):
    print("REFUSED: %s" % msg)
    sys.exit(rc)


def name_of(l):
    return l.split("|", 1)[0]


def is_stage(l):
    return bool(l.strip()) and not l.startswith("#")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def running_stage(runlog):
    if not os.path.exists(runlog):
        return ""
    st, last = {}, ""
    for l in open(runlog, encoding="utf-8", errors="replace"):
        m = re.match(r"^\S+ \S+ (START|END|FAIL) (\S+)", l)
        if m:
            st[m.group(2)] = m.group(1)
            if m.group(1) == "START":
                last = m.group(2)
    return last if st.get(last) == "START" else ""


def read_queue(path):
    raw = open(path, "rb").read()
    if b"\r" in raw:
        die("%s has CR characters: not touching it" % path)
    lines = raw.decode("utf-8").split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    return raw, lines


def marked(state, nm):
    return os.path.exists(os.path.join(state, nm + ".done")) or os.path.exists(os.path.join(state, nm + ".failed"))


def atomic_write(path, lines, tag):
    tmp = path + ".tmp-" + tag
    with open(tmp, "wb") as f:
        f.write(("\n".join(lines) + "\n").encode("utf-8"))
    os.replace(tmp, path)


class Abort(Exception):
    def __init__(self, rc, msg):
        self.rc, self.msg = rc, msg


def plan_rows(a, root):
    """[(stage, family, prefix, [(old, new)])] for the lines this run may rewrite."""
    rows = []
    skip = set(x for x in (a.skip or "").split(",") if x)
    if "s1" not in skip:
        rows += [("nbs1-q36fl", "s1", PFX, []), ("nbs1-q36res", "s1", PFX, [])]
    if "trn" not in skip and a.trn_mode != "old":
        rows.append(("nbtrnscreen", "trn", PFX_BLK if a.trn_mode == "block" else PFX, []))
    if "kn" not in skip and a.kn_mode != "old":
        rows.append(("nbkn-screen", "kn", PFX_BLK if a.kn_mode == "block" else PFX, []))
    if "q36pf" not in skip:
        rows.append(("nbq36pf27-orn", "q36pf", PFX, [(Q36PF_OLD.format(D=root), Q36PF_NEW.format(D=root))]))
    if "ornft" not in skip:
        rows += [("nbft-q36o-d1", "ornft", PFX, []), ("nbft-q36o-p1", "ornft", PFX_P1, [])]
    if a.kvw_orn:
        rows.append(("nbkvw-c-orn", "kvw", "", [(KV_OLD, KV_NEW)]))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expect-last")
    ap.add_argument("--tag", default="lean3")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--undo", action="store_true")
    ap.add_argument("--trn-mode", choices=["block", "screen1", "old"], default="block")
    ap.add_argument("--kn-mode", choices=["screen1", "block", "old"], default="screen1")
    ap.add_argument("--skip")
    ap.add_argument("--kvw-orn", action="store_true")
    ap.add_argument("--d")
    ap.add_argument("--stages-file")
    ap.add_argument("--runlog")
    ap.add_argument("--state")
    ap.add_argument("--no-lint", action="store_true")
    ap.add_argument("--free-gib", type=float)
    ap.add_argument("--logical-root")
    ap.add_argument("--map", action="append")
    a = ap.parse_args(argv)
    d = (a.d or os.environ.get("PF_D") or DEFAULT_D).rstrip("/")
    root = (a.logical_root or d).rstrip("/")
    st = a.stages_file or os.path.join(d, "stages.txt")
    runlog = a.runlog or os.environ.get("PF_RUNLOG") or os.path.join(d, "run.log")
    state = a.state or os.environ.get("PF_STATE") or os.path.join(d, "state")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", a.tag):
        die("--tag must match [A-Za-z0-9._-]+")
    if a.undo:
        return do_undo(a, d, root, st, runlog, state)
    if not a.expect_last:
        die("--expect-last NAME is required")
    raw, cur = read_queue(st)
    real = [l for l in cur if is_stage(l)]
    if not real or name_of(real[-1]) != a.expect_last:
        die("last stage is %s, expected %s" % (name_of(real[-1]) if real else "-", a.expect_last))
    run = running_stage(runlog)
    names = [name_of(l) for l in real]
    pend = [n for n in names if not marked(state, n)]
    nxt = next((n for n in pend if n != run), "")
    print("running stage: %s | pending: %d | next pending (never edited): %s" % (run or "-", len(pend), nxt or "-"))
    bk = st + ".bak-" + a.tag
    if os.path.exists(bk) and not a.dry_run:
        die("backup %s exists (one install per tag, never overwritten): use another --tag, or --undo" % bk)
    # ---- staged files
    for rel in [f[1] for f in FILES] + NEWFILES + ([KVSPEC] if a.kvw_orn else []):
        p = os.path.join(HERE, rel)
        if not os.path.isfile(p):
            die("staged file %s missing (scp the lean2 package first: README-lean2 section 8)" % p)
        if b"\r" in open(p, "rb").read():
            die("CR in " + p)
        if p.endswith(".py"):
            try:
                compile(open(p, encoding="utf-8").read(), p, "exec")
            except SyntaxError as e:
                die("python syntax %s:%s" % (p, e.lineno))
    for rel in NEWFILES:
        live = os.path.join(d, rel)
        if not os.path.isfile(live):
            die("%s is not placed yet: copy it from the lean2 package first (new file, nothing is overwritten): cp %s %s" % (live, os.path.join(HERE, rel), live))
        if sha(live) != sha(os.path.join(HERE, rel)):
            die("%s differs from the staged copy: refuse (re-place it)" % live)
    # ---- plan the lines
    rows = plan_rows(a, root)
    new = list(cur)
    changed, plan = [], []
    lean_fam = set()
    for stage, fam, pfx, edits in rows:
        idx = [i for i, l in enumerate(new) if is_stage(l) and name_of(l) == stage]
        if len(idx) != 1:
            plan.append((stage, "SKIP", "not exactly one line in stages.txt (%d)" % len(idx))); continue
        i = idx[0]
        sp = new[i].split("|", 2)
        if marked(state, stage):
            plan.append((stage, "SKIP", "already ran (marker): never rewritten")); continue
        if stage == run:
            plan.append((stage, "SKIP", "is the RUNNING stage")); continue
        if stage == nxt:
            plan.append((stage, "SKIP", "next pending stage: the waiter has it (install after it started)")); continue
        if len(sp) != 3:
            plan.append((stage, "SKIP", "not a name|quiet|command line")); continue
        if (pfx and "PREREAD=" in sp[2]) or any(n in sp[2] for _, n in edits):
            plan.append((stage, "SKIP", "already carries PREREAD= / the edit (installed before?)")); continue
        cmd = sp[2]
        ok = True
        for o, n in edits:
            if cmd.count(o) != 1:
                plan.append((stage, "SKIP", "edit anchor not found exactly once (the line differs from the one this package was built on)")); ok = False; break
            cmd = cmd.replace(o, n)
        if not ok:
            continue
        new[i] = "%s|%s|%s%s" % (sp[0], sp[1], pfx, cmd)
        changed.append(stage)
        lean_fam.add(fam)
        plan.append((stage, "REWRITE", ((pfx.strip() + " ") if pfx else "") + ("+ %d edit(s)" % len(edits) if edits else "")))
    seeds = []
    if "s1" in lean_fam:
        seeds.append((SEED_S1, ["nbs1-q36fl", "nbs1-q36res"]))
    if lean_fam & {"q36pf", "ornft"}:
        seeds.append((SEED_ORN, ["nbft-q36o-d1", "nbq36pf27-orn", "nbft-q36o-p1"]))
    for (nm, cmd), anchors in seeds:
        if marked(state, nm):
            die("marker clash: state/%s.done|.failed exists: the waiter would treat the inserted stage as already run (rc 4, nothing written)" % nm, 4)
        if nm in names:
            plan.append((nm, "SKIP", "already in stages.txt")); continue
        pos = [i for i, l in enumerate(new) if is_stage(l) and name_of(l) in anchors and name_of(l) in changed]
        if not pos:
            plan.append((nm, "SKIP", "no lean stage of its pack was rewritten")); continue
        i = min(pos)
        before = name_of(new[i])
        if before == nxt or before == run:
            plan.append((nm, "SKIP", "anchor %s is the next / running stage (race)" % before)); continue
        new.insert(i, "%s|1|%s" % (nm, cmd.format(D=root)))
        changed.append(nm)
        plan.append((nm, "INSERT", "before %s" % before))
    for n, act, why in plan:
        print("PLAN  %-8s %-22s %s" % (act, n, why))
    # ---- which files are needed (family of every swapped file): all files are swapped when any line changes; blocked while a stage of that family runs
    if not changed:
        die("nothing to do (every target is skipped / already installed)")
    done, newly = [], []
    try:
        swap_files(d, a, run, a.dry_run, done)
        if a.kvw_orn:
            dst = os.path.join(d, KVSPEC)
            src = os.path.join(HERE, KVSPEC)
            if os.path.exists(dst) and sha(dst) != sha(src):
                die("%s exists and differs from the staged copy: not overwritten" % dst)
            if not os.path.exists(dst):
                print("FILE  %-24s %s" % (KVSPEC, "would copy (new file)" if a.dry_run else "copied (new file)"))
                if not a.dry_run:
                    tmp = dst + ".tmp-" + a.tag
                    shutil.copyfile(src, tmp)
                    os.replace(tmp, dst)
                    newly.append(dst)
        fd_tmp = st + ".newq-" + a.tag
        with open(fd_tmp, "wb") as f:
            f.write(("\n".join(new) + "\n").encode("utf-8"))
        frm = name_of(next(l for l in new if is_stage(l) and name_of(l) in set(changed)))
        pf_args = ["--queue", "--d", d, "--stages", fd_tmp, "--from", frm]
        if a.no_lint:
            pf_args.append("--no-lint")
        if a.free_gib is not None:
            pf_args += ["--free-gib", str(a.free_gib)]
        if a.logical_root:
            pf_args += ["--logical-root", a.logical_root]
        for m in a.map or []:
            pf_args += ["--map", m]
        buf = io.StringIO()
        with redirect_stdout(buf):
            pf_stage.main(pf_args)
        os.remove(fd_tmp)
        bad, info = [], []
        for l in buf.getvalue().splitlines():
            m = re.match(r"^(FAIL|WARN|PASS|SKIP) (\S+):", l)
            if not m:
                continue
            if m.group(1) == "FAIL" and m.group(2) in set(changed):
                bad.append(l)
            elif m.group(1) in ("FAIL", "WARN") and m.group(2) not in set(changed):
                info.append(l)
            if m.group(2) in set(changed):
                print("PF    " + l[:400])
        for l in info:
            print("INFO  (not a changed line) " + l[:300])
        if bad:
            raise Abort(4, "preflight FAIL on %d changed / inserted line(s): nothing written" % len(bad))
        if a.dry_run:
            print("DRY RUN: nothing written (files are not swapped in a dry run: the preflight read the CURRENT live scripts).")
            return 0
        now = open(st, "rb").read()
        if hashlib.sha1(now).hexdigest() != hashlib.sha1(raw).hexdigest():
            raise Abort(5, "stages.txt changed while the install was prepared: nothing written")
        shutil.copyfile(st, bk)
        atomic_write(st, new, a.tag)
        chk = open(st, "rb").read().decode("utf-8").split("\n")
        chk = chk[:-1] if chk and chk[-1] == "" else chk
        orig_keep = [l for l in cur if not (is_stage(l) and name_of(l) in set(changed))]
        got_keep = [l for l in chk if not (is_stage(l) and name_of(l) in set(changed))]
        if not (orig_keep == got_keep and len(chk) == len(new)):
            shutil.copyfile(bk, st + ".tmp-restore")
            os.replace(st + ".tmp-restore", st)
            raise Abort(5, "verification failed: stages.txt restored from %s" % bk)
        print("INSTALLED: %d changed / inserted line(s); backup %s; files swapped: %d" % (len(changed), bk, len(done)))
        return 0
    except Abort as e:
        rollback(done)
        for p in newly:
            try:
                os.remove(p)
            except OSError:
                pass
        print("REFUSED (rc %d): %s" % (e.rc, e.msg))
        return e.rc
    except SystemExit:
        rollback(done)
        raise


def swap_files(d, a, run, dry, done):
    for rel, staged, want, blockers in FILES:
        hit = [p for p in blockers if run.startswith(p)]
        if hit:
            die("the running stage %s belongs to the family of %s: not swapped while it runs (re-run after it ends)" % (run, rel))
    for rel, staged, want, _ in FILES:
        dst, src = os.path.join(d, rel), os.path.join(HERE, staged)
        if not os.path.isfile(dst):
            die("live file %s missing" % dst)
        cur = sha(dst)
        if cur == sha(src):
            print("FILE  %-24s already the lean2 copy (skip)" % rel)
            continue
        if cur != want:
            die("FILE %s differs from the file the lean2 copy was built on (sha256 %s.. expected %s..): diff it, rebase the copy, update the table" % (rel, cur[:12], want[:12]))
        bk = dst + ".bak-" + a.tag
        if os.path.exists(bk):
            die("backup %s exists (never overwritten)" % bk)
        print("FILE  %-24s %s" % (rel, "would swap (backup .bak-%s)" % a.tag if dry else "swapped (backup .bak-%s)" % a.tag))
        if dry:
            continue
        shutil.copy2(dst, bk)
        tmp = dst + ".tmp-" + a.tag
        shutil.copyfile(src, tmp)
        shutil.copymode(dst, tmp)
        os.replace(tmp, dst)
        done.append((dst, bk))


def rollback(done):
    for dst, bk in done:
        shutil.copy2(bk, dst + ".tmp-rb")
        os.replace(dst + ".tmp-rb", dst)
        os.remove(bk)
        print("ROLLBACK %s" % dst)


def do_undo(a, d, root, st, runlog, state):
    raw, cur = read_queue(st)
    run = running_stage(runlog)
    out, rm, rev, kept = [], [], [], []
    edits_all = [(Q36PF_OLD.format(D=root), Q36PF_NEW.format(D=root)), (KV_OLD, KV_NEW)]
    for l in cur:
        nm = name_of(l)
        if not is_stage(l):
            out.append(l); continue
        sp = l.split("|", 2)
        editable = (not marked(state, nm)) and nm != run
        if nm in SEED_NAMES:
            if editable:
                rm.append(nm); continue
            kept.append(nm + " (ran / running: kept)")
        elif nm in TARGETS and len(sp) == 3 and (sp[2].startswith(PFX) or any(n in sp[2] for _, n in edits_all)):
            if editable:
                c = sp[2]
                for p in (PFX_P1, PFX_BLK, PFX):
                    if c.startswith(p):
                        c = c[len(p):]
                        break
                for o, n in edits_all:
                    c = c.replace(n, o)
                l = "%s|%s|%s" % (sp[0], sp[1], c); rev.append(nm)
            else:
                kept.append(nm + " (ran / running with the lean prefix: kept)")
        out.append(l)
    print("UNDO: removed %d seed stage(s) %s; reverted %d line(s) %s; kept %s" % (len(rm), rm, len(rev), rev, kept or "-"))
    if a.dry_run:
        print("DRY RUN: nothing written.")
        return 0
    atomic_write(st, out, a.tag)
    for rel, staged, want, _ in FILES:
        dst, bk = os.path.join(d, rel), os.path.join(d, rel) + ".bak-" + a.tag
        src = os.path.join(HERE, staged)
        if os.path.exists(bk) and os.path.isfile(src) and sha(dst) == sha(src) and not any(run.startswith(p) for p in _blockers(rel)):
            shutil.copy2(bk, dst + ".tmp-rb")
            os.replace(dst + ".tmp-rb", dst)
            os.remove(bk)
            print("FILE  %s restored from .bak-%s" % (rel, a.tag))
    return 0


def _blockers(rel):
    return next((b for r, _, _, b in FILES if r == rel), ())


if __name__ == "__main__":
    sys.exit(main())
