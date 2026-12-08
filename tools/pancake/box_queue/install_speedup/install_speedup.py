#!/usr/bin/env python3
"""install_speedup.py - installs the LEAN-SCREEN speed-up on the pending part of the live queue.  Runs ON the box (python3 stdlib), by the owner.  PC-written 2026-12-05, NOT RUN on the box.
Starts no engine, touches no GPU, no process, no result.  Edits: stages.txt (atomic), and (step 1) three script files by atomic rename (never edited in place: a running sh keeps its old inode).

    python3 $D/pf/install_speedup.py --expect-last NAME --dry-run            # plan + preflight of every changed / inserted line, writes NOTHING (do this first)
    python3 $D/pf/install_speedup.py --expect-last NAME                      # install: lean files, then the queue lines
    python3 $D/pf/install_speedup.py --undo                                   # revert exactly what this script did (see below)
  --expect-last NAME   REQUIRED: the last REAL stage of stages.txt as you read it (another last line = refuse, rc 2)
  --tag TAG            backup suffix (default lean2: stages.txt.bak-lean ALREADY EXISTS on the box from an earlier job and is never overwritten); an existing backup = refuse (rc 2)
  --with-ornith        also lean-ify nbft-q36o-d1 / nbft-q36o-p1 and add the Ornith noise stage (default: the four packs IQ2_XS, IQ3_S, Qwen3.6 Q4, Qwen4)
  --flash-keep-old     leave the three Flash-Next (block mode) stages untouched and skip their noise stages (block costs more minutes than the old design)
  --all-lean           also swap nb_trio.sh / q4_spec.py / q4_base.sh (their stages already ran: nothing in the queue uses them: default OFF, they stay staged in $D/pf/lean/)
  --d DIR --stages-file F --runlog F --state DIR   overrides for the stub tests (default: the box paths)

WHAT IT DOES (pending, unmarked lines only; never the running stage; never the NEXT pending stage after the running one (the waiter has read / is gating it); never a stage that already ran):
 1. FILES: $D/pf/lean/{ft_plan.py,ft_run.sh,nb_trio_sum.py} replace $D/ft/ft_plan.py, $D/ft/ft_run.sh, $D/nb102/nb_trio_sum.py when (a) the live file is byte-identical to the file the lean copy was built on
    (sha256 table below: a changed live file = refuse, re-diff first), (b) the running stage is not an nbft-* stage, (c) the lean file compiles (py) / passes sh -n.  Backup LIVE.bak-lean (never overwritten).
    With PREREAD unset the lean files behave exactly as the old ones (tests prove json-equality of the generated specs); the verdict-label fix of nb_trio_sum.py is the only always-on change besides the ft_run.sh --outlier fix that is already live.
 2. REWRITE (env prefix, same name, same position):  group SCREEN1 (quiet Qwen packs, floor 0.1-2.1%)  'PREREAD=1 '   group BLOCK (noisy Flash-Next packs)  'PREREAD=1 LEAN_BLOCK=4 FT_CAP_S=4200 '
 3. INSERT the noise-floor stages pfnoise-ft-PACK BEFORE the first lean stage of each pack.
 4. PREFLIGHT (pf_stage over the NEW queue, from the first changed line on): any FAIL in a changed / inserted line = rc 4, nothing written, files rolled back.  FAIL elsewhere in the tail is printed as INFO (not ours).
 5. ATOMIC write (tmp + os.replace) after re-reading stages.txt (changed in between = rc 5, nothing written); every line that is not rewritten is verified byte-identical afterwards (restore + rc 5 otherwise).
 --undo: removes the inserted pfnoise-* lines and strips the prefixes, ONLY on lines that are still pending, unmarked and not running (lines added by others since stay), restores the three files from LIVE.bak-lean
    when the live file is still the lean copy.  A line that already ran with the lean prefix is left as it is (its result exists) and reported.
Exit: 0 ok | 2 refused (usage, last line, backup, nothing to do, files differ, running stage) | 4 preflight FAIL | 5 stages.txt changed / verification failed.
"""
import argparse, hashlib, io, os, re, shutil, sys
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pf_stage

DEFAULT_D = "/home/dan/clone-of-d/pancake-box/leads-test"

# (live path under D, staged copy under D/pf/lean, sha256 of the LIVE file the lean copy was built on: read from the box 2026-12-05 16:23, MEASURED)
LEAN = [
    ("ft/ft_run.sh", "ft_run.sh", "40209425e2b851c3ab5c61013c21ec44daafcc766870ac186f4c138df2215ab4", True),
    ("ft/ft_plan.py", "ft_plan.py", "31077558ab342407c40a28334ced18616a81abcd7da192144d4d1bc68ea2a1cd", True),
    ("nb102/nb_trio_sum.py", "nb_trio_sum.py", "7e2f1cfce76c6fc41abafc92c8358a9fc3b97c6d98bf2af422a0dd43a7d9f0ab", True),
    ("nb102/nb_trio.sh", "nb_trio.sh", "8ccfb1bf72fd572e99ecc05b2714546f851a3d841d2f098a7e2693277c20d2a3", False),
    ("q4/q4_spec.py", "q4_spec.py", "90b94c079a1cd5a614256b4ad303a694b9ae3b634c04bd1786466da5cfd30b4c", False),
    ("q4/q4_base.sh", "q4_base.sh", "1383d0bab19264ced24b02cbe2d46f5ff70b5aad95c2fb0cb5923f32bfb29d34", False),
]
PF_TOOLS = ["pf_stage.py", "pf_stage.sh", "pf_harness_args.py", "qinstall.py", "pf_lean.py", "pf_preread.sh", "pf_noise.sh", "pf_noise.py", "pf_verdict.py"]

PFX_S1 = "PREREAD=1 "                                   # screen1: 1 start per arm, no warmup, no late arm; verdict vs stored floor (quiet packs)
PFX_BLK = "PREREAD=1 LEAN_BLOCK=4 FT_CAP_S=4200 "        # block: confirm tier, K=4 passes, 2 starts per arm A B B A; cap 70 min instead of 45 (2(N+1) starts: N<=3 fits 45 min, N=4 does not)
REWRITE = [  # (stage, prefix, pack)
    ("nbft-stack-iq2xs", PFX_BLK, "ft-iq2xs"),
    ("nbft-iq3-w", PFX_BLK, "ft-iq3s"),
    ("nbft-stack-iq3s", PFX_BLK, "ft-iq3s"),
    ("nbft-q36-d1", PFX_S1, "ft-q36q4"),
    ("nbft-q36-p1", PFX_S1, "ft-q36q4"),
    ("nbft-stack-q36q4", PFX_S1, "ft-q36q4"),
    ("nbft-q4-p2", PFX_S1, "ft-q4"),
    ("nbft-q4-d1", PFX_S1, "ft-q4"),
    ("nbft-q4-p1", PFX_S1, "ft-q4"),
]
REWRITE_ORN = [("nbft-q36o-d1", PFX_S1, "ft-q36orn"), ("nbft-q36o-p1", PFX_S1, "ft-q36orn")]
# noise-floor stages: (pack, slice whose --check writes the screen's own spec, insert BEFORE this stage)
NOISE = [("ft-iq2xs", "iq2-l1", "nbft-stack-iq2xs"), ("ft-iq3s", "iq3-w", "nbft-iq3-w"), ("ft-q36q4", "q36-d1", "nbft-q36-d1"), ("ft-q4", "q4-p2", "nbft-q4-p2")]
SPEC_EXISTS = {"iq2-l1"}          # results/ft-spec/ft-iq2-l1.json read on the box 2026-12-05 (also d1, p2)
NOISE_ORN = [("ft-q36orn", "q36o-d1", "nbft-q36o-d1")]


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


def noise_line(d, pack, sl):
    nm = "pfnoise-" + pack
    pn = "sh %s/pf/pf_noise.sh %s %s/results/ft-spec/ft-%s.json" % (d, pack, d, sl)
    if sl in SPEC_EXISTS:          # that spec already sits on the box (the slice ran): no --check needed (and ft_run.sh --check would refuse: its jsonl exists)
        cmd = pn
    else:                          # the spec is made by the slice's own --check (guards + spec + lint, starts nothing)
        cmd = "sh %s/ft/ft_run.sh %s --check > /dev/null 2>&1 && %s" % (d, sl, pn)
    return "%s|5|%s" % (nm, cmd)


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


def swap_files(d, a, run, dry, done):
    """Step 1.  Appends (dst, backup) of every swapped file to DONE as it goes (for rollback)."""
    leandir = os.path.join(HERE, "lean")
    if run.startswith("nbft-"):
        die("the running stage %s is an ft stage: the ft scripts are not swapped while one runs (re-run after it ends)" % run)
    for rel, staged, want, default_on in LEAN:
        if not default_on and not a.all_lean:
            continue
        dst, src = os.path.join(d, rel), os.path.join(leandir, staged)
        if not os.path.isfile(src):
            die("lean copy %s missing (scp it first: see the placement list)" % src)
        if b"\r" in open(src, "rb").read():
            die("CR in " + src)
        if src.endswith(".py"):
            try:
                compile(open(src, encoding="utf-8").read(), src, "exec")
            except SyntaxError as e:
                die("python syntax %s:%s" % (src, e.lineno))
        if not os.path.isfile(dst):
            die("live file %s missing" % dst)
        cur = sha(dst)
        if cur == sha(src):
            print("FILE  %-24s already the lean copy (skip)" % rel)
            continue
        if cur != want:
            die("FILE %s differs from the file the lean copy was built on (sha256 %s.. expected %s..): diff it, rebase the lean copy, update the table" % (rel, cur[:12], want[:12]))
        bk = dst + ".bak-lean"
        if os.path.exists(bk):
            die("backup %s exists (never overwritten)" % bk)
        print("FILE  %-24s %s" % (rel, "would swap (backup .bak-lean)" if dry else "swapped (backup .bak-lean)"))
        if dry:
            continue
        shutil.copy2(dst, bk)
        tmp = dst + ".tmp-lean"
        shutil.copyfile(src, tmp)
        shutil.copymode(dst, tmp)
        os.replace(tmp, dst)
        done.append((dst, bk))
    return done


def rollback(done):
    for dst, bk in done:
        shutil.copy2(bk, dst + ".tmp-rb")
        os.replace(dst + ".tmp-rb", dst)
        os.remove(bk)
        print("ROLLBACK %s" % dst)


def do_undo(a, d, st, runlog, state):
    raw, cur = read_queue(st)
    run = running_stage(runlog)
    pend = [name_of(l) for l in cur if is_stage(l) and not marked(state, name_of(l))]
    out, rm, rev, kept = [], [], [], []
    allpfx = (PFX_BLK, PFX_S1)
    noise_names = {"pfnoise-" + p for p, _, _ in NOISE + NOISE_ORN}
    for l in cur:
        nm = name_of(l)
        if not is_stage(l):
            out.append(l); continue
        sp = l.split("|", 2)
        editable = (not marked(state, nm)) and nm != run
        if nm in noise_names:
            if editable:
                rm.append(nm); continue
            kept.append(nm + " (ran / running: kept)")
        elif len(sp) == 3 and sp[2].startswith(allpfx):
            if editable:
                p = next(x for x in allpfx if sp[2].startswith(x))
                l = "%s|%s|%s" % (sp[0], sp[1], sp[2][len(p):]); rev.append(nm)
            else:
                kept.append(nm + " (ran / running with the lean prefix: kept)")
        out.append(l)
    print("UNDO: removed %d noise stage(s) %s; reverted %d prefix(es) %s; kept %s" % (len(rm), rm, len(rev), rev, kept or "-"))
    if a.dry_run:
        print("DRY RUN: nothing written.")
        return 0
    atomic_write(st, out, a.tag)
    for rel, staged, want, _ in LEAN:
        dst, bk = os.path.join(d, rel), os.path.join(d, rel) + ".bak-lean"
        src = os.path.join(HERE, "lean", staged)
        if os.path.exists(bk) and os.path.isfile(src) and sha(dst) == sha(src) and not run.startswith("nbft-"):
            shutil.copy2(bk, dst + ".tmp-rb"); os.replace(dst + ".tmp-rb", dst); os.remove(bk)
            print("FILE  %s restored from .bak-lean" % rel)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expect-last")
    ap.add_argument("--tag", default="lean2")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--undo", action="store_true")
    ap.add_argument("--with-ornith", action="store_true")
    ap.add_argument("--all-lean", action="store_true")
    ap.add_argument("--flash-keep-old", action="store_true", help="leave the three Flash-Next stages (nbft-stack-iq2xs, nbft-iq3-w, nbft-stack-iq3s) as they are (block mode costs MORE minutes: ESTIMATE +9..+25 min each) and skip their noise stages")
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
    st = a.stages_file or os.path.join(d, "stages.txt")
    runlog = a.runlog or os.environ.get("PF_RUNLOG") or os.path.join(d, "run.log")
    state = a.state or os.environ.get("PF_STATE") or os.path.join(d, "state")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", a.tag):
        die("--tag must match [A-Za-z0-9._-]+")
    if a.undo:
        return do_undo(a, d, st, runlog, state)
    if not a.expect_last:
        die("--expect-last NAME is required")
    missing = [f for f in PF_TOOLS if not os.path.isfile(os.path.join(HERE, f))]
    if missing:
        die("pf tools missing in %s: %s" % (HERE, ", ".join(missing)))
    raw, cur = read_queue(st)
    real = [l for l in cur if is_stage(l)]
    if not real or name_of(real[-1]) != a.expect_last:
        die("last stage is %s, expected %s" % (name_of(real[-1]) if real else "-", a.expect_last))
    run = running_stage(runlog)
    names = [name_of(l) for l in real]
    pend = [n for n in names if not marked(state, n)]
    # the NEXT pending stage after the running one: the waiter has read it / is gating on it
    nxt = next((n for n in pend if n != run), "")
    print("running stage: %s | pending: %d | next pending (never edited): %s" % (run or "-", len(pend), nxt or "-"))
    bk = st + ".bak-" + a.tag
    if os.path.exists(bk) and not a.dry_run:
        die("backup %s exists (one install per tag, never overwritten): use another --tag, or --undo" % bk)
    rewrites = REWRITE + (REWRITE_ORN if a.with_ornith else [])
    noises = NOISE + (NOISE_ORN if a.with_ornith else [])
    if a.flash_keep_old:
        rewrites = [r for r in rewrites if r[1] != PFX_BLK]
        noises = [n for n in noises if n[0] not in ("ft-iq2xs", "ft-iq3s")]
    # ---- plan
    new = list(cur)
    changed = []
    plan = []
    for stage, pfx, pack in rewrites:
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
        if len(sp) != 3 or "PREREAD=" in sp[2]:
            plan.append((stage, "SKIP", "already carries PREREAD= (installed before?)")); continue
        new[i] = "%s|%s|%s%s" % (sp[0], sp[1], pfx, sp[2])
        changed.append(stage)
        plan.append((stage, "REWRITE", pfx.strip()))
    lean_stages = {s for s in changed}
    for pack, sl, before in noises:
        nm = "pfnoise-" + pack
        if marked(state, nm):
            die("marker clash: state/%s.done|.failed exists: the waiter would treat the inserted stage as already run (rc 4, nothing written)" % nm, 4)
        if nm in names:
            plan.append((nm, "SKIP", "already in stages.txt")); continue
        if not any(p == pack and s in lean_stages for s, _, p in rewrites):
            plan.append((nm, "SKIP", "no lean stage of pack %s was rewritten: no noise stage needed" % pack)); continue
        tgt = [i for i, l in enumerate(new) if is_stage(l) and name_of(l) == before]
        if len(tgt) != 1 or marked(state, before) or before == run:
            plan.append((nm, "SKIP", "anchor %s missing / marked / running" % before)); continue
        # the first lean stage of the pack may have been skipped (next pending etc.): anchor must still be pending and not the next pending stage
        if before == nxt:
            plan.append((nm, "SKIP", "anchor %s is the next pending stage (race)" % before)); continue
        new.insert(tgt[0], noise_line((a.logical_root or d).rstrip("/"), pack, sl))
        changed.append(nm)
        plan.append((nm, "INSERT", "before %s" % before))
    for n, act, why in plan:
        print("PLAN  %-8s %-22s %s" % (act, n, why))
    if not changed:
        die("nothing to do (every target is skipped / already installed)")
    # ---- step 1: files
    done = []
    try:
        swapped = swap_files(d, a, run, a.dry_run, done)
        # ---- step 2: preflight of the NEW queue (pending tail), changed lines decide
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
            (bad if (m.group(1) == "FAIL" and m.group(2) in set(changed)) else info if m.group(1) in ("FAIL", "WARN") else []).append(l)
            if m.group(2) in set(changed):
                print("PF    " + l[:400])
        for l in info:
            print("INFO  (not a changed line) " + l[:300])
        if bad:
            raise SystemExit_(4, "preflight FAIL on %d changed / inserted line(s): nothing written" % len(bad))
        if a.dry_run:
            print("DRY RUN: nothing written (files not swapped in dry-run: lean-dependent checks run against the CURRENT live scripts).")
            return 0
        # ---- step 3: atomic write
        now = open(st, "rb").read()
        if hashlib.sha1(now).hexdigest() != hashlib.sha1(raw).hexdigest():
            raise SystemExit_(5, "stages.txt changed while the install was prepared: nothing written")
        shutil.copyfile(st, bk)
        atomic_write(st, new, a.tag)
        chk = open(st, "rb").read().decode("utf-8").split("\n")
        chk = chk[:-1] if chk and chk[-1] == "" else chk
        orig_keep = [l for l in cur if not (is_stage(l) and name_of(l) in set(changed))]
        got_keep = [l for l in chk if not (is_stage(l) and name_of(l) in set(changed))]
        ok = orig_keep == got_keep and len(chk) == len(new)
        if not ok:
            shutil.copyfile(bk, st + ".tmp-restore")
            os.replace(st + ".tmp-restore", st)
            raise SystemExit_(5, "verification failed: stages.txt restored from %s" % bk)
        print("INSTALLED: %d changed / inserted line(s); backup %s; files swapped: %d" % (len(changed), bk, len(done)))
        return 0
    except SystemExit_ as e:
        rollback(done)
        print("REFUSED (rc %d): %s" % (e.rc, e.msg))
        return e.rc
    except SystemExit:
        rollback(done)
        raise


class SystemExit_(Exception):
    def __init__(self, rc, msg):
        self.rc, self.msg = rc, msg


if __name__ == "__main__":
    sys.exit(main())
