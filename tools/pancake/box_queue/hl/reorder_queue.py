#!/usr/bin/env python3
"""reorder_queue.py - regroup the PENDING lines of the box stage list by pack / engine and merge the Inkling windows.
PC-written 2026-12-05 (owner order 5). Run it ON THE BOX LATER:  python3 $D/hl/reorder_queue.py --dry-run --expect-last <last stage name>
Nothing here is run by the writer. Plain python 3.6+, standard library only, no gate words anywhere.

  --dry-run        print BEFORE / AFTER / held / ESTIMATE, write nothing
  --expect-last N  REQUIRED (except --undo): the name of the LAST stage line of stages.txt must be N (a late append by someone else = refuse, rc 2)
  --undo           restore stages.txt and stages.held.txt byte-identical from the backups named in stages.txt.reorder.json (refused when stages.txt was changed since, rc 2)
  --no-merge       reorder only, do not move the redundant Inkling unpark / park lines to stages.held.txt
  --ink-at early|late   where the ONE Inkling window goes (default early = right after nbtlpark; late = after the Qwen3.6 / Ornith group)
  --running NAME   override the running stage (default: last START without END/FAIL/'interrupted' in run.log)
  --root DIR       the box test dir (default /home/dan/clone-of-d/pancake-box/leads-test)

Rules (all checked again after the write; any failure restores at once):
  * ONLY pending lines move: a line with state/NAME.done or state/NAME.failed, the RUNNING line (last START without END/FAIL in run.log), any line with a state/NAME.go|.running marker,
    and every pending line that stands BEFORE the running line (the waiter's next picks: re-armed stages like nbmemfix-c, nbtrio-iq2xs) stay at their exact index, byte-identical.
    With no running stage the first pending line is pinned too (the waiter may be about to start it). Comments and blank lines stay where they are.
  * The moved lines are permuted among THEIR OWN slots: the file keeps its length and every finished / pinned line keeps its index.
  * Order: nbtlpark (Q2_0 window: ret once, park once) -> [Inkling window if early] -> IQ2_XS stack -> IQ3_S -> Qwen3.6 (Q4_K_XL) -> Ornith -> Qwen3.6 Q6 -> [Inkling if late] -> Qwen4 -> unknown lines (their old relative order).
    Inside a pack: SHORT FIRST (ESTIMATE midpoint, early verdicts) under hard prerequisites (EDGES below): screen before its follow-up, slices before generators / combine / profile, generated re-screens after
    their source, ONE Inkling window = bin copy, ONE unpark, all Inkling screens (short first, the inkq8 pair last), ONE park; the second unpark and the first park go to stages.held.txt (reason line each, NOTHING deleted).
  * backups: stages.txt.bak-reorder (a timestamped name when that exists already: an old backup is never overwritten), stages.held.txt.bak-reorder likewise; atomic replace (tmp + fsync + rename).
"""
import argparse, datetime, hashlib, json, os, re, sys

DEF_ROOT = "/home/dan/clone-of-d/pancake-box/leads-test"

# ---- pack / estimate table: name -> (pack, ESTIMATE minutes midpoint, source). Sources: PENDING-TABLE.md / DRYRUN-nbq.txt / flagtune/SCREEN-PLAN.md. NONE = no figure found (default 20 used for ordering only).
T = {
 "nbtlpark": ("q20", 3, "NONE"),
 "nbposinkbin": ("ink", 2, "NONE"), "nbpos-ink-unpark": ("ink", 3, "pkg"), "nbposinksmoke": ("ink", 20, "NONE"), "nbposinkscreen": ("ink", 25, "NONE"), "nbpos-ink-park": ("ink", 3, "pkg"),
 "nbink-unpark": ("ink", 3, "pkg"), "nbink-park": ("ink", 3, "pkg"),
 "nbs1-ink": ("ink", 26, "22-30"), "nbinkfast-screen": ("ink", 41, "32-50"), "nbinkfast-kl": ("ink", 10, "NONE"), "nbinkq8-screen": ("ink", 135, "120-150"), "nbinkq8-kl": ("ink", 15, "10-20"),
 "nbft-ink-p1": ("ink", 16, "plan"), "nbft-ink-d1": ("ink", 28, "plan"),
 "nbkn-screen": ("iq2", 88, "60-115"), "nbmp-minp": ("iq2", 22, "22"), "nbb4-screen": ("iq2", 38, "32-43"), "nbb4-trace": ("iq2", 6, "5-8"), "nbtrnscreen": ("iq2", 32, "21-42"),
 "nbgdn-iq2": ("iq2", 45, "40-50"), "nbcl-adapt": ("iq2", 17, "13-20"), "nbcl-hsa": ("iq2", 14, "11-17"), "nbcl-health": ("iq2", 18, "13-22"), "nbcl-pass": ("iq2", 31, "22-40"),
 "nbs1-r9": ("iq2", 22, "15-30"), "nbs1-r14": ("iq2", 30, "28-32"), "nbs1-recqsa": ("iq2", 22, "15-30"), "nbs1-record": ("iq2", 22, "15-30"), "nbs1-recscan": ("iq2", 22, "15-30"),
 "nbs1-swapclk": ("iq2", 22, "15-30"), "nbs1-combine": ("iq2", 22, "15-30"), "nbs1-ecapmr": ("iq2", 22, "15-30"), "nbs1-reccopy": ("iq2", 22, "15-30"), "nbs1-pwr": ("iq2", 32, "30-35"),
 "nbft-iq2-d1": ("iq2", 25, "plan"), "nbft-iq2-l1": ("iq2", 14, "plan"), "nbft-iq2-p1": ("iq2", 33, "plan"), "nbft-iq2-p2": ("iq2", 30, "plan"), "nbft-iq2-p3": ("iq2", 26, "plan"),
 "nbft-stackgen-iq2xs": ("iq2", 1, "GPU-free"), "nbft-stack-iq2xs": ("iq2", 40, "<=40"), "nbft-profile-iq2xs": ("iq2", 1, "GPU-free"),
 "nbgdn-iq3": ("iq3", 40, "35-45"), "nbft-iq3gen": ("iq3", 1, "GPU-free"), "nbft-iq3-w": ("iq3", 35, "<=45"),
 "nbft-stackgen-iq3s": ("iq3", 1, "GPU-free"), "nbft-stack-iq3s": ("iq3", 40, "<=40"), "nbft-profile-iq3s": ("iq3", 1, "GPU-free"),
 "nbs1-q36fl": ("q36", 22, "15-30"), "nbs1-q36res": ("q36", 22, "15-30"), "nbq36pf27-qw": ("q36", 15, "12-18"), "nbft-q36-d1": ("q36", 28, "plan"), "nbft-q36-p1": ("q36", 35, "plan"),
 "nbft-stackgen-q36q4": ("q36", 1, "GPU-free"), "nbft-stack-q36q4": ("q36", 40, "<=40"), "nbft-profile-q36q4": ("q36", 1, "GPU-free"),
 "nbq36pf27-orn": ("orn", 32, "25-40"), "nbft-q36o-d1": ("orn", 30, "<=63 total"), "nbft-q36o-p1": ("orn", 33, "<=63 total"), "nbkvw-c-orn": ("orn", 90, "cap 90"),
 "nbkvw-c-q6": ("q36q6", 90, "cap 90"),
 "nbft-q4-d1": ("q4", 30, "plan"), "nbft-q4-p1": ("q4", 35, "plan"), "nbft-q4-p2": ("q4", 26, "plan"),
}
PACK_ORDER_EARLY = ["q20", "ink", "iq2", "iq3", "q36", "orn", "q36q6", "q4"]
PACK_ORDER_LATE = ["q20", "iq2", "iq3", "q36", "orn", "q36q6", "q4", "ink"]  # owner 2026-12-05: Inkling LAST (behind ALL Qwen groups incl. Qwen4)
PACK_NAME = {"q20": "Q2_0 (shard window)", "ink": "Inkling (ONE window)", "iq2": "IQ2_XS stack", "iq3": "IQ3_S", "q36": "Qwen3.6 UD-Q4_K_XL", "orn": "Ornith Q4_K_M",
             "q36q6": "Qwen3.6 Q6_K_XL", "q4": "Qwen4", "unk": "unknown (kept in old order, last)"}
DEFAULT_EST = 20
# hard prerequisites (a -> must run after every b that is still pending). Only edges between pending movable lines count.
def edges(pending):
    E = {}
    def add(a, *bs):
        if a in pending:
            E.setdefault(a, set()).update(b for b in bs if b in pending)
    slices_iq2 = ["nbft-iq2-d1", "nbft-iq2-l1", "nbft-iq2-p1", "nbft-iq2-p2", "nbft-iq2-p3"]
    add("nbb4-trace", "nbb4-screen"); add("nbinkfast-kl", "nbinkfast-screen"); add("nbinkq8-kl", "nbinkq8-screen")
    add("nbft-iq3gen", *slices_iq2); add("nbft-iq3-w", "nbft-iq3gen")
    def screens_of(pk):   # the combine step of a pack comes after every screen of that pack (SCREEN-PLAN section 5: 'after the screens')
        return [n for n in pending if T.get(n, ("",))[0] == pk and not re.match(r"nbft-(stackgen|stack|profile)-", n)]
    add("nbft-stackgen-iq2xs", *screens_of("iq2")); add("nbft-stack-iq2xs", "nbft-stackgen-iq2xs"); add("nbft-profile-iq2xs", "nbft-stack-iq2xs")
    add("nbft-stackgen-iq3s", *screens_of("iq3")); add("nbft-stack-iq3s", "nbft-stackgen-iq3s"); add("nbft-profile-iq3s", "nbft-stack-iq3s")
    add("nbft-q36o-d1", "nbft-q36-d1"); add("nbft-q36o-p1", "nbft-q36-p1")
    add("nbft-stackgen-q36q4", *screens_of("q36")); add("nbft-stack-q36q4", "nbft-stackgen-q36q4"); add("nbft-profile-q36q4", "nbft-stack-q36q4")
    # one Inkling window: copy, then unpark, everything, park last
    ink_mid = [n for n in pending if T.get(n, ("",))[0] == "ink" and n not in ("nbposinkbin", "nbpos-ink-unpark", "nbink-unpark", "nbpos-ink-park", "nbink-park")]
    add("nbpos-ink-unpark", "nbposinkbin")
    for n in ink_mid + ["nbposinksmoke"]:
        add(n, "nbpos-ink-unpark", "nbink-unpark", "nbposinkbin")
    add("nbposinkscreen", "nbposinksmoke")
    for n in ink_mid:   # group by ENGINE FILE: the two stages on the positives Inkling binary (pr2) first, then everything on bin/ink-dev27.bin
        if n not in ("nbposinksmoke", "nbposinkscreen"):
            add(n, "nbposinksmoke", "nbposinkscreen")
    for park in ("nbink-park", "nbpos-ink-park"):
        add(park, *[n for n in ink_mid + ["nbposinkbin", "nbposinksmoke", "nbposinkscreen", "nbpos-ink-unpark", "nbink-unpark"]])
    add("nbink-park", "nbpos-ink-park")
    return E

def sh256(b):
    return hashlib.sha256(b).hexdigest()

def read_bytes(p):
    with open(p, "rb") as f:
        return f.read()

def parse(data):
    text = data.decode("utf-8")
    if "\r" in text:
        raise SystemExit("stages.txt has CR characters: refuse (LF files only)")
    lines = text.split("\n")
    trailing = lines[-1] == ""
    if trailing:
        lines = lines[:-1]
    ent = []
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not s or s.startswith("#"):
            ent.append(None); continue
        parts = ln.split("|", 2)
        ent.append(parts[0] if len(parts) >= 3 else None)
    return lines, ent, trailing

def running_stage(runlog):
    cur = None
    if not os.path.exists(runlog):
        return None
    for ln in open(runlog, errors="replace"):
        m = re.match(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d (START|END|FAIL|RUN-BEGIN)\s*(\S*)", ln)
        if m:
            k, n = m.group(1), m.group(2)
            if k == "START": cur = n
            elif k in ("END", "FAIL") and n == cur: cur = None
            elif k == "RUN-BEGIN": cur = None
            continue
        m = re.match(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d (\S+) interrupted, will retry", ln)
        if m and m.group(1) == cur: cur = None
    return cur

def classify_unknown(name, cmd):
    c = (name + " " + cmd).lower()
    if "ink" in c: return "ink"
    if "ornith" in c or "orn" in name: return "orn"
    if "q36" in c: return "q36"
    if "iq3s" in c or "iq3" in name: return "iq3"
    if "iq2" in c: return "iq2"
    if re.search(r"\bq4\b|q4-", name): return "q4"
    return "unk"

def build_plan(lines, ent, state_names, running, ink_at, merge):
    n = len(lines)
    finished = set(); pinned_marker = set()
    for nm in set(x for x in ent if x):
        if nm in state_names["done"] or nm in state_names["failed"]: finished.add(nm)
        if nm in state_names["go"]: pinned_marker.add(nm)
    run_idx = None
    if running:
        for i, nm in enumerate(ent):
            if nm == running and nm not in finished:
                run_idx = i; break
    pend_idx = [i for i, nm in enumerate(ent) if nm and nm not in finished]
    pinned = set()
    for i in pend_idx:
        nm = ent[i]
        if nm in pinned_marker: pinned.add(i)
        if run_idx is not None and (i == run_idx or i < run_idx): pinned.add(i)
    if run_idx is None and pend_idx:
        pinned.add(pend_idx[0])
    movable = [i for i in pend_idx if i not in pinned]
    names = {ent[i]: i for i in movable}
    held = {}
    if merge:
        unparks = [nm for nm in ("nbpos-ink-unpark", "nbink-unpark") if nm in names]
        parks = [nm for nm in ("nbpos-ink-park", "nbink-park") if nm in names]
        keep_u = min(unparks, key=lambda x: names[x]) if unparks else None
        keep_p = "nbink-park" if "nbink-park" in parks else (parks[-1] if parks else None)
        for u in unparks:
            if u != keep_u and len(unparks) > 1:
                held[u] = "ONE Inkling window: the unpark of %s already opens the window (same script)" % keep_u
        for p in parks:
            if p != keep_p and len(parks) > 1:
                held[p] = "ONE Inkling window: the park %s closes it after the last Inkling stage (same script)" % keep_p
    todo = [nm for nm in names if nm not in held]
    pack = {}
    for nm in todo:
        pack[nm] = T[nm][0] if nm in T else classify_unknown(nm, lines[names[nm]].split("|", 2)[2] if lines[names[nm]].count("|") >= 2 else "")
    est = {nm: (T[nm][1] if nm in T else DEFAULT_EST) for nm in todo}
    E = edges(set(todo))
    order_packs = (PACK_ORDER_EARLY if ink_at == "early" else PACK_ORDER_LATE) + ["unk"]
    out = []
    for pk in order_packs:
        rem = [nm for nm in todo if pack[nm] == pk]
        if pk == "unk":
            rem.sort(key=lambda x: names[x]); out += rem; continue
        placed = set(out)
        while rem:
            ready = [nm for nm in rem if all(d in placed for d in E.get(nm, ()))]
            if not ready:   # an edge to a later pack cannot hold here: check_edges() reports it and the run aborts
                ready = [min(rem, key=lambda x: names[x])]
            pick = min(ready, key=lambda x: (est[x], names[x]))
            out.append(pick); rem.remove(pick); placed.add(pick)
    return dict(finished=finished, pinned=pinned, run_idx=run_idx, movable=movable, names=names, held=held, order=out, pack=pack, est=est, todo=todo, E=E)

def check_edges(order, E):
    pos = {nm: i for i, nm in enumerate(order)}
    bad = []
    for a, bs in E.items():
        for b in bs:
            if a in pos and b in pos and pos[b] > pos[a]:
                bad.append((a, b))
    return bad

def transitions(seq, pack):
    t = 0; prev = None
    for nm in seq:
        pk = pack.get(nm)
        if pk is None: continue
        if prev is not None and pk != prev: t += 1
        prev = pk
    return t

def verify(old_lines, old_ent, new_lines, P, held, running):
    """None when fine, else a text: fixed lines (finished, pinned, comments, the running line) identical and in the same relative order; names preserved; prerequisites hold."""
    mov = set(P["movable"])
    fixed_old = [l for i, l in enumerate(old_lines) if i not in mov]
    new_ent = parse((chr(10).join(new_lines) + chr(10)).encode("utf-8"))[1]
    movnames = set(old_ent[i] for i in mov)
    fixed_new = [l for l, nm in zip(new_lines, new_ent) if nm not in movnames]
    if fixed_old != fixed_new: return "a fixed (finished / pinned / running / comment) line changed or moved"
    if P["run_idx"] is not None and old_lines[P["run_idx"]] not in new_lines: return "running line missing"
    if sorted(x for x in old_ent if x and x not in held) != sorted(x for x in new_ent if x): return "name set differs"
    bad = check_edges([x for x in new_ent if x], P["E"])
    if bad: return "prerequisite violated: %s" % bad
    return None

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=DEF_ROOT); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--undo", action="store_true")
    ap.add_argument("--expect-last"); ap.add_argument("--no-merge", action="store_true"); ap.add_argument("--ink-at", choices=["early", "late"], default="early")
    ap.add_argument("--running")
    a = ap.parse_args()
    R = a.root; STG = os.path.join(R, "stages.txt"); HELD = os.path.join(R, "stages.held.txt"); ST = os.path.join(R, "state"); LOGF = os.path.join(R, "run.log")
    SIDE = os.path.join(R, "stages.txt.reorder.json")
    if a.undo:
        if not os.path.exists(SIDE): print("no %s: nothing to undo" % SIDE); return 2
        s = json.load(open(SIDE))
        cur = read_bytes(STG)
        if sh256(cur) != s["after_sha"]:
            print("REFUSED: stages.txt changed since the reorder (late append / edit); restore by hand from %s if you really want that" % s["backup"]); return 2
        if a.dry_run:
            print("dry-run: would restore %s and %s" % (s["backup"], s.get("held_backup"))); return 0
        b = read_bytes(os.path.join(R, s["backup"]))
        if sh256(b) != s["before_sha"]: print("REFUSED: the backup %s is not the original any more" % s["backup"]); return 2
        tmp = STG + ".tmp-undo"; open(tmp, "wb").write(b); os.replace(tmp, STG)
        if s.get("held_backup"):
            hb = read_bytes(os.path.join(R, s["held_backup"]))
            tmp = HELD + ".tmp-undo"; open(tmp, "wb").write(hb); os.replace(tmp, HELD)
        os.replace(SIDE, SIDE + ".undone-" + datetime.datetime.now().strftime("%H%M%S"))
        print("undone: stages.txt (and stages.held.txt) byte-identical to before"); return 0
    if not a.expect_last:
        print("--expect-last NAME is REQUIRED (the last line of stages.txt: tail -n 1 stages.txt | cut -d'|' -f1)"); return 2
    data = read_bytes(STG)
    lines, ent, trailing = parse(data)
    last = [x for x in ent if x][-1] if any(ent) else None
    if last != a.expect_last:
        print("REFUSED: last stage is %r, --expect-last said %r (someone appended meanwhile?)" % (last, a.expect_last)); return 2
    dups = [x for x in set(e for e in ent if e) if sum(1 for e in ent if e == x) > 1]
    if dups: print("REFUSED: duplicate stage names in stages.txt: %s" % dups); return 2
    state_names = {"done": set(), "failed": set(), "go": set()}
    if os.path.isdir(ST):
        for f in os.listdir(ST):
            if f.endswith(".done"): state_names["done"].add(f[:-5])
            elif f.endswith(".failed"): state_names["failed"].add(f[:-7])
            elif f.endswith(".go") or f.endswith(".running"): state_names["go"].add(f.rsplit(".", 1)[0])
    running = a.running or running_stage(LOGF)
    P = build_plan(lines, ent, state_names, running, a.ink_at, not a.no_merge)
    names, order, held = P["names"], P["order"], P["held"]
    bad = check_edges(order, P["E"])
    if bad:
        print("ABORT: prerequisite violated inside the plan: %s" % bad); return 3
    # the movable slots receive the new order; the slots of lines that leave for stages.held.txt are dropped from the end of the slot list
    new_lines = list(lines)
    free = sorted(P["movable"])
    keep_slots = free[:len(order)]
    removed_slots = set(free[len(order):])
    for slot, nm in zip(keep_slots, order):
        new_lines[slot] = lines[names[nm]]
    new_lines = [l for i, l in enumerate(new_lines) if i not in removed_slots]
    # ---------- report
    def lab(nm): return "%s [%s, %s min%s]" % (nm, P["pack"].get(nm, "held"), P["est"].get(nm, "-"), "" if nm in T else " NO-FIGURE")
    before = [ent[i] for i in P["movable"]]
    print("root %s   running: %s   movable pending lines: %d   pinned pending (not moved): %s" % (R, running, len(names), [ent[i] for i in sorted(P["pinned"])]))
    print("\nBEFORE (movable pending lines, file order):")
    for k, nm in enumerate(before, 1): print("  %3d  %s%s" % (k, lab(nm), "   -> HELD" if nm in held else ""))
    print("\nAFTER:")
    prevpk = None
    for k, nm in enumerate(order, 1):
        pk = P["pack"][nm]
        if pk != prevpk: print("   --- %s" % PACK_NAME[pk]); prevpk = pk
        print("  %3d  %s" % (k, lab(nm)))
    if held:
        print("\nHELD (moved to stages.held.txt, not deleted):")
        for nm, why in held.items(): print("  %s : %s" % (nm, why))
    tb = transitions([nm for nm in before if nm not in held], P["pack"]); ta = transitions(order, P["pack"])
    saved_runs = sum(T[nm][1] if nm in T else DEFAULT_EST for nm in held)
    print("\nPack switches (consecutive stages with different pack): BEFORE %d, AFTER %d  (MEASURED from the lists)" % (tb, ta))
    print("ESTIMATE of minutes saved: %d min of removed stage runs (held: %s; package figures) + %d fewer pack switches x 0.5-2 min cold-cache cost each = %.0f-%.0f min (UNVERIFIED: no cold-vs-warm first-start measurement exists) -> total about %.0f-%.0f min"
          % (saved_runs, ", ".join(held) or "none", max(tb - ta, 0), 0.5 * max(tb - ta, 0), 2.0 * max(tb - ta, 0), saved_runs + 0.5 * max(tb - ta, 0), saved_runs + 2.0 * max(tb - ta, 0)))
    print("ESTIMATE of the movable queue: %d min (%.1f h) before and after (reordering does not change the sum; only removed runs and cache effects do)" % (sum(P["est"].values()), sum(P["est"].values()) / 60.0))
    nof = [nm for nm in order if nm not in T]
    if nof: print("lines without a table entry (kept last, old order, default %d min): %s" % (DEFAULT_EST, nof))
    # ---------- verify the plan before touching anything
    chk = verify(lines, ent, new_lines, P, held, running)
    if chk: print("ABORT: plan check failed: %s" % chk); return 3
    if a.dry_run:
        print("\ndry-run: nothing written"); return 0
    # ---------- write
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    bk = "stages.txt.bak-reorder"
    if os.path.exists(os.path.join(R, bk)): bk = "stages.txt.bak-reorder-" + stamp
    hbk = None
    if held:
        hbk = "stages.held.txt.bak-reorder"
        if os.path.exists(os.path.join(R, hbk)): hbk = "stages.held.txt.bak-reorder-" + stamp
    again = read_bytes(STG)
    if again != data:
        print("REFUSED: stages.txt changed while this ran (re-run)"); return 2
    open(os.path.join(R, bk), "wb").write(data)
    held_before = read_bytes(HELD) if os.path.exists(HELD) else b""
    if hbk: open(os.path.join(R, hbk), "wb").write(held_before)
    text = "\n".join(new_lines) + ("\n" if trailing else "")
    tmp = STG + ".tmp-reorder"
    with open(tmp, "wb") as f:
        f.write(text.encode("utf-8")); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, STG)
    if held:
        add = "".join("# held by reorder_queue.py %s: %s\n%s\n" % (stamp, why, lines[names[nm]]) for nm, why in held.items())
        ht = held_before + (b"" if held_before.endswith(b"\n") or not held_before else b"\n") + add.encode("utf-8")
        tmp = HELD + ".tmp-reorder"
        with open(tmp, "wb") as f:
            f.write(ht); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, HELD)
    # ---------- verify after the write, restore on any failure
    l2, e2, _ = parse(read_bytes(STG))
    chk = verify(lines, ent, l2, P, held, running)
    if chk:
        open(STG + ".tmp-restore", "wb").write(data); os.replace(STG + ".tmp-restore", STG)
        if hbk: open(HELD + ".tmp-restore", "wb").write(held_before); os.replace(HELD + ".tmp-restore", HELD)
        print("VERIFY FAILED (%s): restored from the backups" % chk); return 3
    json.dump({"stamp": stamp, "backup": bk, "held_backup": hbk, "before_sha": sh256(data), "after_sha": sh256(read_bytes(STG)), "held": list(held)}, open(SIDE, "w"))
    print("\nwritten: stages.txt (backup %s)%s; undo: python3 %s --undo" % (bk, ("; held file backup " + hbk) if hbk else "", sys.argv[0]))
    return 0

if __name__ == "__main__":
    sys.exit(main())
