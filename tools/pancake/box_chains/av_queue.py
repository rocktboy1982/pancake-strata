#!/usr/bin/env python3
"""av_queue.py - insert the av-leads stages into the box stages.txt (runs ON THE BOX, python3, by the coordinator).  Prepared 2026-12-03, NOT RUN.

  python3 av_queue.py [--after NAME | --before NAME | --end] [--only avchunk,avppl] [--dry-run] [--undo]

Idempotent (a stage already present is not added twice), atomic (tmp file + os.replace), writes stages.txt.bak-av first.
Default position: --end.  A stage at the END delays nothing queued before it; --before NAME puts it ahead of NAME and so delays NAME and everything after it
by the stage's estimate (avchunk 85-120 min, avppl ~3 h, see the stage scripts).  --undo removes exactly these stage names (restores nothing else).
The stage lines contain none of the gate words (the waiter treats them as a foreign test): each runs `sh <script file>`.
"""
import argparse, os, sys
D = os.environ.get("AV_D", "/home/dan/clone-of-d/pancake-box/leads-test")
LINES = {
    "avchunk": "avchunk|5|sh %s/avlead/av_chunk.v1.sh" % D,
    "avppl": "avppl|5|sh %s/avlead/av_ppl.v1.sh" % D,
}

def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--after"); g.add_argument("--before"); g.add_argument("--end", action="store_true")
    ap.add_argument("--only", default=",".join(LINES))
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--undo", action="store_true")
    a = ap.parse_args(argv)
    names = [n for n in a.only.split(",") if n]
    for n in names:
        if n not in LINES:
            raise SystemExit("unknown stage " + n)
    path = D + "/stages.txt"
    src = open(path).read().split("\n")
    body = [l for l in src if l.strip() != ""]
    stage_names = [l.split("|")[0] for l in body if not l.startswith("#")]
    if a.undo:
        out = [l for l in body if l.split("|")[0] not in names or l.startswith("#")]
    else:
        new = [LINES[n] for n in names if n not in stage_names]
        if not new:
            print("already present"); return 0
        out = list(body)
        anchor = a.after or a.before
        if anchor:
            idx = [i for i, l in enumerate(out) if not l.startswith("#") and l.split("|")[0] == anchor]
            if not idx:
                raise SystemExit("no stage named " + anchor)
            at = idx[0] + (1 if a.after else 0)
            out[at:at] = new
        else:
            out += new
    print("\n".join(out[-8:]) if not (a.after or a.before) else "\n".join(out))
    if a.dry_run:
        print("(dry run: nothing written)"); return 0
    open(D + "/stages.txt.bak-av", "w").write("\n".join(src))
    open(D + "/stages.txt.tmp", "w").write("\n".join(out) + "\n")
    os.replace(D + "/stages.txt.tmp", path)
    return 0

if __name__ == "__main__":
    sys.exit(main())
