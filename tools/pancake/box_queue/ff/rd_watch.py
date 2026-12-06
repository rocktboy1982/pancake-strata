#!/usr/bin/env python3
"""rd_watch.py - FAIL-FAST PROOF WATCHDOG for rd_run.sh (nb102).  PC-written 2026-12-05, python3 stdlib only, NOT RUN on the box.

WHY.  rd_run.sh proves at the END of a stage (rd_proof.py + RT_PROOF) that the engine ran on ROCm 10.2.  A stage that ran on the 10.0 libs or on a stale 100401 hipBLASLt table
was therefore voided only after its whole run (MEASURED run.log 2026-12-05: 5 stages, 161 min).  The evidence is visible within the first minute of the first engine start.

WHAT IT CHECKS (exactly the checks of rd_proof.py + RT_PROOF, nothing stricter; the end-of-stage proof stays as the safety net):
  L1  engine log line  'hipBLASLt tuning enabled (N rows, ARCH, version V)'   with V != --runtime-version   -> BAD (the engine ran on another ROCm runtime)
  L2  engine log line  'hipBLASLt version mismatch: file=F runtime=V'          (any)                        -> BAD (stale table: hipBLASEx fallback, or wrong runtime)
  L3  engine log line  'engine started: EXE'  with EXE not in --expect (when --expect is given)              -> BAD (another build's binary)
  M1  /proc/PID/maps of a process of THIS stage whose exe is under BUILD-ROOT/build-* or BUILD-ROOT/bin/: a HIP / hipBLASLt / hipBLAS / HSA / rocBLAS / comgr
      shared object whose path does not start with --lib-root (default /opt/rocm/core-10.2/)                  -> BAD
  E1  a process of THIS stage whose exe is under BUILD-ROOT/build-* and not in --expect                       -> BAD  (rd_proof 'proc_other')
Nothing else is a verdict.  No engine yet = wait (no log lines, no engine process: nothing to judge).  A table-less arm (STRATA_HIPBLASLT_TABLE=off) prints none of L1/L2: no verdict.
WHICH FILES.  Logs: every *.log / *.stdout / *.txt / *engine* file below --results (depth <= 3, skipping rd-old and *.void-*) that is newer than the --since marker, PLUS every file an engine
process of the stage holds open (fd links).  A file that already existed at the first poll is read only from its size at that moment (an appended old log cannot raise an old verdict);
a file created later is read from byte 0; only COMPLETE lines (ending in newline) are judged; a truncated file restarts at 0.
WHICH PROCESSES ('THIS stage' = the family): the descendants of --root-pid plus every process whose environ carries RD_WATCH_TOKEN=<--token> (inherited by orphans) -> M1 / E1 judge only these.
CONFIRM.  A first BAD is re-checked after --confirm-s (default 3 s) and fires only if the same evidence still stands (line still in the file / lib still mapped by the same pid+starttime).
FIRE.  marker file (--marker), then TERM the family children first by exact pid (depth order, never pkill -f, never a pattern), --kill-wait s later KILL the survivors, report what is left.
  Exit code 7 (rd_run turns it into rc 7 = the void code the waiter already knows).  --dry: log the evidence + write MARKER.would-fire, kill nothing, exit 0.
STOP.  The watcher ends by itself when --root-pid is gone, or when --stop-file appears.

Modes:
  rd_watch.py watch  --results R --since MARKER --root-pid PID --token T --marker FILE [--expect EXE ...] [--build-root D] [--runtime-version 100500] [--period 20] [--dry] ...
  rd_watch.py kill   --root-pid PID --token T [--protect PID ...]        kill the whole family now (children first): used by rd_run's TERM/INT trap (orphans of a stopped stage)
  rd_watch.py replay DIR [DIR ...] [--stage-start 'YYYY-MM-DD HH:MM:SS' --stage-end '...'] [--period 20 --load-s 45]   replay the log checks over finished engine logs (read only)
Exit: watch 0 normal end / 7 fired;  kill 0;  replay 0.
"""
import argparse
import os
import re
import signal
import sys
import time
import datetime

TBL = re.compile(r"hipBLASLt tuning enabled \((\d+) rows, (\S+), version (\d+)\)")
MIS = re.compile(r"hipBLASLt version mismatch: file=(\d+) runtime=(\d+)")
STARTED = re.compile(r"engine started: (\S+)")
LIBRE = re.compile(rb"/[^ \n]*lib(?:amdhip64|hipblaslt|hipblas|hsa-runtime64|rocblas|amd_comgr)[^ /\n]*\.so[^ \n]*")
LOGNAME = re.compile(r"\.(log|stdout|txt|out)$|engine")
MAXLOG = 400 * 1024 * 1024
TOKVAR = b"RD_WATCH_TOKEN="


# ----------------------------------------------------------------------------- process table (real /proc or a fake in the tests)
class RealProc:
    def __init__(self, root="/proc"):
        self.root = root

    def pids(self):
        try:
            return sorted(int(x) for x in os.listdir(self.root) if x.isdigit())
        except OSError:
            return []

    def exe(self, pid):
        try:
            e = os.readlink("%s/%d/exe" % (self.root, pid))
        except OSError:
            return None
        return e[:-10] if e.endswith(" (deleted)") else e

    def stat(self, pid):
        """(ppid, starttime, state) or None"""
        try:
            s = open("%s/%d/stat" % (self.root, pid), "rb").read().decode("utf-8", "replace")
        except OSError:
            return None
        i = s.rfind(")")
        if i < 0:
            return None
        f = s[i + 2:].split()
        try:
            return int(f[1]), int(f[19]), f[0]
        except (IndexError, ValueError):
            return None

    def libs(self, pid):
        try:
            b = open("%s/%d/maps" % (self.root, pid), "rb").read()
        except OSError:
            return []
        return sorted(set(m.decode("utf-8", "replace") for m in LIBRE.findall(b)))

    def has_token(self, pid, token):
        if not token:
            return False
        try:
            b = open("%s/%d/environ" % (self.root, pid), "rb").read()
        except OSError:
            return False
        want = TOKVAR + token.encode()
        return any(x == want for x in b.split(b"\0"))

    def fds(self, pid):
        out = []
        d = "%s/%d/fd" % (self.root, pid)
        try:
            names = os.listdir(d)
        except OSError:
            return out
        for n in names:
            try:
                out.append(os.readlink(d + "/" + n))
            except OSError:
                pass
        return out


class RealKiller:
    def __init__(self, proc):
        self.proc = proc

    def term(self, pid):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass

    def kill(self, pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except (OSError, AttributeError):
            pass

    def alive(self, pid, starttime=None):
        st = self.proc.stat(pid)
        if not st or st[2] == "Z":
            return False
        return starttime is None or st[1] == starttime


# ----------------------------------------------------------------------------- the checks on one log line
def judge_line(line, runtime_version, expect):
    """-> (code, text) or None.  Same verdicts as rd_proof.py."""
    if runtime_version and "hipBLASLt" in line:
        m = TBL.search(line)
        if m and int(m.group(3)) != runtime_version:
            return "L1", "table line says runtime version %s, expected %d (a %s runtime: the arm ran on another ROCm): %s" % (m.group(3), runtime_version, "10.0" if m.group(3) == "100401" else "foreign", line.strip()[:160])
        m = MIS.search(line)
        if m:
            fv, rv = int(m.group(1)), int(m.group(2))
            why = "stale table key %d offered to runtime %d (hipBLASEx fallback)" % (fv, rv) if rv == runtime_version else "wrong runtime %d (file %d)" % (rv, fv)
            return "L2", "%s: %s" % (why, line.strip()[:160])
    if expect and "engine started:" in line:
        m = STARTED.search(line)
        if m and m.group(1).rstrip("/") not in expect:
            return "L3", "engine started with %s, expected %s" % (m.group(1), ",".join(sorted(expect)))
    return None


# ----------------------------------------------------------------------------- the watcher
class Watch:
    def __init__(self, a, proc=None, killer=None, clock=time.time, sleep=time.sleep, out=sys.stdout):
        self.a = a
        self.proc = proc or RealProc(a.proc)
        self.killer = killer or RealKiller(self.proc)
        self.clock, self.sleep, self.out = clock, sleep, out
        self.expect = set(e.rstrip("/") for e in (a.expect or []))
        self.bs = (a.build_root or "").rstrip("/")
        self.lib_root = a.lib_root
        self.t0 = os.path.getmtime(a.since) if a.since and os.path.exists(a.since) else 0.0
        self.offs = {}          # path -> offset already judged
        self.first_poll = True
        self.family_seen = {}   # pid -> starttime (every pid that was ever in the family)
        self.protect = set(a.protect or []) | {os.getpid()}
        self.polls = 0
        self.lines_judged = 0

    def log(self, msg):
        self.out.write("%s rd_watch: %s\n" % (time.strftime("%F %T", time.localtime(self.clock())), msg))
        self.out.flush()

    # ---- family
    def family(self):
        pids = self.proc.pids()
        ppid, stt = {}, {}
        for p in pids:
            s = self.proc.stat(p)
            if s:
                ppid[p], stt[p] = s[0], s[1]
        kids = {}
        for p, q in ppid.items():
            kids.setdefault(q, []).append(p)
        fam, depth = {}, {}
        root = self.a.root_pid
        if root in ppid:
            fam[root], depth[root] = stt[root], 0
            stack = [root]
            while stack:
                p = stack.pop()
                for c in kids.get(p, []):
                    if c not in fam:
                        fam[c], depth[c] = stt[c], depth[p] + 1
                        stack.append(c)
        if self.a.token:
            for p in pids:
                if p not in fam and p in stt and p not in self.protect and self.proc.has_token(p, self.a.token):
                    fam[p], depth[p] = stt[p], 1          # orphan: reparented, depth unknown: treated as a child of the root
        for p in list(fam):
            if p in self.protect:
                del fam[p]
        self.family_seen.update(fam)
        return fam, depth

    def is_engine_exe(self, e):
        return bool(e) and bool(self.bs) and (e.startswith(self.bs + "/bin/") or e.startswith(self.bs + "/build-"))

    # ---- logs
    def candidate_logs(self, fam):
        files = set()
        res = self.a.results
        if res and os.path.isdir(res):
            base_depth = res.rstrip("/").count("/")
            for root, dirs, fs in os.walk(res):
                dirs[:] = [d for d in dirs if d != "rd-old" and ".void-" not in d and ".partial-" not in d and root.count("/") - base_depth < 3]
                for f in fs:
                    if ".void-" in f or ".partial-" in f or ".rd-" in f or not LOGNAME.search(f):      # .rd-* = rd_run's own records (proof, report, header, watch log)
                        continue
                    p = os.path.join(root, f)
                    try:
                        if (self.first_poll or os.path.getmtime(p) >= self.t0) and os.path.getsize(p) <= MAXLOG:
                            files.add(p)          # first poll: old files too, only to snapshot their size (read_new)
                    except OSError:
                        pass
        for p in fam:
            e = self.proc.exe(p)
            if self.is_engine_exe(e):
                for t in self.proc.fds(p):
                    if t.startswith("/") and LOGNAME.search(t) and os.path.isfile(t) and (not res or t.startswith(res.rstrip("/") + "/")):
                        files.add(t)
        return sorted(files)

    def read_new(self, path):
        """complete new lines of PATH -> [(offset, line)]"""
        try:
            size = os.path.getsize(path)
        except OSError:
            return []
        off = self.offs.get(path)
        if off is None:
            try:
                old = os.path.getmtime(path) < self.t0
            except OSError:
                return []
            off = size if (old and not self.a.read_new_from_start) else 0     # existed (untouched) before the marker: only what is appended later counts
            self.offs[path] = off
        if size < off:
            off = 0
        if size == off:
            return []
        try:
            with open(path, "rb") as fh:
                fh.seek(off)
                b = fh.read(min(size - off, 16 * 1024 * 1024))
        except OSError:
            return []
        end = b.rfind(b"\n")
        if end < 0:
            return []
        out, pos = [], off
        for raw in b[:end + 1].split(b"\n")[:-1]:
            out.append((pos, raw.decode("utf-8", "replace")))
            pos += len(raw) + 1
        self.offs[path] = off + end + 1
        return out

    # ---- one poll -> list of evidence dicts
    def poll(self):
        self.polls += 1
        fam, depth = self.family()
        ev = []
        for path in self.candidate_logs(fam):
            for off, line in self.read_new(path):
                self.lines_judged += 1
                j = judge_line(line, self.a.runtime_version, self.expect)
                if j:
                    ev.append(dict(kind="line", code=j[0], text=j[1], path=path, off=off, line=line))
        for p, st in fam.items():
            e = self.proc.exe(p)
            if not self.is_engine_exe(e):
                continue
            if self.expect and e.startswith(self.bs + "/build-") and e not in self.expect:
                ev.append(dict(kind="proc", code="E1", text="process %d runs %s, expected %s" % (p, e, ",".join(sorted(self.expect))), pid=p, st=st))
            bad = [l for l in self.proc.libs(p) if self.lib_root and not l.startswith(self.lib_root)]
            if bad:
                ev.append(dict(kind="maps", code="M1", text="pid %d (%s) mapped a runtime library outside %s: %s" % (p, e, self.lib_root, " ".join(bad[:3])), pid=p, st=st, libs=bad))
        self.first_poll = False
        return ev, fam, depth

    def confirm(self, e):
        if e["kind"] == "line":
            try:
                with open(e["path"], "rb") as fh:
                    fh.seek(e["off"])
                    got = fh.read(len(e["line"].encode("utf-8", "replace")))
                return got.decode("utf-8", "replace") == e["line"]
            except OSError:
                return False
        s = self.proc.stat(e["pid"])
        if not s or s[1] != e["st"] or s[2] == "Z":
            return False
        if e["kind"] == "maps":
            return any(l in self.proc.libs(e["pid"]) for l in e["libs"])
        return True

    # ---- kill
    def kill_family(self, reason=""):
        fam, depth = self.family()
        merged = dict(self.family_seen)
        merged.update(fam)
        order = sorted((p for p in merged if p not in self.protect and self.killer.alive(p, merged[p])),
                       key=lambda p: (-depth.get(p, 1), -p))
        self.log("killing %d process(es), children first: %s" % (len(order), " ".join(str(p) for p in order)))
        for p in order:
            self.killer.term(p)
        deadline = self.clock() + self.a.kill_wait
        left = order
        while left and self.clock() < deadline:
            self.sleep(0.5)
            left = [p for p in left if self.killer.alive(p, merged[p])]
        for p in left:
            self.log("pid %d survived TERM: KILL" % p)
            self.killer.kill(p)
        t2 = self.clock() + 3
        while left and self.clock() < t2:
            self.sleep(0.3)
            left = [p for p in left if self.killer.alive(p, merged[p])]
        self.log("kill done; survivors: %s" % (" ".join(map(str, left)) or "none"))
        return left

    def write_marker(self, ev, dry, left=None):
        txt = ["RD_WATCH_%s stage=%s at %s" % ("WOULD_FIRE" if dry else "FIRED", self.a.stage or "?", time.strftime("%F %T", time.localtime(self.clock()))),
               "polls=%d lines_judged=%d" % (self.polls, self.lines_judged)]
        for e in ev:
            txt.append("evidence %s: %s" % (e["code"], e["text"]))
            if e["kind"] == "line":
                txt.append("  in %s at byte %d" % (e["path"], e["off"]))
        if left is not None:
            txt.append("survivors: %s" % (" ".join(map(str, left)) or "none"))
        path = self.a.marker + (".would-fire" if dry else "")
        tmp = path + ".tmp"
        with open(tmp, "w", newline="\n") as f:
            f.write("\n".join(txt) + "\n")
        os.replace(tmp, path)

    # ---- main loop
    def run(self):
        a = self.a
        self.log("start stage=%s root=%s token=%s period=%ss dry=%s results=%s lib_root=%s runtime=%s" % (a.stage, a.root_pid, a.token, a.period, a.dry, a.results, a.lib_root, a.runtime_version))
        while True:
            if a.stop_file and os.path.exists(a.stop_file):
                self.log("stop file: end")
                return 0
            rs = self.proc.stat(a.root_pid) if a.root_pid else None
            if a.root_pid and (rs is None or rs[2] == "Z"):
                ev, fam, depth = self.poll()                     # last look: the stage may have ended inside the final period
                if ev and self.confirm(ev[0]):
                    self.log("BAD evidence at the end of the stage (rd_proof decides): %s" % ev[0]["text"])
                    self.write_marker(ev, True)
                self.log("root pid %s gone: end (polls=%d lines_judged=%d)" % (a.root_pid, self.polls, self.lines_judged))
                return 0
            ev, fam, depth = self.poll()
            if ev:
                self.log("BAD evidence: %s" % ev[0]["text"])
                self.sleep(a.confirm_s)
                ok = [e for e in ev if self.confirm(e)]
                if not ok:
                    self.log("evidence did not stand the %ss re-check: ignored" % a.confirm_s)
                else:
                    if a.dry:
                        self.log("DRY: would fire and kill the family now")
                        self.write_marker(ok, True)
                        return 0
                    self.write_marker(ok, False)
                    left = self.kill_family()
                    self.write_marker(ok, False, left)
                    self.log("FIRED: rc 7")
                    return 7
            self.sleep(a.period)


# ----------------------------------------------------------------------------- replay over finished logs
def replay(a, out=sys.stdout):
    fmt = "%Y-%m-%d %H:%M:%S"
    expect = set(e.rstrip("/") for e in (a.expect or []))
    total_saved = 0.0
    fired = 0
    for d in a.dirs:
        name = os.path.basename(os.path.normpath(d))
        logs = []
        for f in sorted(os.listdir(d)):
            p = os.path.join(d, f)
            if os.path.isfile(p) and LOGNAME.search(f):
                logs.append((os.path.getmtime(p), f, p))
        logs.sort()
        s0 = datetime.datetime.strptime(a.stage_start, fmt).timestamp() if a.stage_start else None
        s1 = datetime.datetime.strptime(a.stage_end, fmt).timestamp() if a.stage_end else None
        prev = s0
        hit = None
        scanned = 0
        seen_tbl = {}
        for mt, f, p in logs:
            start = prev if prev is not None else mt
            prev = mt
            size = max(os.path.getsize(p), 1)
            pos = 0
            lineno = 0
            with open(p, "rb") as fh:
                for raw in fh:
                    lineno += 1
                    line = raw.decode("utf-8", "replace")
                    pos += len(raw)
                    if not raw.endswith(b"\n"):
                        continue
                    m = TBL.search(line)
                    if m:
                        seen_tbl[(m.group(1), m.group(3))] = seen_tbl.get((m.group(1), m.group(3)), 0) + 1
                    j = judge_line(line, a.runtime_version, expect)
                    if j and hit is None:
                        hit = (start, mt, f, lineno, pos - len(raw), size, j)
            scanned += 1
        head = "REPLAY %-6s" % name
        if s0 is not None and s1 is not None:
            head += " stage %s .. %s (%.1f min)" % (a.stage_start[11:], a.stage_end[11:], (s1 - s0) / 60.0)
        if hit is None:
            out.write("%s: NO FIRE over %d log file(s); table lines seen (rows, version): %s\n" % (head, scanned, ", ".join("%s rows v%s x%d" % (k[0], k[1], c) for k, c in sorted(seen_tbl.items())) or "none"))
            continue
        start, mt, f, lineno, off, size, j = hit
        fired += 1
        out.write("%s: WOULD FIRE on %s line %d (byte %d of %d) code %s\n" % (head, f, lineno, off, size, j[0]))
        out.write("    evidence (MEASURED, in the log): %s\n" % j[1])
        for load in (a.load_s, a.load_s * 2.7):
            fire = start + load + a.period
            msg = "    engine start ~%s (previous log's last write / stage start); line is written during engine load: assume %ds -> next %ds poll -> fire ~%s" % (
                time.strftime("%H:%M:%S", time.localtime(start)), load, a.period, time.strftime("%H:%M:%S", time.localtime(fire)))
            if s0 is not None:
                msg += " = minute %.1f of the stage" % ((fire - s0) / 60.0)
            if s1 is not None:
                saved = (s1 - fire) / 60.0
                total_saved += saved if load == a.load_s else 0
                msg += "; the real void came at %s: SAVED %.1f min (ESTIMATE)" % (time.strftime("%H:%M:%S", time.localtime(s1)), saved)
            out.write(msg + "\n")
    out.write("REPLAY SUMMARY: %d of %d stage dir(s) would have fired; saved %.1f min (ESTIMATE at --load-s %d)\n" % (fired, len(a.dirs), total_saved, a.load_s))
    return 0


# ----------------------------------------------------------------------------- cli
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    w = sub.add_parser("watch")
    w.add_argument("--results")
    w.add_argument("--since")
    w.add_argument("--root-pid", type=int, required=True)
    w.add_argument("--token", default="")
    w.add_argument("--marker", required=True)
    w.add_argument("--stage", default="")
    w.add_argument("--expect", action="append")
    w.add_argument("--build-root", default="")
    w.add_argument("--runtime-version", type=int, default=100500)
    w.add_argument("--lib-root", default="/opt/rocm/core-10.2/")
    w.add_argument("--period", type=float, default=20.0)
    w.add_argument("--confirm-s", type=float, default=3.0)
    w.add_argument("--kill-wait", type=float, default=12.0)
    w.add_argument("--protect", type=int, action="append")
    w.add_argument("--stop-file")
    w.add_argument("--proc", default="/proc")
    w.add_argument("--dry", action="store_true")
    w.add_argument("--read-new-from-start", action="store_true", help="tests: a file that exists at the first poll is read from byte 0")
    k = sub.add_parser("kill")
    k.add_argument("--root-pid", type=int, default=0)
    k.add_argument("--token", default="")
    k.add_argument("--protect", type=int, action="append")
    k.add_argument("--kill-wait", type=float, default=12.0)
    k.add_argument("--proc", default="/proc")
    r = sub.add_parser("replay")
    r.add_argument("dirs", nargs="+")
    r.add_argument("--stage-start")
    r.add_argument("--stage-end")
    r.add_argument("--period", type=float, default=20.0)
    r.add_argument("--load-s", type=float, default=45.0)
    r.add_argument("--runtime-version", type=int, default=100500)
    r.add_argument("--expect", action="append")
    a = ap.parse_args(argv)
    if a.mode == "replay":
        return replay(a)
    if a.mode == "kill":
        a.results = a.since = a.marker = a.stage = a.stop_file = None
        a.expect, a.build_root, a.lib_root, a.runtime_version = [], "", "", 0
        a.dry = a.read_new_from_start = False
        a.period = a.confirm_s = 0
        wt = Watch(a)
        wt.protect |= {os.getppid()}
        left = wt.kill_family()
        return 0
    if not a.root_pid or a.root_pid <= 1:
        print("refused: --root-pid must be the pid of the stage command (> 1)", file=sys.stderr)
        return 2
    wt = Watch(a)
    wt.protect |= {os.getppid()}
    return wt.run()


if __name__ == "__main__":
    sys.exit(main())
