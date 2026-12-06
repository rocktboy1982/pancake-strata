#!/usr/bin/env python3
"""rd_patch.py - the patch engine of the redirect shim rd_run.sh.  Written on the PC 2026-12-05, NOT RUN on the box.

It NEVER edits an original.  Given an original stage command (the text of a stages.txt line) and a target build (pos27, dev27, up27, each also -102):
  1. finds every file path of the leads-test directory D named in the command ($D/..., ${D}/..., or the literal D),
  2. copies the directory of each such file (and, transitively, directories that those copies name with a path under D) into RD/<same relative path> -
     ONLY when the directory holds a token that must change (a build dir, worktree, env file, rc name, Inkling binary of the old families); other directories stay as they are,
  3. patches the COPIES (text files: sed-like regex; *.json: only the string values of exe-like keys and strings that are a path to <build>/strata), big or binary files are symlinked,
  4. writes the patched command (original paths of copied dirs re-pointed to the copies) and a report: sha256 of every original file and of its patched copy + a unified diff.
Token map (generic, one target):  build-(p24|d24|dm|q20|trn|q36pf|tp|kn|b4|q3k)[-102]  -> build-<TAG>      (word-bounded: build-p24s, build-dm-disp are NOT touched)
                                  (p24|d24|dm|q20|trn|q36pf|tp|kn|b4)wt                  -> <BASE>wt
                                  env-p24[-102].sh env-d24[-102].sh env-hl102d.sh        -> env-<TAG>.sh
                                  <make-stage>.rc (dmmake d24make q20r2make q36pfmake trnmake knmake b4make tpmake p24make p102make) -> nbmake-<TAG>.rc ; tpparity.rc -> nbtest.rc
                                  ink-all.bin ink-fast.bin ink-q8.bin                    -> ink-<BASE>.bin ;  ink_(all|fast|q8t)_bin.sha256 -> ink_<BASE>_bin.sha256
Extra literal substitutions (labels): --subst old=new (repeatable), applied to every patched text and to the command.
Usage: rd_patch.py --d D --tag dev27 --rd RDROOT --cmd 'ORIGINAL COMMAND' --out-cmd FILE --report FILE [--subst a=b] [--dry]
Exit: 0 ok, 2 refusal (too big a directory, nothing to patch is NOT a refusal), 3 usage."""
import argparse, difflib, hashlib, json, os, re, shutil, sys

FAM = "p24|d24|dm|q20|trn|q36pf|tp|kn|b4|q3k"
MAXFILES, MAXBYTES, BIGFILE = 600, 40 * 1024 * 1024, 2 * 1024 * 1024
EXE_KEYS = {"exe", "binary", "bin", "exe_path", "engine", "engine_exe"}
SKIP_TOP = {"results", "tmp", "out", "state", "wt", "bin", "rd", "nb", "models", "packs"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


class Patcher:
    def __init__(self, a):
        self.D = a.d.rstrip("/")
        self.tag = a.tag
        self.base = a.tag[:-4] if a.tag.endswith("-102") else a.tag
        self.basu = self.base.replace("-", "_")
        self.rd = a.rd.rstrip("/")
        self.subst = [tuple(s.split("=", 1)) for s in (a.subst or [])]
        self.exe = "%s/build-%s/strata" % (self.D, self.tag)
        T = self.tag
        self.build_re = re.compile(r"build-(?:%s)(?:-102)?(?![A-Za-z0-9_-])" % FAM)
        self.wt_re = re.compile(r"(?<![A-Za-z0-9_])(?:%s)wt(?![A-Za-z0-9_])" % FAM)
        self.env_re = re.compile(r"env-(?:p24|d24)(?:-102)?\.sh|env-hl102d\.sh")
        self.rc_re = re.compile(r"(?<![A-Za-z0-9_-])(?:dmmake|d24make|q20r2make|q36pfmake|trnmake|knmake|b4make|tpmake|p24make|p102make)\.rc")
        self.par_re = re.compile(r"(?<![A-Za-z0-9_-])tpparity\.rc")
        self.ink_re = re.compile(r"ink-(?:all|fast|q8)\.bin")
        self.inks_re = re.compile(r"ink_(?:all|fast|q8t)_bin\.sha256")
        self.tok_re = [self.build_re, self.wt_re, self.env_re, self.rc_re, self.par_re, self.ink_re, self.inks_re]
        self.copied = {}          # original abs dir -> copy abs dir
        self.report = []          # (orig, copy, sha_orig, sha_patched, changed)
        self.unchanged_dirs = []
        self.diffs = []

    # ---- token substitution on one text
    def tok(self, s):
        T, B = self.tag, self.base
        s = self.build_re.sub("build-" + T, s)
        s = self.wt_re.sub(B + "wt", s)
        s = self.env_re.sub("env-%s.sh" % T, s)
        s = self.rc_re.sub("nbmake-%s.rc" % T, s)
        s = self.par_re.sub("nbtest.rc", s)
        s = self.ink_re.sub("ink-%s.bin" % B, s)
        s = self.inks_re.sub("ink_%s_bin.sha256" % self.basu, s)
        return s

    def has_tok(self, s):
        return any(r.search(s) for r in self.tok_re)

    def lit(self, s):
        for a, b in self.subst:
            s = s.replace(a, b)
        return s

    # ---- directory mapping
    def repoint(self, s):
        """original dir -> copy dir, in the three spellings"""
        for od, cd in sorted(self.copied.items(), key=lambda kv: -len(kv[0])):
            rel = od[len(self.D):].lstrip("/")
            for pre in ("$D/", "${D}/", self.D + "/"):
                s = re.sub(re.escape(pre + rel) + r"(?![A-Za-z0-9_.-])", lambda m: cd, s)
        return s

    def paths_in(self, s):
        out = []
        for pre in (re.escape(self.D), r"\$\{D\}", r"\$D"):
            for m in re.finditer(pre + r"/([A-Za-z0-9_.@+-]+(?:/[A-Za-z0-9_.@+-]+)*)", s):
                out.append(m.group(1))
        return out

    def dir_of_ref(self, rel):
        """rel path under D -> the directory to consider (dir of a file; the path itself when it is a dir), or None"""
        top = rel.split("/")[0]
        if top in SKIP_TOP or re.match(r"build-|.*wt$|env-|stages", top):
            return None
        p = os.path.join(self.D, rel)
        if os.path.isdir(p):
            d = p
        elif os.path.isfile(p):
            d = os.path.dirname(p)
        else:
            parent = os.path.dirname(p)
            d = parent if (os.path.isdir(parent) and rel.count("/") >= 1) else None
        if not d or os.path.normpath(d) == os.path.normpath(self.D) or not os.path.normpath(d).startswith(os.path.normpath(self.D)):
            return None
        return os.path.normpath(d).replace("\\", "/")

    def files_of(self, d):
        fl = []
        for root, dirs, files in os.walk(d):
            dirs[:] = [x for x in dirs if x not in (".git", "__pycache__")]
            for f in files:
                fl.append(os.path.join(root, f))
        return fl

    def is_text(self, p):
        try:
            if os.path.getsize(p) > BIGFILE:
                return False
            with open(p, "rb") as f:
                b = f.read()
            if b"\0" in b:
                return False
            b.decode("utf-8")
            return True
        except Exception:
            return False

    def dir_needs_copy(self, d):
        for p in self.files_of(d):
            if self.is_text(p):
                t = open(p, encoding="utf-8").read()
                if self.has_tok(t) or any(a in t for a, _ in self.subst):
                    return True
        return False

    # ---- JSON
    def json_patch(self, obj, key=None):
        if isinstance(obj, dict):
            return {k: self.json_patch(v, k) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.json_patch(v, key) for v in obj]
        if isinstance(obj, str):
            if key in EXE_KEYS or re.search(r"/build-[A-Za-z0-9-]+/strata(?:-[a-z0-9]+)?$", obj):
                return self.tok(obj)
        return obj

    def patch_file(self, src, dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not self.is_text(src):
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(src, dst)
            self.report.append((src, dst, sha(src), sha(src), "symlink"))
            return
        t = open(src, encoding="utf-8", newline="").read()
        if src.endswith(".json"):
            try:
                j = json.loads(t)
                n = json.dumps(self.json_patch(j), indent=1, ensure_ascii=False) + "\n"
                n = self.lit_json(n, j)
            except ValueError:
                n = self.text_patch(t)
        else:
            n = self.text_patch(t)
        shutil.copyfile(src, dst)
        with open(dst, "w", encoding="utf-8", newline="") as f:
            f.write(n)
        try:
            os.chmod(dst, os.stat(src).st_mode)
        except OSError:
            pass
        ch = "changed" if n != t else "same"
        self.report.append((src, dst, sha(src), sha(dst), ch))
        if n != t:
            d = list(difflib.unified_diff(t.splitlines(), n.splitlines(), fromfile=src, tofile=dst, lineterm="", n=0))
            self.diffs.append(d)

    def lit_json(self, n, j):
        return self.lit(n)

    def text_patch(self, t):
        t = self.repoint(t)
        t = self.tok(t)
        t = self.lit(t)
        return t

    # ---- main
    def run(self, cmd):
        work = [cmd]
        seen = set()
        for _ in range(8):
            new = []
            for txt in work:
                for rel in self.paths_in(txt):
                    d = self.dir_of_ref(rel)
                    if d and d not in seen:
                        seen.add(d)
                        new.append(d)
            work = []
            for d in new:
                if self.dir_needs_copy(d):
                    fl = self.files_of(d)
                    tot = sum(os.path.getsize(p) for p in fl if self.is_text(p))
                    if len(fl) > MAXFILES or tot > MAXBYTES:
                        print("REFUSED: directory %s too large to copy (%d files, %d text bytes)" % (d, len(fl), tot), file=sys.stderr)
                        sys.exit(2)
                    rel = d[len(self.D):].lstrip("/")
                    self.copied[d] = "%s/%s" % (self.rd, rel)
                    for p in fl:
                        self.patch_file(p, "%s/%s" % (self.rd, p[len(self.D):].lstrip("/")))
                    # transitive: the patched copies may name other directories
                    for p in fl:
                        q = "%s/%s" % (self.rd, p[len(self.D):].lstrip("/"))
                        if os.path.isfile(q) and not os.path.islink(q):
                            work.append(open(q, encoding="utf-8").read())
                else:
                    self.unchanged_dirs.append(d)
        # copies were patched BEFORE all siblings were known: patch again with the full map (idempotent)
        self.second_pass()
        pc = self.tok(self.repoint(cmd))
        pc = self.lit(pc)
        return pc

    def second_pass(self):
        rep = []
        self.diffs = []
        for od in list(self.copied):
            for p in self.files_of(od):
                self.patch_file(p, "%s/%s" % (self.rd, p[len(self.D):].lstrip("/")))
        # report: keep the last entry per copy path
        last = {}
        for r in self.report:
            last[r[1]] = r
        self.report = list(last.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--rd", required=True)
    ap.add_argument("--cmd", required=True)
    ap.add_argument("--out-cmd", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--subst", action="append")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if not re.match(r"^(pos27|dev27|up27)(-102)?$", a.tag):
        print("usage: tag must be pos27|dev27|up27 (+ -102)", file=sys.stderr)
        sys.exit(3)
    if "/rd/" not in a.rd.replace("\\", "/") + "/":
        print("REFUSED: --rd must be a directory below <D>/rd/", file=sys.stderr)
        sys.exit(3)
    p = Patcher(a)
    if os.path.exists(a.rd) and not a.dry:
        shutil.rmtree(a.rd)           # a COPY tree of an earlier try of the same stage: never an original
    pc = p.run(a.cmd)
    with open(a.out_cmd, "w", encoding="utf-8", newline="\n") as f:
        f.write(pc + "\n")
    lines = ["rd_patch report: tag=%s exe=%s" % (a.tag, p.exe),
             "original command: %s" % a.cmd, "patched command : %s" % pc,
             "command sha256: orig %s patched %s" % (sha_text(a.cmd), sha_text(pc)),
             "copied dirs: %d  untouched dirs (no token inside): %d" % (len(p.copied), len(set(p.unchanged_dirs)))]
    for od, cd in sorted(p.copied.items()):
        lines.append("  COPY %s -> %s" % (od, cd))
    for d in sorted(set(p.unchanged_dirs)):
        lines.append("  KEEP %s (no token to change)" % d)
    lines.append("files (sha256 original -> sha256 patched copy):")
    nchg = 0
    for o, c, so, sp, ch in sorted(p.report):
        if ch == "changed":
            nchg += 1
        lines.append("  %s %s %s -> %s  %s" % (ch.upper() if ch != "same" else "same", os.path.basename(o), so[:12], sp[:12], o))
    lines.append("files changed: %d" % nchg)
    lines.append("diff (unified, original -> patched):")
    for d in p.diffs:
        lines.extend(d)
    open(a.report, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("rd_patch: tag=%s copied_dirs=%d files_changed=%d" % (a.tag, len(p.copied), nchg))
    print("patched command: %s" % pc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
