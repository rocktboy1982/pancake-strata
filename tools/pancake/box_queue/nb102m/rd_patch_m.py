#!/usr/bin/env python3
"""rd_patch.py (nb102 variant) - the patch engine of the redirect shim rd_run.sh.
nb102 CHANGES vs nb/rd_patch.py (owner 2026-12-05: every test on ROCm 10.2): (1) tags are the three 10.2 tags only (pos27-102 dev27-102 up27-102); (2) Inkling binary / sha names carry the TAG (ink-<TAG>.bin, ink_<TAG with _>_bin.sha256),
not the base; (3) tpparity.rc -> nbparity-<TAG>.rc (the GPU table parity stage nbparity102, not the 10.0 nbtest.rc); (4) EVERY text copy: /opt/rocm/core-10.0 -> /opt/rocm/core-10.2 (cl_pass.py hard-codes LD_LIBRARY_PATH=core-10.0, ink_common.sh defaults
INK_ROCM to core-10.0); JSON: lib_dirs / ROCM_PATH / STRATA_ROCM_ROOT / LD_LIBRARY_PATH / HIP_PATH values too; (5) residue report: lines of the copies that still name core-10.0 (comments and JSON notes excluded).
failfast CHANGES (2026-12-05, class fix for the default-form env paths '${X_ENVFILE:-.../env-p24.sh}'): (6) ANY referenced env-NAME.sh is classified by its CONTENT on the box (EnvRule): a file that still names core-10.0 outside comments
(or a legacy name p24 p24-102 d24 d24-102 hl102d) is rewritten to env-<TAG>.sh; a 10.2 file (name ends -102 / -102q, or names core-10.2 and no core-10.0) stays; a missing / unknown name stays and is reported (ENV_UNKNOWN).  Before only the literal names env-p24 / env-d24 /
env-hl102d were rewritten, so a script that defaults to any other 10.0 env file (env-pos27.sh, env-dev27.sh, env-up27.sh, env-pos.sh ...) ran on 10.0 unnoticed until the end proof.  (7) --out-env FILE: a shell fragment that exports EVERY *_ENVFILE variable named in the
copied text as `: "${NAME:=<env-TAG.sh>}"; export NAME` (a value set on the stage line, e.g. the quality variant, wins); rd_run sources it, so WBG_ENVFILE / any new X_ENVFILE no longer needs a stage-line prefix.  (8) JSON copies: env STRATA_HIPBLASLT_TUNING naming a table
of another key than 100500 is emptied (same rule as harn102 P2 = the packaged table route).  Original text follows.

rd_patch.py - the patch engine of the redirect shim rd_run.sh.  Written on the PC 2026-12-05, NOT RUN on the box.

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
SKIP_TOP = {"results", "tmp", "out", "state", "wt", "bin", "rd", "nb", "models", "packs", "llama-vk"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


ENV_ANY = re.compile(r"(?<![A-Za-z0-9_-])env-([A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)\.sh(?![A-Za-z0-9_-])")
ENV_LEGACY = {"p24", "p24-102", "d24", "d24-102", "hl102d"}
ENVVAR_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Z][A-Z0-9_]*_ENVFILE)(?![A-Za-z0-9_])")
TUNE_RE = re.compile(r"-hipblaslt-([0-9]+)[.]txt$")


class EnvRule:
    """classifies env-NAME.sh references by the CONTENT of $D/env-NAME.sh; .search / .sub make it usable like the old regex"""
    def __init__(self, d, tag):
        self.d, self.tag, self.cache = d, tag, {}
        self.rewritten = {}      # name -> reason
        self.unknown = set()

    def klass(self, name):
        if name == self.tag:
            return "target"
        if name in self.cache:
            return self.cache[name]
        k = self._klass(name)
        self.cache[name] = k
        return k

    def _klass(self, name):
        if name in ENV_LEGACY:
            return "rewrite"
        p = os.path.join(self.d, "env-%s.sh" % name)
        try:
            lines = open(p, encoding="utf-8", errors="replace").read().splitlines()
        except OSError:
            self.unknown.add(name)
            return "unknown"
        code = [l for l in lines if not l.strip().startswith("#")]
        if any("core-10.0" in l for l in code):
            return "rewrite"
        if re.search(r"-102[a-z]?$", name) or any("core-10.2" in l or re.search(r"env-\S*102\S*\.sh", l) for l in code):
            return "keep102"
        return "keep"

    def search(self, s):
        return any(self.klass(m.group(1)) == "rewrite" for m in ENV_ANY.finditer(s))

    def sub(self, repl, s):
        def f(m):
            if self.klass(m.group(1)) == "rewrite":
                self.rewritten[m.group(1)] = "10.0-class env file"
                return repl
            return m.group(0)
        return ENV_ANY.sub(f, s)


class Patcher:
    def __init__(self, a):
        self.D = a.d.rstrip("/")
        self.tag = a.tag
        self.base = a.tag[:-4] if a.tag.endswith("-102") else a.tag
        self.basu = self.base.replace("-", "_")
        self.tagu = a.tag.replace("-", "_")
        self.rd = a.rd.rstrip("/")
        self.subst = [tuple(s.split("=", 1)) for s in (a.subst or [])]
        self.exe = "%s/build-%s/strata" % (self.D, self.tag)
        T = self.tag
        self.build_re = re.compile(r"build-(?:%s)(?:-102)?(?![A-Za-z0-9_-])" % FAM)
        self.wt_re = re.compile(r"(?<![A-Za-z0-9_])(?:%s)wt(?![A-Za-z0-9_])" % FAM)
        self.env_re = EnvRule(self.D, self.tag)
        self.rc_re = re.compile(r"(?<![A-Za-z0-9_-])(?:dmmake|d24make|q20r2make|q36pfmake|trnmake|knmake|b4make|tpmake|p24make|p102make)\.rc")
        self.par_re = re.compile(r"(?<![A-Za-z0-9_-])tpparity\.rc")
        self.ink_re = re.compile(r"ink-(?:all|fast|q8)\.bin")
        self.inks_re = re.compile(r"ink_(?:all|fast|q8t)_bin\.sha256")
        self.r100 = re.compile(r"/opt/rocm/core-10\.0")
        self.tok_re = [self.build_re, self.wt_re, self.env_re, self.rc_re, self.par_re, self.ink_re, self.inks_re, self.r100]
        self.copied = {}          # original abs dir -> copy abs dir
        self.report = []          # (orig, copy, sha_orig, sha_patched, changed)
        self.unchanged_dirs = []
        self.diffs = []
        self.envvars = set()
        self.tune_emptied = 0

    # ---- token substitution on one text
    def tok(self, s):
        T, B = self.tag, self.base
        s = self.build_re.sub("build-" + T, s)
        s = self.wt_re.sub(B + "wt", s)
        s = self.env_re.sub("env-%s.sh" % T, s)
        self.envvars.update(ENVVAR_RE.findall(s))
        s = self.rc_re.sub("nbmake-%s.rc" % T, s)
        s = self.par_re.sub("nbparity-%s.rc" % T, s)
        s = self.ink_re.sub("ink-%s.bin" % T, s)
        s = self.inks_re.sub("ink_%s_bin.sha256" % self.tagu, s)
        s = self.r100.sub("/opt/rocm/core-10.2", s)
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
            if key in ("lib_dirs", "ROCM_PATH", "STRATA_ROCM_ROOT", "LD_LIBRARY_PATH", "HIP_PATH", "INK_ROCM"):
                return self.r100.sub("/opt/rocm/core-10.2", obj)
            if key == "STRATA_HIPBLASLT_TUNING":
                m = TUNE_RE.search(obj)
                if m and m.group(1) != "100500":
                    self.tune_emptied += 1
                    return ""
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

    def residue(self):
        out = []
        for od, cd in self.copied.items():
            for p in self.files_of(cd):
                if os.path.islink(p) or not self.is_text(p):
                    continue
                try:
                    for i, l in enumerate(open(p, encoding="utf-8").read().splitlines(), 1):
                        s = l.strip()
                        if "core-10.0" in l and not s.startswith("#") and not (p.endswith(".json") and '"note"' in l):
                            out.append("%s:%d: %s" % (p, i, s[:140]))
                except OSError:
                    pass
        return out

    def second_pass(self):
        rep = []
        self.diffs = []
        self.tune_emptied = 0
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
    ap.add_argument("--out-env", help="write the *_ENVFILE export fragment here (sourced by rd_run.sh)")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if not re.match(r"^(pos27|dev27|up27|pf27|q4x|kn27|mq27w|mq27)-102$", a.tag):
        print("usage: tag must be pos27-102|dev27-102|up27-102|pf27-102|q4x-102|kn27-102 (10.2 only: no result may come from the 10.0 builds)", file=sys.stderr)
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
    er = p.env_re
    lines.append("ENV_REWRITES %s" % (", ".join("env-%s.sh->env-%s.sh" % (k, a.tag) for k in sorted(er.rewritten)) or "none"))
    lines.append("ENV_UNKNOWN %s (env files named in the copies that do not exist under D: left as they are)" % (", ".join(sorted(er.unknown)) or "none"))
    lines.append("ENVVARS %s" % (", ".join(sorted(p.envvars)) or "none"))
    lines.append("JSON_TUNING_EMPTIED %d (preset env STRATA_HIPBLASLT_TUNING of another key than 100500 emptied in JSON copies)" % p.tune_emptied)
    if a.out_env:
        with open(a.out_env, "w", encoding="utf-8", newline=chr(10)) as f:
            f.write("# generated by rd_patch.py: every *_ENVFILE variable named in the copied text -> env-%s.sh unless already set (a stage-line value wins)" % a.tag + chr(10))
            for v in sorted(p.envvars):
                f.write(": \"${%s:=%s/env-%s.sh}\"; export %s" % (v, p.D, a.tag, v) + chr(10))
    res = p.residue()
    lines.append("RD_RESIDUE_10_0 n=%d (lines of the copies that still name core-10.0, comments / JSON notes excluded)" % len(res))
    lines.extend("  residue " + r for r in res[:40])
    lines.append("diff (unified, original -> patched):")
    for d in p.diffs:
        lines.extend(d)
    open(a.report, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("rd_patch: tag=%s copied_dirs=%d files_changed=%d residue_10_0=%d" % (a.tag, len(p.copied), nchg, len(res)))
    print("patched command: %s" % pc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
