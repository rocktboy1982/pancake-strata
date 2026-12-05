#!/usr/bin/env python3
"""pf_stage.py - PREFLIGHT of queue stages BEFORE they are installed.  Runs ON the box (python3 stdlib only), READ-ONLY: no GPU, no engine, no write outside
$TMPDIR (a temp dir for spec_lint), starts nothing.  PC-written 2026-12-05, NOT RUN on the box.  Owner order 2026-12-05 (1): every stage is preflighted before install.

    python3 pf_stage.py --line 'name|quiet|command' [--line ...]           candidate stage lines
    python3 pf_stage.py --cands FILE [--position NAME|end]                 a file of candidate lines (what a queue-install script would append)
    python3 pf_stage.py --diff OLD_STAGES NEW_STAGES                       a whole queue-install diff: the lines of NEW that are not in OLD
    python3 pf_stage.py --queue [--from NAME]                              scan the live stages.txt (lines without a done/failed marker; running line skipped)
  options: --d DIR (leads-test dir)  --stages FILE  --tree DIR (harness tree override)  --free-gib N (stub tests)  --no-lint  -v  --json FILE
Output: one line per stage:  PASS|WARN|FAIL|SKIP name: reasons.  Exit 0 only when there is no FAIL (2 = usage).

What it checks per stage (details: README-pf.txt):
  format / duplicate names (queue + candidates) / marker clash state/NAME.done|.failed / gate words in the LINE / LF / every path the line names exists (script, spec,
  preset, env file, exe: or its build stage is EARLIER in the queue) / sh -n and py_compile of every script and generator it reaches (one level of `.` sourcing)
  / rd_run.sh target is a 10.2 build, env-TAG.sh + results/nbmake-TAG.rc gate / results-file clash (jsonl exists: refuse-vs-move-aside read from the script)
  / disk floor vs free space and vs the size of files the stage copies / order dependencies (cat results/X.rc of a stage that is not earlier)
  / HARNESS ARGUMENT CHECK: every abtest invocation in the scripts is parsed with the harness's OWN argparse + its cross rules (pf_harness_args.py)
  / spec checks for spec JSON files the stage names (base preset exists in the tool tree the command uses, exe, spec_lint, ROCm 10.2 rules: STRATA_ROCM_ROOT in every
    10.2 arm, no core-10.0, the harness carries the STRATA_ROCM_ROOT patch).
Specs that a script GENERATES at run time are not visible statically (UNVERIFIED part): pass --spec FILE for a spec you generated, or run the script's own --check mode
by hand (it prints `check ok ...: CMD`; feed that CMD to pf_harness_args.py).  --run-check is reserved and not implemented.
"""
import argparse, glob, json, os, re, shlex, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pf_harness_args as H

DEFAULT_D = "/home/dan/clone-of-d/pancake-box/leads-test"
GATE = ["abtest", "strata", "ctest", "ninja", "cmake", "clang", "bench-", "quality_gate", "server.py", "force_check", "replay_turns", "build.sh", "smoke.py", "task_gate"]
BUILD_TAGS = "pos27|dev27|up27|p24|d24|dm|q20|trn|q36pf|tp|kn|b4|q3k|q4l"
FILE_EXT = (".sh", ".py", ".json", ".bundle", ".head", ".tar", ".txt", ".bin", ".gguf", ".cfg", ".env")


class R:
    def __init__(self, name):
        self.name, self.items = name, []

    def add(self, lvl, msg):
        self.items.append((lvl, msg))

    @property
    def level(self):
        ls = [l for l, _ in self.items]
        return "FAIL" if "FAIL" in ls else "WARN" if "WARN" in ls else "SKIP" if "SKIP" in ls else "PASS"


class Ctx:
    def __init__(self, a):
        self.D = (a.d or os.environ.get("PF_D") or DEFAULT_D).rstrip("/")
        self.stages = a.stages or os.path.join(self.D, "stages.txt")
        self.tree = a.tree
        self.free = a.free_gib
        self.lint = not a.no_lint
        self.run_check = a.run_check
        self.results = os.path.join(self.D, "results")
        self.state = os.path.join(self.D, "state")
        self.logical_root = a.logical_root or DEFAULT_D   # paths in lines are written with this root; mapped to D (stub tests use a copy)
        self.pc_maps = [m.split("=", 1) for m in (a.map or []) if "=" in m]

    def p(self, path):
        """Map a path written with the production root onto the directory we really look at (identity on the box)."""
        if path.startswith(self.logical_root + "/") or path == self.logical_root:
            return self.D + path[len(self.logical_root):]
        for f, to in self.pc_maps:   # --map FROM=TO: PC-side mirror of paths OUTSIDE leads-test (models, other trees); identity on the box
            if path == f or path.startswith(f.rstrip("/") + "/"):
                return to.rstrip("/") + path[len(f.rstrip("/")):]
        return path


def read_lines(path):
    out = []
    for l in open(path, encoding="utf-8", errors="replace").read().split("\n"):
        out.append(l)
    return out


def real_lines(lines):
    return [l for l in lines if l.strip() and not l.startswith("#")]


def split_line(l):
    f = l.rstrip("\r").split("|", 2)
    return f if len(f) == 3 else None


def sh_tokens(cmd):
    try:
        return shlex.split(cmd, posix=True)
    except ValueError:
        return cmd.split()


def unwrap_rd(tokens):
    """(build_dir_name or None, inner tokens) for  [VAR=x ...] sh .../rd_run.sh [--dry-run] BUILD CMD...  """
    for i, t in enumerate(tokens):
        if t.endswith("rd_run.sh"):
            j = i + 1
            if j < len(tokens) and tokens[j] == "--dry-run":
                j += 1
            if j >= len(tokens):
                return "", []
            inner = tokens[j + 1:]
            if len(inner) == 1 and " " in inner[0]:
                inner = sh_tokens(inner[0])
            return tokens[j], inner
    return None, tokens


def env_assignments(tokens):
    env = {}
    for t in tokens:
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", t)
        if not m:
            break
        env[m.group(1)] = m.group(2)
    return env


PATH_RE = re.compile(r"""(/home/[A-Za-z0-9_./+@%-]+)""")


def cmd_paths(cmd):
    """[(path, role)] role in src|dst|cd|redirect|exe_arg for every /home path of the command; segment-aware (cp/mv/touch/mkdir/rm/redirects)."""
    out = []
    for seg in re.split(r"&&|;|\|\|", cmd):
        words = seg.split()
        first = next((w for w in words if not re.match(r"^[A-Za-z_]\w*=", w)), "")
        paths = [m.group(1).rstrip(".,:;)") for m in PATH_RE.finditer(seg)]
        for i, path in enumerate(paths):
            idx = seg.find(path)
            before = seg[:idx].rstrip().rstrip("'\"").rstrip()
            if re.search(r"(\d?>>?|&>)$", before):
                out.append((path, "redirect"))
            elif first in ("touch", "mkdir", "rm", "rmdir", "tee", "echo", "printf"):
                out.append((path, "dst"))
            elif first in ("cp", "mv", "ln", "rsync", "install") and i == len(paths) - 1 and len(paths) > 1:
                out.append((path, "dst"))
            elif re.search(r"\bcd\s*$", before):
                out.append((path, "cd"))
            else:
                out.append((path, "src"))
    return out


def df_free_gib(ctx, path):
    if ctx.free is not None:
        return ctx.free
    try:
        st = os.statvfs(path)
        return st.f_bavail * st.f_frsize / 2 ** 30
    except OSError:
        return None


def sh_n(path):
    try:
        r = subprocess.run(["sh", "-n", path], capture_output=True, text=True, timeout=30)
        return r.returncode == 0, (r.stderr or "").strip().splitlines()[:2]
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, [str(e)]


def read_text(path):
    try:
        return open(path, "rb").read().decode("utf-8", "replace")
    except OSError:
        return ""


def source_children(ctx, script, text):
    """Files a script sources / runs from a literal path or next to itself (one level)."""
    sd = os.path.dirname(script)
    kids = []
    for m in re.finditer(r"""(?m)^\s*(?:\.|source)\s+"\$\(dirname "\$0"\)/([A-Za-z0-9_.-]+)\"""", text):
        c = os.path.join(sd, m.group(1))
        if os.path.isfile(c):
            kids.append(c)
    for m in re.finditer(r"""(?m)^\s*(?:\.|source)\s+["']?([^"'\s;&$][^"'\s;&]*|\$\{?[A-Za-z_]\w*\}?[^"'\s;&]*)""", text):
        raw = m.group(1)
        cand = raw.replace('$(dirname "$0")', sd).replace("$(dirname $0)", sd).replace("${0%/*}", sd)
        cand = cand.replace("${D}", ctx.D).replace("$D", ctx.D)
        for _ in range(3):   # ${VAR:-default}  ->  default
            cand = re.sub(r"\$\{[A-Za-z_]\w*:-([^{}]*)\}", lambda mm: mm.group(1), cand)
        cand = re.sub(r"\$\{?[A-Za-z_]\w*\}?", "", cand) if "$" in cand else cand
        cand = ctx.p(cand)
        if os.path.isfile(cand):
            kids.append(cand)
    for m in re.finditer(r"""(?:\$\w+|\$\{\w+\}|"\$\w+")/([A-Za-z0-9_.-]+\.sh)""", text):
        for base in (sd, os.path.dirname(sd), ctx.D):
            c = os.path.join(base, m.group(1))
            if os.path.isfile(c) and c != script:
                kids.append(c)
                break
    seen, out = set(), []
    for k in kids:
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def find_trees(ctx, text, tag_base):
    """Harness trees to use for argument checks, best guess first."""
    if ctx.tree:
        return [ctx.tree]
    cands = []
    if tag_base:
        cands.append(os.path.join(ctx.D, tag_base + "wt"))
    for m in re.finditer(r"""\$\{?D\}?/([A-Za-z0-9_]+wt)\b""", text):
        cands.append(os.path.join(ctx.D, m.group(1)))
    for m in re.finditer(r"""/home/[^\s"']*/leads-test/([A-Za-z0-9_]+wt)\b""", text):
        cands.append(os.path.join(ctx.D, m.group(1)))
    cands += [os.path.join(ctx.D, "dev27wt"), os.path.join(ctx.D, "pos27wt")]
    out = []
    for c in cands:
        if c not in out and os.path.isfile(os.path.join(c, "tools/pancake/abtest.py")):
            out.append(c)
    return out


def spec_findings(ctx, spec_path, tree, tier, is102, before, script_text, res, rd=False, proc_root=False):
    try:
        spec = json.load(open(spec_path, encoding="utf-8"))
    except Exception as e:
        res.add("FAIL", "spec %s is not valid JSON: %s" % (os.path.basename(spec_path), e))
        return
    sn = os.path.basename(spec_path)
    base = spec.get("base", "")
    if not base:
        res.add("FAIL", "spec %s has no \"base\"" % sn)
    elif tree:
        bp = base if os.path.isabs(base) else os.path.join(tree, base)
        if not os.path.exists(bp):
            elsewhere = [os.path.basename(w) for w in sorted(glob.glob(os.path.join(ctx.D, "*wt"))) if os.path.exists(os.path.join(w, base))]
            selfcopy = False
            bn = os.path.basename(base)
            names = [bn] + re.findall(r"""(\w+)=["']?[^\n]*%s""" % re.escape(bn), script_text)
            for ln in script_text.splitlines():
                if re.search(r"\bcp\b", ln) and any(n in ln or ("$" + n) in ln or ("${" + n + "}") in ln for n in names):
                    selfcopy = True
            lvl = "WARN" if selfcopy else "FAIL"
            res.add(lvl, "spec %s: base preset %s missing in tree %s%s%s" % (sn, base, os.path.basename(tree),
                    (" (present in: %s)" % ",".join(elsewhere)) if elsewhere else "", " - the script copies it itself (UNVERIFIED that the source exists)" if selfcopy else ""))
    arms = spec.get("arms") or {}
    if not arms:
        res.add("FAIL", "spec %s has no arms" % sn)
    for an, ar in arms.items():
        exe = ar.get("exe") if isinstance(ar, dict) else None
        if exe and os.path.isabs(exe) and not os.path.exists(ctx.p(exe)) and not rd:   # rd_run.sh rewrites the exe values of a copy of the spec
            tag = re.search(r"build-([A-Za-z0-9]+(?:-102)?)/", exe)
            mk = [b for b in before if tag and b.endswith(tag.group(1)) and "make" in b]
            res.add("WARN" if mk else "FAIL", "spec %s arm %s: exe %s missing%s" % (sn, an, exe, (" (built by earlier stage %s)" % mk[0]) if mk else ""))
    if spec.get("drift_check") and tier == "confirm":
        res.add("WARN", "spec %s has drift_check but the command uses --tier confirm: the late base arm is ignored (the flag is for --tier screen)" % sn)
    if is102:
        bad, no_root = [], []
        pre_env = {}
        for an, ar in arms.items():
            e = dict(ar.get("env") or {}) if isinstance(ar, dict) else {}
            blob = json.dumps(ar)
            if "core-10.0" in blob or re.search(r"build-(%s)(?!-102)[/\"]" % BUILD_TAGS, blob):
                bad.append(an)
            if e.get("STRATA_ROCM_ROOT", "") != "/opt/rocm/core-10.2" and not pre_env.get("STRATA_ROCM_ROOT"):
                no_root.append(an)
        if tree and base and not os.path.isabs(base):
            try:
                pre_env = (json.load(open(os.path.join(tree, base))).get("env")) or {}
            except Exception:
                pre_env = {}
        no_root = [a for a in no_root if pre_env.get("STRATA_ROCM_ROOT") != "/opt/rocm/core-10.2"]
        if bad and rd:
            res.add("WARN", "spec %s: 10.0 names in arm(s) %s: rd_run.sh / rd_patch.py rewrite them in a COPY at run time (UNVERIFIED here)" % (sn, ",".join(bad[:4])))
        elif bad:
            res.add("FAIL", "spec %s: 10.0 names in arm(s) %s (core-10.0 or a non-102 build dir) in a ROCm 10.2 stage" % (sn, ",".join(bad[:4])))
        if no_root and not (rd or proc_root):
            res.add("FAIL", "spec %s: arm(s) %s have no env STRATA_ROCM_ROOT=/opt/rocm/core-10.2 and the script / env file it sources does not export it (the harness would put core-10.0 first)" % (sn, ",".join(no_root[:4])))
    if ctx.lint and tree and os.path.isfile(os.path.join(tree, "tools/pancake/spec_lint.py")):
        with tempfile.TemporaryDirectory(prefix="pf-lint-") as td:
            with open(os.path.join(td, sn), "w") as f:
                json.dump(spec, f)
            try:
                r = subprocess.run([sys.executable, os.path.join(tree, "tools/pancake/spec_lint.py"), "--dir", td, "--quiet"], capture_output=True, text=True, timeout=120, cwd=tree)
                if r.returncode == 1:
                    res.add("FAIL", "spec_lint: %s" % " | ".join((r.stdout + r.stderr).strip().splitlines()[:3]))
                elif r.returncode == 2:
                    res.add("WARN", "spec_lint usage/read error: %s" % (r.stdout + r.stderr).strip()[:160])
            except (OSError, subprocess.TimeoutExpired) as e:
                res.add("WARN", "spec_lint could not run: %s" % e)


def preflight_one(line, ctx, existing, before, extra_specs=()):
    f = split_line(line)
    if f is None:
        r = R(line.split("|")[0][:40] or "?")
        r.add("FAIL", "not a name|quiet|command line")
        return r
    name, q, cmd = f
    res = R(name)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        res.add("FAIL", "stage name %r has characters outside [A-Za-z0-9._-]" % name)
    if not re.fullmatch(r"\d+", q.strip()):
        res.add("FAIL", "quiet field %r is not an integer" % q)
    if "\r" in line:
        res.add("FAIL", "CR in the stage line (files for the box must be LF)")
    if not cmd.strip():
        res.add("FAIL", "empty command")
    if name in existing:
        res.add("FAIL", "duplicate stage name (already in stages.txt)")
    for ext in (".done", ".failed"):
        if os.path.exists(os.path.join(ctx.state, name + ext)):
            res.add("FAIL", "marker clash: state/%s%s exists: the waiter would treat the stage as already run" % (name, ext))
    for g in GATE:
        if g in line:
            res.add("FAIL", "gate word '%s' in the stage LINE (the waiter's busy pattern matches command lines: put it in a script)" % g)
    tokens = sh_tokens(cmd)
    env = env_assignments(tokens)
    build, inner = unwrap_rd(tokens)
    tag = ""
    is102 = "core-10.2" in cmd or "-102" in cmd
    if build is not None:
        m = re.fullmatch(r"build-(\w+)-102", build)
        if not m:
            res.add("FAIL", "rd_run.sh target '%s' is not a build-*-102 dir (ROCm 10.2 only: 10.0 builds must not produce a result)" % build)
        else:
            tag = "%s-102" % m.group(1)
            is102 = True
            if env.get("RD_STAGE") and env["RD_STAGE"] != name:
                res.add("WARN", "RD_STAGE=%s differs from the stage name %s (result / proof file names follow RD_STAGE)" % (env["RD_STAGE"], name))
            exe = os.path.join(ctx.D, build, "strata")
            mk = "nbmake-" + tag
            if not os.path.exists(exe) and mk not in before:
                res.add("FAIL", "target binary %s missing and its build stage %s is not earlier in the queue" % (build + "/strata", mk))
            envf = os.path.join(ctx.D, "env-%s.sh" % tag)
            if not os.path.exists(envf) and "nbprep102" not in before and mk not in before:
                res.add("FAIL", "env-%s.sh missing and no earlier stage (nbprep102 / %s) writes it" % (tag, mk))
            rcf = os.path.join(ctx.results, "nbmake-%s.rc" % tag)
            if os.path.exists(rcf):
                if read_text(rcf).strip() != "0":
                    res.add("FAIL", "results/nbmake-%s.rc is %r: rd_run.sh refuses a build that is not rc 0" % (tag, read_text(rcf).strip()))
            elif mk not in before:
                res.add("FAIL", "results/nbmake-%s.rc missing and stage %s is not earlier in the queue (order dependency)" % (tag, mk))
    if is102 and re.search(r"core-10\.0", cmd):
        res.add("FAIL", "core-10.0 named in a ROCm 10.2 stage line")
    if is102 and build is None and re.search(r"build-(%s)(?!-102)(?![A-Za-z0-9_-])" % BUILD_TAGS, cmd):
        res.add("FAIL", "a 10.0 build dir name in a ROCm 10.2 stage line")
    # ---- paths named by the line
    scripts, pylist = [], []
    for path, role in cmd_paths(cmd):
        lp = ctx.p(path)
        if role in ("redirect", "dst"):
            continue
        if role == "cd":
            if not os.path.isdir(lp):
                res.add("FAIL", "cd target %s does not exist" % path)
            continue
        if "/results/" in path or "/out/" in path or "/state/" in path or "/tmp/" in path:
            continue
        if path.endswith("/strata"):
            if not os.path.exists(lp):
                mm = re.search(r"build-([A-Za-z0-9]+(?:-102)?)/", path)
                mk = [b for b in before if mm and b.endswith(mm.group(1)) and "make" in b]
                res.add("WARN" if mk else "FAIL", "executable %s missing%s" % (path, (" (built by earlier stage %s)" % mk[0]) if mk else ""))
            continue
        if path.endswith(FILE_EXT):
            if not os.path.isfile(lp):
                res.add("FAIL", "missing file %s" % path)
            elif path.endswith(".sh"):
                scripts.append(lp)
            elif path.endswith(".py"):
                pylist.append(lp)
    # ---- scripts: LF, sh -n, children, py_compile of the generators they name
    texts = {}
    todo = list(scripts)
    seen = set()
    while todo:
        s = todo.pop(0)
        if s in seen:
            continue
        seen.add(s)
        raw = open(s, "rb").read()
        if b"\r" in raw:
            res.add("FAIL", "CR in script %s (files for the box must be LF)" % os.path.basename(s))
        ok, err = sh_n(s)
        if ok is False:
            res.add("FAIL", "sh -n %s: %s" % (os.path.basename(s), " / ".join(err)))
        texts[s] = raw.decode("utf-8", "replace")
        for k in source_children(ctx, s, texts[s]):
            todo.append(k)
    for s, t in list(texts.items()):
        for m in re.finditer(r"""([A-Za-z0-9_.-]+\.py)\b""", t):
            for base in (os.path.dirname(s), os.path.dirname(os.path.dirname(s)), ctx.D):
                c = os.path.join(base, m.group(1))
                if os.path.isfile(c) and c not in pylist and c != s:
                    pylist.append(c)
                    break
    for py in pylist:
        if "\r" in read_text(py):
            res.add("FAIL", "CR in %s (LF only)" % os.path.basename(py))
        try:
            compile(read_text(py), py, "exec")
        except SyntaxError as e:
            res.add("FAIL", "python syntax %s:%s: %s" % (os.path.basename(py), e.lineno, e.msg))
        except Exception as e:
            res.add("WARN", "python compile %s: %s" % (os.path.basename(py), e))
    alltext = "\n".join(texts.values())
    # ---- order dependencies: cat results/X.rc
    tvars = {"TAG": tag, "BASE": tag[:-4] if tag.endswith("-102") else tag, "ST": name, "STAGE": name}
    for m in re.finditer(r"""cat\s+["']?\$\{?(?:R|RES|RESULTS)\}?/([A-Za-z0-9_.${}-]+?)\.rc\b""", alltext):
        nm = m.group(1)
        nm = re.sub(r"\$\{?(\w+)\}?", lambda mm: tvars.get(mm.group(1), "?"), nm)
        if "?" in nm:
            continue
        rcf = os.path.join(ctx.results, nm + ".rc")
        if os.path.exists(rcf):
            if read_text(rcf).strip() != "0" and nm != name:
                res.add("WARN", "script gates on results/%s.rc which is %r now (the stage may refuse)" % (nm, read_text(rcf).strip()))
        elif nm not in before and nm != name:
            res.add("FAIL", "script reads results/%s.rc: no such file and stage %s is not earlier in the queue (order dependency)" % (nm, nm))
    # ---- results-file clash
    toks_plain = [t for t in inner if re.fullmatch(r"[A-Za-z0-9._-]+", t)]
    vals = {name, env.get("RD_LABEL", name)} | set(toks_plain) | {re.sub(r"^nb", "", name)}
    pref = set(re.findall(r"""\$\{?R\}?/([A-Za-z0-9_-]*)\$\{?\w+\}?\.jsonl""", alltext))
    exist = []
    for v in vals:
        for p in {""} | pref:
            for ext in (".jsonl",):
                fp = os.path.join(ctx.results, p + v + ext)
                if os.path.isfile(fp) and os.path.getsize(fp) > 0:
                    exist.append(os.path.basename(fp))
    if exist:
        refuses = re.search(r"exists \(never overwritten|jsonl exists|never overwritten", alltext) is not None
        moves = re.search(r"mv\s+\"?\$R/[^\n]*jsonl[^\n]*partial|mv\s+\"?\$\{?R\}?/[^\n]*\.jsonl", alltext) is not None
        mv_rd = re.search(r"results/rd-old|rd-old", alltext) is not None
        rdl = env.get("RD_LABEL", "")
        rd_moves = bool(build) and bool(rdl) and "rd-old" in read_text(os.path.join(ctx.D, "nb102", "rd_run.sh")) and all(e.startswith(rdl + ".") for e in exist)
        if rd_moves:
            res.add("WARN", "results file(s) %s exist from an earlier run: rd_run.sh (RD_LABEL=%s) moves every %s.* aside to results/rd-old/ (nothing deleted) before the run" % (",".join(sorted(set(exist))[:3]), rdl, rdl))
        elif moves:
            res.add("WARN", "results file(s) %s exist: the script moves an existing jsonl aside (partial-<stamp>)" % ",".join(sorted(set(exist))[:3]))
        elif refuses:
            res.add("FAIL", "results file(s) %s exist and the script refuses to overwrite (rc 2): move them aside first (by hand, never deleted)" % ",".join(sorted(set(exist))[:3]))
        else:
            res.add("WARN", "results file(s) %s exist; the script's overwrite rule was not found in its text (UNVERIFIED)" % ",".join(sorted(set(exist))[:3]))
    # ---- disk floor
    declared = [int(x) for x in re.findall(r"need_(?:floor|free|nvme)\b[^\n]*?\b(\d{2,3})\b", alltext)] + [int(x) for x in re.findall(r"FLOOR=\$\{\w+:-(\d+)\}", alltext)] + \
               [int(x) for x in re.findall(r"free_gib[^\n]*-ge\s+(\d{2,3})", alltext)]
    floor = max(declared) if declared else None
    big = 0
    if re.search(r"\b(cp|mv|rsync)\b", cmd + alltext):
        for path, role in cmd_paths(cmd):
            lp = ctx.p(path)
            if role == "src" and os.path.isfile(lp):
                try:
                    big += os.path.getsize(lp)
                except OSError:
                    pass
    free = df_free_gib(ctx, ctx.D if os.path.isdir(ctx.D) else "/")
    if floor and free is not None:
        if free < floor:
            res.add("FAIL", "free space %.0f GiB is below the stage's declared floor %d GiB (it would refuse, rc 3)" % (free, floor))
        elif big and free - big / 2 ** 30 < floor:
            res.add("FAIL", "copying %.1f GiB would leave %.0f GiB < the floor %d GiB" % (big / 2 ** 30, free - big / 2 ** 30, floor))
    # ---- harness argument check + spec checks
    ab_tree_base = tag[:-4] if tag.endswith("-102") else ""
    trees = find_trees(ctx, "\n".join([cmd, alltext]), ab_tree_base)
    n_cmds = 0
    tiers = set()
    for s, t in texts.items():
        for no, argv, notes in H.extract_commands(t):
            n_cmds += 1
            if not trees:
                res.add("WARN", "%s:%d abtest invocation but no harness tree with tools/pancake/abtest.py found (UNVERIFIED arguments)" % (os.path.basename(s), no))
                continue
            st, msg, ns = H.check_args(os.path.join(trees[0], "tools/pancake/abtest.py"), argv or ["spec.json"])
            where = "%s:%d (tree %s)" % (os.path.basename(s), no, os.path.basename(trees[0]))
            if st == "FAIL":
                res.add("FAIL", "harness rejects the arguments at %s: %s" % (where, msg))
            elif st == "UNKNOWN":
                res.add("WARN", "harness argument check unavailable at %s: %s" % (where, msg))
            else:
                tiers.add(ns.get("tier"))
                if is102 and "def rocm_root_for_config" not in read_text(os.path.join(trees[0], "tools/pancake/abtest.py")):
                    res.add("FAIL", "tree %s harness lacks the STRATA_ROCM_ROOT patch (every arm would run on the 10.0 runtime): stage nbprep102 / harn102.py first" % os.path.basename(trees[0]))
            for n in notes:
                res.add("WARN", "%s: %s" % (where, n))
    # specs the line / script directories name
    spec_files = list(extra_specs)
    cand_dirs = {os.path.dirname(s) for s in texts} | {os.path.dirname(p) for p in pylist}
    for t in toks_plain + [t for t in inner if "/" not in t]:
        for d in list(cand_dirs):
            for c in (os.path.join(d, "specs", t), os.path.join(d, "specs", t + ".json"), os.path.join(d, t + ".json")):
                if os.path.isfile(c) and c.endswith(".json") and c not in spec_files:
                    spec_files.append(c)
    for path, role in cmd_paths(cmd):
        lp = ctx.p(path)
        if path.endswith(".json") and role == "src" and os.path.isfile(lp) and lp not in spec_files:
            spec_files.append(lp)
    for sp in spec_files:
        try:
            d = json.load(open(sp, encoding="utf-8"))
        except Exception:
            d = {}
        if isinstance(d, dict) and "arms" in d:
            spec_findings(ctx, sp, trees[0] if trees else None, sorted(tiers)[0] if len(tiers) == 1 else None, is102, before, alltext, res, rd=build is not None,
                          proc_root=bool(re.search(r"STRATA_ROCM_ROOT=[\"']?/opt/rocm/core-10\.2", alltext)))
    if not res.items:
        res.add("PASS", "ok (%d script(s), %d harness invocation(s) checked)" % (len(texts), n_cmds))
    return res


def run(args):
    ctx = Ctx(args)
    existing_lines = read_lines(ctx.stages) if os.path.exists(ctx.stages) else []
    real = real_lines(existing_lines)
    names_existing = [split_line(l)[0] for l in real if split_line(l)]
    cands = []
    for l in args.line or []:
        cands.append(l)
    if args.cands:
        cands += real_lines(read_lines(args.cands))
    if args.diff:
        old = {split_line(l)[0] for l in real_lines(read_lines(args.diff[0])) if split_line(l)}
        new = real_lines(read_lines(args.diff[1]))
        cands += [l for l in new if split_line(l) and split_line(l)[0] not in old]
        names_existing = list(old)
        real = real_lines(read_lines(args.diff[0]))
        names_existing = [split_line(l)[0] for l in real if split_line(l)]
    queue_mode = args.queue
    results = []
    if queue_mode:
        started = [split_line(l)[0] for l in real if split_line(l)]
        pos = 0
        for i, l in enumerate(real):
            if args.frm and split_line(l) and split_line(l)[0] == args.frm:
                pos = i
        todo = real[pos:] if args.frm else real
        for l in todo:
            sp = split_line(l)
            if not sp:
                continue
            i = real.index(l)
            if os.path.exists(os.path.join(ctx.state, sp[0] + ".done")) or os.path.exists(os.path.join(ctx.state, sp[0] + ".failed")):
                r = R(sp[0])
                r.add("SKIP", "marker present (already run)")
                results.append(r)
                continue
            before = {split_line(x)[0] for x in real[:i] if split_line(x)}
            ex = set(names_existing) - {sp[0]}
            # a stage already in the queue: duplicate / marker rules do not apply to itself
            r = preflight_one(l, ctx, ex, before, args.spec or ())
            results.append(r)
    else:
        if args.position and args.position != "end":
            pi = next((i for i, l in enumerate(real) if split_line(l) and split_line(l)[0] == args.position), None)
            if pi is None:
                print("pf_stage: --position %s is not a stage name of %s" % (args.position, ctx.stages), file=sys.stderr)
                return 2
            before0 = {split_line(x)[0] for x in real[:pi + 1] if split_line(x)}
        else:
            before0 = {split_line(x)[0] for x in real if split_line(x)}
        seen_c = []
        for l in cands:
            sp = split_line(l)
            before = set(before0) | set(seen_c)
            r = preflight_one(l, ctx, set(names_existing) | {n for n in seen_c}, before, args.spec or ())
            results.append(r)
            if sp:
                seen_c.append(sp[0])
        # duplicates inside the candidate list itself are caught above (name in seen_c is passed as existing)
    out = []
    for r in results:
        txt = "; ".join(m for _, m in r.items) if r.level != "PASS" or args.v else "ok"
        if r.level == "PASS" and not args.v:
            txt = r.items[0][1] if r.items else "ok"
        out.append((r.level, r.name, txt))
        print("%s %s: %s" % (r.level, r.name, txt))
    nf = sum(1 for l, _, _ in out if l == "FAIL")
    print("pf_stage: %d stage(s): %d PASS, %d WARN, %d FAIL, %d SKIP" % (len(out), sum(l == "PASS" for l, _, _ in out), sum(l == "WARN" for l, _, _ in out), nf, sum(l == "SKIP" for l, _, _ in out)))
    if args.json:
        json.dump([{"name": n, "level": l, "reasons": [m for lv, m in r.items]} for (l, n, _), r in zip(out, results)], open(args.json, "w"), indent=1)
    return 1 if nf else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--line", action="append")
    ap.add_argument("--cands")
    ap.add_argument("--diff", nargs=2, metavar=("OLD", "NEW"))
    ap.add_argument("--queue", action="store_true")
    ap.add_argument("--from", dest="frm")
    ap.add_argument("--position")
    ap.add_argument("--d")
    ap.add_argument("--stages")
    ap.add_argument("--tree")
    ap.add_argument("--spec", action="append")
    ap.add_argument("--free-gib", type=float)
    ap.add_argument("--logical-root")
    ap.add_argument("--map", action="append", help="FROM=TO path mirror for paths outside leads-test (PC-side run against a read-only copy of box files; never needed on the box)")
    ap.add_argument("--no-lint", action="store_true")
    ap.add_argument("--run-check", action="store_true", help="reserved: run a script's own --check mode (writes that script's logs); not implemented in this version, see README UNVERIFIED")
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    if not (a.line or a.cands or a.diff or a.queue):
        ap.print_help()
        return 2
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
