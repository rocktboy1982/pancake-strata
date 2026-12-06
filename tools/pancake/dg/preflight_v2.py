#!/usr/bin/env python3
"""preflight_v2.py - L0 STATIC PREFLIGHT of a feature card (testing v2).  No GPU, no engine start, no write outside --json / a temp dir, reads files only, stdlib only.

    python3 preflight_v2.py CARD.json --box D [--map FROM=TO ...] [--logs DIR] [--facts FILE] [--stages FILE] [--shim PROFILE] [--json OUT] [-v]
    python3 preflight_v2.py selftest

  --box D      the leads-test directory of the box (the card's relative paths resolve against it; default the box path).  On the PC a mirror directory.
  --map F=T    path prefix mapping for absolute card paths (box absolute path F lives under local T), repeatable; D itself is mapped automatically.
  --logs DIR   where the known-good engine logs named in card.preflight.log_samples live (default D/results).
  --facts FILE JSON {"nvme_free_gib", "mem_available_gib", "hdd_prefixes", "realpaths": {path: realpath}}: replaces the live statvfs / meminfo / realpath (tests, PC runs).
  --stages F   the live queue file: duplicate names, done/failed markers, edit lock (default none).
  --shim P     shim profile of the stage runner: none | rd102-1205 (rd_patch copies, literal env-p24) | rd102-failfast (+ default-form env paths + sitecustomize Popen rewrite); default = the card's preflight.stage.shim.
Output: one line per check: PASS|WARN|FAIL|SKIP <check> [arm]: evidence.  Exit 0 = no FAIL, 1 = FAIL, 2 = usage.  Library: run(card, env) -> [Finding], Env(...).
Budget: reads the card, the named scripts / presets / env files / logs and (for the env-read check) the engine sources named by card.engine.src_dirs (else the binary): < 2 min on the box (measured on the PC: see selftest).

CHECKS (id: the void class of 2026-12-05/06 it catches; the backtest in BACKTEST.txt replays them on the saved inputs):
  card          schema + semantic rules (card.py)                                        files        exe / pack / preset / env file / harness tree / tuning table exist
  python        interpreter of the harness (ABTEST_PYTHON of the env file, else tree/.venv) exists   [pfnoise rc 5: no PF_ENVF, dev27wt has no .venv]
  storage       files on the NVMe, not a symlink into the HDD (unless hdd_ok); nvme floor; shard return headroom   [nbtlret2 25 GiB floor]
  rocm          10.0 paths in every file the stage reaches (scripts, sourced env files, default-form ${X_ENVFILE:-...}, hard-coded tool paths, preset lib_dirs), classified by the shim profile; mixed 10.0/10.2 census
  tuning_key    preset / arm STRATA_HIPBLASLT_TUNING table key vs the card's hipblaslt_key  [stale 100401 table: gp-q20-qg2]
  env_read      every STRATA_* name an arm sets is read by the ENGINE (src_dirs or binary), not only by a python launcher / the register   [q2hpwr STRATA_GPU_POWER_PROFILE]
  proofs        every proof regex matches the known-good log of that build and arm; a candidate proof must not match the base log   [stale 'strata-q36: tier']
  post_check    post-check file is written by the named writer; a post-check log line occurs in a known-good log of the build   [q2hpwr/q2hlook/q2hprof false post-checks]
  dirsize       rd_run copies the script directory: files / bytes vs the limits (600 files / 40 MB), $D/<dir> references   [ftval1 hl/ 1965 files, llama-vk 8867 files]
  shim          build name accepted by the rd_run shim (three 10.2 names)                regime       cold-prefill floor vs the measured default speed   [Ornith floor 100 vs 74-82]
  results       result files of the label exist (never overwritten) and the runner moves them aside   [nbtrio-iq2xs 2nd/3rd, nbs1-pwr2, nbcl-pass]
  presets       presets the stage installs into the tree: destination exists and differs   [nbs1-q36fl / res / nbq36pf27-orn preset conflict]
  memory        hugepage pool vs the capped.sh WAIT_GIB the quality step waits for       [mempol P2 vs quality gate]
  harness_args  --tier screen with --outlier robust / --block in a reached script          [nb_trio.sh screen-outlier bug]
  gate_words    gate words in the compiled stage line                                     crlf         CR in LF-only files (.sh .py)
  queue         duplicate stage name / done-failed marker / edit lock (needs --stages)    spec_lint    the repo spec_lint on the compiled spec (when the tree has it)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import card as C   # noqa: E402

BOX_D = "/home/dan/clone-of-d/pancake-box/leads-test"
GATE_WORDS = ["abtest", "strata", "ctest", "ninja", "cmake", "clang", "bench-", "quality_gate", "server.py", "force_check", "replay_turns", "build.sh", "smoke.py", "task_gate"]
SHIM_BUILDS = ("build-pos27-102", "build-dev27-102", "build-up27-102")
RD_MAXFILES, RD_MAXBYTES = 600, 40 * 1024 * 1024
RD_SKIP_TOP = {"results", "tmp", "out", "state", "wt", "bin", "rd", "nb", "models", "packs", "llama-vk"}
OLD_ROCM = re.compile(r"/opt/rocm/core-10\.0|rocm-10\.0")
NEW_ROCM = re.compile(r"/opt/rocm/core-10\.2|rocm-10\.2")
SRC_EXT = (".c", ".cc", ".cpp", ".cu", ".cuh", ".hip", ".h", ".hpp", ".inc", ".def")
ENV_NAME = re.compile(rb"STRATA_[A-Z0-9_]+")
ORDER = {"PASS": 0, "SKIP": 0, "WARN": 1, "FAIL": 2}


class Finding:
    def __init__(self, check, level, msg, arm=None):
        self.check, self.level, self.msg, self.arm = check, level, msg, arm

    def line(self):
        return "%-4s %s%s: %s" % (self.level, self.check, " [%s]" % self.arm if self.arm else "", self.msg)

    def as_dict(self):
        return {"check": self.check, "level": self.level, "arm": self.arm, "evidence": self.msg}


class Env:
    """The world a preflight reads: a directory tree (box or mirror), the known-good logs, and the box facts (live or injected)."""

    def __init__(self, d=BOX_D, maps=(), logs=None, facts=None, stages=None, shim=None, canonical=BOX_D, edit_lock=None):
        self.d = d.rstrip("/\\")
        self.canonical = canonical
        self.maps = [(f.rstrip("/"), t.rstrip("/\\")) for f, t in maps]
        if self.d != canonical:
            self.maps.append((canonical, self.d))
        self.logs = logs or os.path.join(self.d, "results")
        self.facts = facts
        self.stages = stages
        self.shim = shim
        self.edit_lock = edit_lock or os.path.join(self.d, "state", "EDIT_LOCK")
        self.rd_skip_top = set(RD_SKIP_TOP)
        self.no_effect = {}
        self._names = {}

    def p(self, path):
        if path is None:
            return None
        if not (path.startswith("/") or os.path.isabs(path) or re.match(r"^[A-Za-z]:[\/]", path)):
            path = self.canonical + "/" + path.replace("\\", "/")          # card-relative = relative to the box's leads-test dir; maps then redirect it
        for f, t in self.maps:
            if path == f or path.startswith(f + "/"):
                return t + path[len(f):]
        if os.path.isabs(path) or re.match(r"^[A-Za-z]:[\\/]", path):
            return path
        return os.path.join(self.d, path)

    def fact(self, key, default=None):
        if self.facts and key in self.facts:
            return self.facts[key]
        return default

    def nvme_free_gib(self):
        v = self.fact("nvme_free_gib")
        if v is not None:
            return float(v)
        try:
            s = os.statvfs(self.d)
            return s.f_bavail * s.f_frsize / 2.0 ** 30
        except (OSError, AttributeError):
            return None

    def mem_available_gib(self):
        v = self.fact("mem_available_gib")
        if v is not None:
            return float(v)
        try:
            for l in open("/proc/meminfo"):
                if l.startswith("MemAvailable:"):
                    return int(l.split()[1]) / 2.0 ** 20
        except OSError:
            pass
        return None

    def realpath(self, path):
        rp = self.fact("realpaths", {}).get(path) if self.facts else None
        return rp or os.path.realpath(self.p(path))

    def on_hdd(self, path):
        pre = (self.facts or {}).get("hdd_prefixes", ["/mnt/hdd"])
        rp = self.realpath(path)
        return any(rp.startswith(x) for x in pre), rp

    def read(self, path, limit=4 << 20):
        try:
            with open(self.p(path), "rb") as fh:
                return fh.read(limit).decode("utf-8", "replace")
        except OSError:
            return None

    def engine_env_names(self, src_dirs, exe):
        """set of STRATA_* names mentioned in the engine C/C++/HIP sources (or, without sources, the binary's strings).  One pass, cached."""
        key = (tuple(src_dirs or ()), exe)
        if key in self._names:
            return self._names[key]
        names, how = set(), None
        for sd in src_dirs or ():
            root = self.p(sd)
            if os.path.isdir(root):
                how = how or "sources"
                for dp, dn, fn in os.walk(root):
                    dn[:] = [x for x in dn if x not in (".git", "build")]
                    for f in fn:
                        if f.endswith(SRC_EXT):
                            try:
                                with open(os.path.join(dp, f), "rb") as fh:
                                    t = fh.read(2 << 20)
                            except OSError:
                                continue
                            for m in ENV_NAME.finditer(t):
                                nm = m.group().decode()
                                names.add(nm)
                                ls, le = t.rfind(b"\n", 0, m.start()) + 1, t.find(b"\n", m.end())
                                if nm not in self.no_effect and b"has no effect in this" in t[ls: le if le >= 0 else len(t)]:
                                    self.no_effect[nm] = os.path.relpath(os.path.join(dp, f), root).replace("\\", "/")
        if how is None and exe and os.path.isfile(self.p(exe)):
            how = "binary"
            tail = b""
            with open(self.p(exe), "rb") as fh:
                while True:
                    ch = fh.read(32 << 20)
                    if not ch:
                        break
                    names.update(m.decode() for m in ENV_NAME.findall(tail + ch))
                    tail = ch[-80:]
        self._names[key] = (names, how)
        return names, how


def _walk_files(root, exts=None, limit=200000):
    n = 0
    for dp, dn, fn in os.walk(root):
        dn[:] = [x for x in dn if x != ".git"]
        for f in fn:
            if exts is None or f.endswith(exts):
                n += 1
                if n > limit:
                    return
                yield os.path.join(dp, f)


def _strip_comments(text, name):
    if name.endswith((".sh", ".py")):
        return "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
    return text


SOURCE_RE = re.compile(r"""(?:^|[;&|\s])(?:\.|source)\s+["']?([^"'\s;]+)""")
DEFAULT_RE = re.compile(r"""\$\{([A-Z0-9_]+):-([^}"']*)\}""")


def reach(card, env):
    """files the stage reaches: card.preflight.reach + env file + preset + the tool files of the harness tree, plus `. file` / source / ${VAR:-file} children (2 levels).
    returns {path: {'text': str, 'via': str}} (box-relative or absolute names as written)."""
    pf = card["preflight"]
    out = {}
    queue = []
    tree = pf.get("harness_tree")
    for r in pf.get("reach", []):
        queue.append((r, "card.reach", 0))
    if pf.get("env_file"):
        queue.append((pf["env_file"], "card.env_file", 0))
    if pf.get("preset") and tree:
        queue.append((tree + "/" + pf["preset"], "card.preset", 0))
    if tree:
        for t in ("tools/pancake/abtest.py", "tools/pancake/quality_gate.py", "terminal/tools/force_check.py"):
            queue.append((tree + "/" + t, "harness tree tool", 0))
    seen = set()
    while queue:
        path, via, depth = queue.pop(0)
        if path in seen:
            continue
        seen.add(path)
        text = env.read(path)
        if text is None:
            continue
        out[path] = {"text": text, "via": via}
        if depth >= 2 or not path.endswith(".sh"):
            continue
        body = _strip_comments(text, path)
        for m in SOURCE_RE.finditer(body):
            ref = m.group(1)
            ref = ref.replace("$D", BOX_D).replace("${D}", BOX_D)
            if re.search(r"\.(sh|env)$", ref) and "$" not in ref:
                queue.append((ref, "sourced by " + path, depth + 1))
        stage_env = (pf.get("stage") or {}).get("env") or {}
        for m in DEFAULT_RE.finditer(body):
            if m.group(1) in stage_env:                        # the stage line sets the variable: the default is not used
                queue.append((stage_env[m.group(1)] if stage_env[m.group(1)].startswith("/") else BOX_D + "/" + stage_env[m.group(1)], "set on the stage line as %s" % m.group(1), depth + 1))
                continue
            if m.group(2).endswith(".sh"):
                queue.append((m.group(2).replace("$D", BOX_D), "default form ${%s:-...} in %s" % (m.group(1), path), depth + 1))
    return out


ROCM_KEYS = ("lib_dirs", "env", "ROCM_PATH", "HIP_PATH", "LD_LIBRARY_PATH", "STRATA_ROCM_ROOT")


def json_rocm_hits(text, rx):
    """matches of rx inside the values of rocm-carrying keys of a JSON text (notes / prose are not counted)."""
    try:
        d = json.loads(text)
    except ValueError:
        return len(rx.findall(text))
    n = 0

    def walk(v, hot):
        nonlocal n
        if isinstance(v, dict):
            for k, x in v.items():
                walk(x, hot or k in ROCM_KEYS)
        elif isinstance(v, list):
            for x in v:
                walk(x, hot)
        elif isinstance(v, str) and hot:
            n += len(rx.findall(v))
    walk(d, False)
    return n


def shim_covers(profile, kind):
    """kind: literal_env | default_env | text_copy | wt_python | json_libdirs | tuning."""
    cov = {"none": set(),
           "rd102-1205": {"literal_env", "text_copy"},
           "rd102-failfast": {"literal_env", "text_copy", "default_env", "wt_python", "json_libdirs", "tuning"}}
    return kind in cov.get(profile, set())


# ============================================================================================ the checks
def chk_card(card, env, F):
    errs = C.validate(card)
    F.append(Finding("card", "FAIL" if errs else "PASS", ("; ".join(errs[:5])) if errs else "schema + semantic rules ok (%s, %d arms)" % (card["id"], len(card["arms"]))))


def chk_files(card, env, F):
    pf, eng = card["preflight"], card["engine"]
    miss, ok = [], 0
    items = [("engine exe", eng["exe"]), ("model pack", card["model"]["pack"])]
    tree = pf.get("harness_tree")
    if tree:
        items.append(("harness tree", tree))
        if pf.get("preset"):
            items.append(("preset", tree + "/" + pf["preset"]))
    if pf.get("env_file"):
        items.append(("env file", pf["env_file"]))
    for what, path in items:
        lp = env.p(path)
        if os.path.exists(lp):
            ok += 1
        else:
            miss.append("%s %s" % (what, path))
    # tuning table named by the preset / arms
    F.append(Finding("files", "FAIL" if miss else "PASS", ("missing: " + "; ".join(miss)) if miss else "%d required files exist (exe, pack, preset, env file, tree)" % ok))


TABLE_RE = re.compile(r"hipblaslt-(\d+)\.txt")


def _preset_json(card, env):
    pf = card["preflight"]
    if not (pf.get("preset") and pf.get("harness_tree")):
        return None, None
    path = pf["harness_tree"] + "/" + pf["preset"]
    t = env.read(path)
    if t is None:
        return None, path
    try:
        return json.loads(t), path
    except ValueError:
        return None, path


def chk_python(card, env, F):
    pf = card["preflight"]
    tree = pf.get("harness_tree")
    if not tree:
        F.append(Finding("python", "SKIP", "no harness tree in the card"))
        return
    py = None
    src = None
    if pf.get("env_file"):
        t = env.read(pf["env_file"]) or ""
        m = re.search(r"ABTEST_PYTHON=([^\s\"';]+)", t)
        if m:
            py, src = m.group(1).replace("$D", BOX_D), "ABTEST_PYTHON of %s" % pf["env_file"]
    if py is None:
        py, src = "%s/%s/.venv/bin/python" % (BOX_D, tree), "default interpreter %s/.venv/bin/python (the card names no env file with ABTEST_PYTHON)" % tree
    ok = os.path.exists(env.p(py))
    F.append(Finding("python", "PASS" if ok else "FAIL", "%s: %s %s" % (src, py, "exists" if ok else "does NOT exist (the harness cannot start the server: 'No such file or directory')")))


def chk_storage(card, env, F):
    st = card["preflight"].get("storage") or {}
    floor = st.get("nvme_floor_gib", 25)
    free = env.nvme_free_gib()
    for f in st.get("files", []):
        lp = env.p(f["path"])
        if not os.path.exists(lp):
            continue                                        # existence is the 'files' check
        hdd, rp = env.on_hdd(f["path"])
        if hdd and not f.get("hdd_ok"):
            F.append(Finding("storage", "FAIL", "%s resolves to %s (HDD) but the card needs the NVMe" % (os.path.basename(f["path"]), rp)))
        elif hdd:
            F.append(Finding("storage", "WARN", "%s is on the HDD (%s): the first start is a cold read (~175 s MEASURED on Q6_K_XL, tfa-q36q6)" % (os.path.basename(f["path"]), rp)))
        else:
            F.append(Finding("storage", "PASS", "%s on the NVMe" % os.path.basename(f["path"])))
    if free is None:
        F.append(Finding("storage", "SKIP", "no free-space reading"))
        return
    shard = st.get("shard")
    if shard:
        present = os.path.exists(env.p(shard["nvme_path"])) and not env.on_hdd(shard["nvme_path"])[0]
        if present:
            F.append(Finding("storage", "PASS", "shard %s is on the NVMe" % os.path.basename(shard["nvme_path"])))
        else:
            left = free - shard["size_gib"]
            F.append(Finding("storage", "FAIL" if left < floor else "PASS",
                             "shard %s is parked: its return copies %.1f GiB, leaving %.1f GiB free of %.1f (floor %.0f GiB)%s" % (
                                 os.path.basename(shard["nvme_path"]), shard["size_gib"], left, free, floor, "" if left >= floor else ": the return is refused")))
    F.append(Finding("storage", "FAIL" if free < floor else "PASS", "NVMe free %.1f GiB vs floor %.0f GiB" % (free, floor)))


def chk_rocm(card, env, F):
    pf = card["preflight"]
    prof = env.shim or (pf.get("stage") or {}).get("shim", "none")
    files = reach(card, env)
    old_total = new_total = 0
    problems, covered = [], []
    default_form = {}
    for path, info in files.items():
        raw = info["text"]
        body = _strip_comments(raw, path)
        if path.endswith(".json"):
            n_old, n_new = json_rocm_hits(raw, OLD_ROCM), json_rocm_hits(raw, NEW_ROCM)
        else:
            n_old, n_new = len(OLD_ROCM.findall(body)), len(NEW_ROCM.findall(body))
        old_total += n_old
        new_total += n_new
        if not n_old:
            continue
        via = info["via"]
        if path.endswith(".json"):
            kind = "json_libdirs"
        elif "default form" in via:
            kind = "default_env"
        elif "/tools/pancake/" in path or path.startswith(pf.get("harness_tree", "~~") + "/"):
            kind = "wt_python"
        elif "sourced by" in via or via == "card.env_file":
            kind = "literal_env"
        else:
            kind = "text_copy"
        line = next((i + 1 for i, l in enumerate(raw.splitlines()) if OLD_ROCM.search(l) and not l.lstrip().startswith("#")), 0)
        if kind == "wt_python" and "STRATA_ROCM_ROOT" in raw and "STRATA_ROCM_ROOT=/opt/rocm/core-10.2" in (env.read(pf.get("env_file") or "") or ""):
            covered.append("%s:%d keeps a 10.0 default but honours STRATA_ROCM_ROOT, which %s sets to core-10.2" % (path, line, pf.get("env_file")))
            continue
        ev = "%s:%d names core-10.0 (%s, reached via %s)" % (path, line, kind, via)
        (covered if shim_covers(prof, kind) else problems).append(ev)
    if problems:
        F.append(Finding("rocm", "FAIL", "%d file(s) the stage reaches still use ROCm 10.0 and shim profile '%s' does not rewrite them: %s" % (len(problems), prof, " | ".join(problems[:4]))))
    elif covered:
        F.append(Finding("rocm", "WARN", "10.0 text in %d file(s) is rewritten at run time by shim '%s' (the end proof RD_PROOF/RT_PROOF decides): %s" % (len(covered), prof, " | ".join(covered[:3]))))
    else:
        F.append(Finding("rocm", "PASS", "no 10.0 path in %d reached files (shim '%s')" % (len(files), prof)))
    if old_total and new_total:
        F.append(Finding("rocm", "WARN" if not problems else "FAIL", "mixed 10.0 / 10.2 census over %d reached files: %d x 10.0, %d x 10.2" % (len(files), old_total, new_total), arm=None))
    else:
        F.append(Finding("rocm", "PASS", "census: %d x 10.0, %d x 10.2 over %d reached files" % (old_total, new_total, len(files))))


def chk_tuning_key(card, env, F):
    key = card["engine"]["hipblaslt_key"]
    prof = env.shim or (card["preflight"].get("stage") or {}).get("shim", "none")
    preset, path = _preset_json(card, env)
    found = []
    if preset:
        t = (preset.get("env") or {}).get("STRATA_HIPBLASLT_TUNING")
        if t:
            found.append(("preset " + path, t))
    for a in card["arms"]:
        t = a["start_env"].get("STRATA_HIPBLASLT_TUNING")
        if t:
            found.append(("arm " + a["name"], t))
    if not found:
        F.append(Finding("tuning_key", "PASS", "no explicit STRATA_HIPBLASLT_TUNING (the engine's packaged table route; proof line 'status=exact key=%s' decides)" % key))
        return
    for where, t in found:
        m = TABLE_RE.search(t)
        if m and m.group(1) != key:
            if shim_covers(prof, "tuning"):
                F.append(Finding("tuning_key", "WARN", "%s names table key %s, runtime key is %s: shim '%s' empties it (packaged table route)" % (where, m.group(1), key, prof)))
            else:
                F.append(Finding("tuning_key", "FAIL", "%s names table key %s but the runtime key is %s: the arm would run on the hipBLASEx fallback (-23..-31%% prefill)" % (where, m.group(1), key)))
        else:
            F.append(Finding("tuning_key", "PASS" if os.path.exists(env.p(t)) else "FAIL", "%s table %s %s" % (where, t, "key matches" if m else "(no key in the name)")))


def chk_env_read(card, env, F):
    eng = card["engine"]
    names, how = env.engine_env_names(eng.get("src_dirs"), eng["exe"])
    if how is None:
        F.append(Finding("env_read", "SKIP", "neither engine sources nor the binary are readable: inert-arm check not possible"))
        return
    tree = card["preflight"].get("harness_tree")
    for a in card["arms"]:
        for k in sorted(a["start_env"]):
            if not k.startswith("STRATA_"):
                continue
            if k in names:
                ne = env.no_effect.get(k) if how == "sources" else None
                if ne:
                    F.append(Finding("env_read", "WARN", "%s is named by the engine but %s says it has no effect in this engine" % (k, ne), arm=a["name"]))
                else:
                    F.append(Finding("env_read", "PASS", "%s is read by the engine (%s)" % (k, how), arm=a["name"]))
                continue
            where = ""
            hv = env.read(tree + "/tools/pancake/abtest.py") if tree else None
            if hv and k.encode().decode() in hv:
                F.append(Finding("env_read", "PASS", "%s is read by the harness (tools/pancake/abtest.py: it selects / passes the runtime for the engine)" % k, arm=a["name"]))
                continue
            if tree:
                hit = _find_name(env, tree, k)
                if hit:
                    where = "; found only in %s (a launcher / register, not the engine: the harness starts the engine directly)" % hit
            F.append(Finding("env_read", "FAIL", "%s is NOT read by the engine (%s scan): the arm is INERT%s" % (k, how, where), arm=a["name"]))
    base = next((a for a in card["arms"] if a["role"] == "base"), None)
    if base:
        for a in card["arms"]:
            if a["role"] != "candidate":
                continue
            diff_env = [k for k, v in a["start_env"].items() if base["start_env"].get(k) != v]
            diff_arg = [k for k, v in a["start_args"].items() if base["start_args"].get(k) != v]
            diff_req = [k for k, v in a["request"].items() if base["request"].get(k) != v]
            hv = env.read(card["preflight"]["harness_tree"] + "/tools/pancake/abtest.py") if card["preflight"].get("harness_tree") else None
            effective = [k for k in diff_env if (k in names and k not in env.no_effect) or (hv and k in hv)] + diff_arg + diff_req
            if not (diff_env or diff_arg or diff_req):
                F.append(Finding("env_read", "FAIL", "arm is identical to the base arm (same start env, args and request overrides): it can only measure noise", arm=a["name"]))
            elif not effective:
                F.append(Finding("env_read", "FAIL", "every difference to the base arm (%s) is read by nothing or has no effect on this build: the arm is INERT" % ", ".join(diff_env), arm=a["name"]))


def _find_name(env, tree, name, subdirs=("terminal", "tools")):
    b = name.encode()
    for sd in subdirs:
        root = env.p(tree + "/" + sd)
        if not os.path.isdir(root):
            continue
        for f in _walk_files(root, (".py", ".json", ".sh")):
            try:
                with open(f, "rb") as fh:
                    if b in fh.read(2 << 20):
                        return os.path.relpath(f, env.p(tree)).replace("\\", "/")
            except OSError:
                pass
    return None


def literal_prefix(rx):
    m = re.match(r"^((?:[A-Za-z0-9_ :=,'/.\-]|\\[().\[\]+*?{}|^$\\])+)", rx)
    s = m.group(1) if m else ""
    return re.sub(r"\\(.)", r"\1", s)


def _near_miss(rx, text):
    lit = literal_prefix(rx)
    for n in (len(lit), 30, 18, 12):
        if n >= 8 and lit[:n]:
            for l in text.splitlines():
                if lit[:n] in l:
                    return l.strip()[:200]
    return None


def chk_proofs(card, env, F):
    samples = card["preflight"].get("log_samples") or {}
    texts = {}
    for arm, rel in samples.items():
        lp = rel if os.path.isabs(rel) else os.path.join(env.logs, rel)
        try:
            with open(lp, errors="replace") as fh:
                texts[arm] = fh.read()
        except OSError:
            F.append(Finding("proofs", "WARN", "known-good log %s is not readable: proof of this arm unverified" % lp, arm=arm))
    if "*" in texts:                                    # one sample of the build stands for every arm without its own
        for a in card["arms"]:
            texts.setdefault(a["name"], texts["*"])
            samples = dict(samples, **{a["name"]: samples["*"]}) if a["name"] not in samples else samples
    base = next((a for a in card["arms"] if a["role"] in ("base", "canary")), None)
    for a in card["arms"]:
        t = texts.get(a["name"])
        if t is None:
            if a["name"] not in samples:
                F.append(Finding("proofs", "WARN", "no known-good log sample for this arm: its %d proof regex(es) are UNVERIFIED (first run of this arm)" % len(a["proof"]), arm=a["name"]))
            continue
        m = re.search(r"engine started: \S*/(build-[a-z0-9]+-102)/", t)
        if m and m.group(1) != card["engine"]["build"]:
            F.append(Finding("proofs", "WARN", "sample log is from %s, the card runs %s: a regex may still be stale for the card's build" % (m.group(1), card["engine"]["build"]), arm=a["name"]))
        for rx in a["proof"]:
            try:
                hit = re.search(rx, t) is not None
            except re.error as e:
                F.append(Finding("proofs", "FAIL", "regex does not compile: %s" % e, arm=a["name"]))
                continue
            if hit:
                F.append(Finding("proofs", "PASS", "matches the known-good log: %s" % rx[:70], arm=a["name"]))
            else:
                nm = _near_miss(rx, t)
                F.append(Finding("proofs", "FAIL", "regex matches NOTHING in %s (stale): %s%s" % (samples[a["name"]], rx[:90], ("  | log has: " + nm) if nm else ""), arm=a["name"]))
        if a["role"] == "candidate" and base and base["name"] in texts:
            extra = [rx for rx in a["proof"] if rx not in base["proof"]]
            dup = [rx for rx in extra if _safe_search(rx, texts[base["name"]])]
            if dup:
                F.append(Finding("proofs", "WARN", "proof regex also matches the BASE log, it cannot show the arm acted: %s" % dup[0][:80], arm=a["name"]))
        for ln in re.findall(r"(?im)^.*(?:no hipBLASLt tuning table|version mismatch|using hipBLASEx).*$", t)[:1]:
            F.append(Finding("proofs", "FAIL", "the known-good log itself shows a table problem: %s" % ln.strip()[:120], arm=a["name"]))


def _safe_search(rx, t):
    try:
        return re.search(rx, t) is not None
    except re.error:
        return False


def chk_post_check(card, env, F):
    allt = []
    samples = card["preflight"].get("log_samples") or {}
    texts = {}
    for arm, rel in samples.items():
        lp = rel if os.path.isabs(rel) else os.path.join(env.logs, rel)
        try:
            texts[arm] = open(lp, errors="replace").read()
        except OSError:
            pass
    for pc in card["preflight"].get("post_check", []):
        if pc["kind"] == "file":
            w = pc.get("written_by")
            wt = env.read(w) if w else None
            local = False
            if w and wt is None and os.path.exists(os.path.join(HERE, os.path.basename(w))):
                wt, local = open(os.path.join(HERE, os.path.basename(w)), errors="replace").read(), True
            stem = os.path.basename(pc["path"])
            if w and wt is None:
                F.append(Finding("post_check", "FAIL", "post-check file %s: its writer %s does not exist" % (pc["path"], w)))
            elif w and (stem in wt or os.path.dirname(pc["path"]) in wt):
                F.append(Finding("post_check", "WARN" if local else "PASS", "post-check file %s: the writer %s names its location%s" % (pc["path"], w, " (writer taken from this package: it is not installed under the box dir yet)" if local else "")))
            elif w:
                F.append(Finding("post_check", "FAIL", "post-check reads %s but the writer %s never mentions it (wrong file)" % (pc["path"], w)))
            else:
                F.append(Finding("post_check", "WARN", "post-check file %s has no declared writer: UNVERIFIED" % pc["path"]))
        elif pc["kind"] == "engine_log":
            preset, ppath = _preset_json(card, env)
            want = (preset or {}).get("log")
            tree = card["preflight"].get("harness_tree", "")
            if want is None:
                F.append(Finding("post_check", "WARN", "post-check engine log %s: the preset has no 'log' key to compare with" % pc["path"]))
            else:
                want = want.replace("<REPO>", BOX_D + "/" + tree)
                same = os.path.normpath(want) == os.path.normpath(pc["path"] if pc["path"].startswith("/") else BOX_D + "/" + pc["path"])
                F.append(Finding("post_check", "PASS" if same else "FAIL", ("post-check reads the engine log %s, the harness appends its engine lines to the preset's log %s" % (pc["path"], want)) + ("" if same else ": a healthy stage fails 'no engine log lines'")))
        elif pc["kind"] == "log_line":
            arms = [pc["arm"]] if pc.get("arm") else list(texts)
            pool = {a: texts[a] for a in arms if a in texts}
            if not pool:
                F.append(Finding("post_check", "WARN", "post-check line /%s/: no known-good log to test it against" % pc["regex"][:60]))
            elif any(_safe_search(pc["regex"], t) for t in pool.values()):
                F.append(Finding("post_check", "PASS", "post-check line /%s/ occurs in a known-good log" % pc["regex"][:70]))
            else:
                F.append(Finding("post_check", "FAIL", "post-check expects a log line /%s/ that no known-good engine log of this build carries: it would fail a healthy stage" % pc["regex"][:70]))


def dir_stats(path, env=None):
    ov = ((env.facts or {}).get("dir_stats") or {}) if env else {}
    if path in ov:
        return ov[path][0], ov[path][1]
    n = b = 0
    for dp, dn, fn in os.walk(path):
        dn[:] = [x for x in dn if x != ".git"]
        for f in fn:
            n += 1
            try:
                b += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return n, b


def chk_dirsize(card, env, F):
    if (card["preflight"].get("stage") or {}).get("shim", "none") == "none":
        F.append(Finding("dirsize", "SKIP", "stage does not go through the rd_run shim"))
        return
    dirs = {}
    for path, info in reach(card, env).items():
        if path.endswith((".sh", ".py")) and not info["via"].startswith("harness tree") and "/" in path:
            d = os.path.dirname(path)
            d = d[len(BOX_D) + 1:] if d.startswith(BOX_D + "/") else d
            dirs.setdefault(d, path)
        for m in re.finditer(r"\$\{?D\}?/([A-Za-z0-9_.-]+)", info["text"]):
            if m.group(1) not in env.rd_skip_top and not re.match(r"build-|.*wt$|env-|stages", m.group(1)):
                dirs.setdefault(BOX_D + "/" + m.group(1), "referenced by " + path)
    if not dirs:
        F.append(Finding("dirsize", "PASS", "no script directory to copy"))
    for d, why in dirs.items():
        lp = env.p(d)
        ov = (env.facts or {}).get("dir_stats") or {}
        if not os.path.isdir(lp) and d not in ov:
            continue
        rel = d[len(BOX_D) + 1:] if d.startswith(BOX_D + "/") else d
        top = rel.split("/")[0]
        n, b = dir_stats(d if d in ov else lp, env)
        if top in env.rd_skip_top:
            F.append(Finding("dirsize", "PASS", "%s is on the shim's skip list" % d))
        elif n > RD_MAXFILES or b > RD_MAXBYTES:
            F.append(Finding("dirsize", "FAIL", "%s holds %d files / %.1f MB (rd_patch refuses above %d files / %d MB: REFUSED rc 2): give the script its own small directory (%s)" % (d, n, b / 1e6, RD_MAXFILES, RD_MAXBYTES >> 20, why)))
        else:
            F.append(Finding("dirsize", "PASS", "%s: %d files / %.1f MB within the rd_patch limits" % (d, n, b / 1e6)))


def chk_shim(card, env, F):
    st = card["preflight"].get("stage") or {}
    prof = env.shim or st.get("shim", "none")
    if prof == "none":
        F.append(Finding("shim", "SKIP", "stage runs through its own runner, not the rd_run shim"))
        return
    runner = st.get("runner", "nb102/rd_run.sh")
    text = env.read(runner)
    names = set(re.findall(r"build-[a-z0-9]+-102", text)) if text else set()
    src = "read from %s" % runner if names else "default list (runner %s unreadable or names no build)" % runner
    names = names or set(SHIM_BUILDS)
    if card["engine"]["build"] in names:
        F.append(Finding("shim", "PASS", "%s is accepted by the rd_run shim (%s)" % (card["engine"]["build"], src)))
    else:
        F.append(Finding("shim", "FAIL", "%s is not one of %s (%s): the runner REFUSES it (nothing started)" % (card["engine"]["build"], ", ".join(sorted(names)), src)))


def chk_regime(card, env, F):
    meas = ((card["preflight"].get("regime") or {}).get("measured_default")) or {}
    base = next((a for a in card["arms"] if a["role"] in ("base", "canary")), None)
    any_c = False
    for c in card["cases"]:
        fl = c.get("regime_floor_tps")
        if not fl:
            continue
        any_c = True
        m = meas.get(c["name"]) or ((base or {}).get("expect", {}).get("prefill_by_case") or {}).get(c["name"])
        if not m:
            F.append(Finding("regime", "WARN", "case %s has floor %.0f tok/s but no measured default speed of THIS build/pack to compare with: the floor is unverified, run the canary first" % (c["name"], fl)))
        elif fl > 0.8 * m:
            F.append(Finding("regime", "FAIL", "case %s: regime floor %.0f tok/s is above 80%% of the measured default %.1f tok/s: every healthy start would be labelled slow and redone (the Ornith floor 100 vs 74-82 mistake)" % (c["name"], fl, m)))
        elif fl < 0.2 * m:
            F.append(Finding("regime", "WARN", "case %s: floor %.0f tok/s is below 20%% of the measured default %.1f: it cannot detect a slow start" % (c["name"], fl, m)))
        else:
            F.append(Finding("regime", "PASS", "case %s: floor %.0f tok/s vs measured default %.1f (%.0f%%)" % (c["name"], fl, m, 100.0 * fl / m)))
    if not any_c:
        F.append(Finding("regime", "SKIP", "no case carries a regime floor"))


def chk_results(card, env, F):
    r = card["preflight"].get("results") or {}
    rd = env.p(r.get("dir", "results"))
    if not os.path.isdir(rd):
        F.append(Finding("results", "SKIP", "no results dir to read"))
        return
    names = os.listdir(rd)
    import fnmatch
    clash = []
    for g in r.get("globs", []):
        clash += [n for n in names if fnmatch.fnmatch(n, g) and not (".void-" in n or ".partial-" in n or ".failed" in n)]
    for lab in r.get("labels", []):
        for n in names:
            if n.startswith(lab + ".") or n.startswith(lab + "-") and n.endswith(".jsonl") or n == lab:
                if ".void-" in n or ".partial-" in n or ".failed" in n:
                    continue
                clash.append(n)
    if not clash:
        F.append(Finding("results", "PASS", "no existing result file for the label(s) %s" % ",".join(r.get("labels", []))))
    elif r.get("move_aside"):
        F.append(Finding("results", "WARN", "existing result file(s) %s are moved aside (renamed .partial-*, never deleted) by the runner" % ", ".join(clash[:3])))
    else:
        F.append(Finding("results", "FAIL", "result file(s) %s exist and the harness never overwrites them: the stage dies in seconds" % ", ".join(clash[:3])))


def sha1_file(path):
    import hashlib
    try:
        with open(path, "rb") as fh:
            return hashlib.sha1(fh.read()).hexdigest()
    except OSError:
        return None


def chk_presets(card, env, F):
    items = card["preflight"].get("presets_install") or []
    if not items:
        F.append(Finding("presets", "SKIP", "the card installs no preset into a tree"))
    for it in items:
        dst, src = env.p(it["dest"]), env.p(it["src"])
        if not os.path.exists(dst):
            F.append(Finding("presets", "PASS", "%s does not exist yet: the install creates it" % it["dest"]))
        elif sha1_file(dst) == sha1_file(src):
            F.append(Finding("presets", "PASS", "%s equals the source" % it["dest"]))
        else:
            F.append(Finding("presets", "FAIL", "%s exists and DIFFERS from %s: the preparer refuses to overwrite ('a different ... exists: not overwritten')" % (it["dest"], it["src"])))


def chk_memory(card, env, F):
    m = card["preflight"].get("memory") or {}
    pages = m.get("hugepage_pool_pages", 0)
    avail = env.mem_available_gib()
    wait = m.get("wait_gib", 48)
    if not pages:
        F.append(Finding("memory", "PASS", "no hugepage pool in the card (MemAvailable %s GiB, capped.sh waits for %d)" % ("%.1f" % avail if avail is not None else "?", wait)))
        return
    if avail is None:
        F.append(Finding("memory", "SKIP", "no MemAvailable reading"))
        return
    after = avail - pages * 2.0 / 1024
    if m.get("quality_via_capped_sh") and after < wait:
        F.append(Finding("memory", "FAIL", "hugepage pool %d x 2 MiB leaves MemAvailable %.1f GiB < capped.sh WAIT_GIB %d: every engine start of the quality step waits 10 min and runs the wrong tier" % (pages, after, wait)))
    else:
        F.append(Finding("memory", "PASS" if after >= wait else "WARN", "pool %d pages leaves MemAvailable %.1f GiB (capped.sh waits for %d)" % (pages, after, wait)))


def chk_harness_args(card, env, F):
    bad, n = [], 0
    for path, info in reach(card, env).items():
        if not path.endswith(".sh"):
            continue
        n += 1
        text = _strip_comments(info["text"], path)
        joined = re.sub(r"\\\n\s*", " ", text)
        for l in joined.splitlines():
            if "--tier screen" in l and ("--outlier robust" in l or re.search(r"--block\b", l)):
                bad.append("%s: %s" % (path, l.strip()[:110]))
    F.append(Finding("harness_args", "FAIL" if bad else "PASS", ("screen tier with --outlier robust / --block (the harness rejects it, rc 2 in 5 s): " + " | ".join(bad[:2])) if bad else "no forbidden harness argument pair in %d reached scripts" % n))


def chk_gate_words(card, env, F):
    line = C.stage_line(card)
    hit = [w for w in GATE_WORDS if w in line]
    F.append(Finding("gate_words", "FAIL" if hit else "PASS", ("gate word(s) %s on the stage line (the waiter's busy match would hold it)" % hit) if hit else "compiled stage line is free of the %d gate words" % len(GATE_WORDS)))


def chk_crlf(card, env, F):
    bad = []
    for path, info in reach(card, env).items():
        if path.endswith((".sh", ".py")) and "\r" in info["text"]:
            bad.append(path)
    F.append(Finding("crlf", "FAIL" if bad else "PASS", ("CR in LF-only file(s): " + ", ".join(bad[:4])) if bad else "no CR in the reached .sh/.py files"))


def chk_queue(card, env, F):
    if not env.stages:
        F.append(Finding("queue", "SKIP", "no --stages file"))
        return
    name = "dg-" + card["id"]
    try:
        lines = [l.split("|", 1)[0] for l in open(env.p(env.stages)) if l.strip() and not l.startswith("#")]
    except OSError:
        F.append(Finding("queue", "SKIP", "stages file unreadable"))
        return
    st = os.path.join(env.d, "state")
    bad = []
    if lines.count(name) > 0:
        bad.append("stage name %s already in the queue" % name)
    for suf in (".done", ".failed"):
        if os.path.exists(os.path.join(st, name + suf)):
            bad.append("marker state/%s%s exists" % (name, suf))
    if os.path.exists(env.edit_lock):
        bad.append("edit lock %s is held (another agent is editing the queue)" % env.edit_lock)
    F.append(Finding("queue", "FAIL" if bad else "PASS", "; ".join(bad) if bad else "name free, no marker, no edit lock (insert position is enforced by qinstall --expect-last / --before)"))


def chk_spec_lint(card, env, F):
    tree = card["preflight"].get("harness_tree")
    lint = env.p(tree + "/tools/pancake/spec_lint.py") if tree else None
    if not lint or not os.path.exists(lint):
        F.append(Finding("spec_lint", "SKIP", "no spec_lint.py in the harness tree"))
        return
    import dg2
    td = tempfile.mkdtemp(prefix="pfv2-")
    os.makedirs(os.path.join(td, "specs"))
    sp = os.path.join(td, "specs", "9999-%s.json" % card["id"])
    with open(sp, "w") as fh:
        json.dump(dg2.to_spec(card), fh)
    try:
        p = subprocess.run([sys.executable, "-I", lint, "--dir", os.path.join(td, "specs"), "--quiet"], capture_output=True, text=True, timeout=90, cwd=env.p(tree))
        tail = (p.stdout + p.stderr).strip().splitlines()[-1:] or [""]
        F.append(Finding("spec_lint", "PASS" if p.returncode == 0 else "WARN", "spec_lint rc=%d (%s); NOTE spec_lint accepts names that only the register / launcher mention: env_read is the engine check" % (p.returncode, tail[0][:90])))
    except (OSError, subprocess.TimeoutExpired) as e:
        F.append(Finding("spec_lint", "WARN", "spec_lint did not run: %s" % e))


CHECKS = [chk_card, chk_files, chk_python, chk_storage, chk_rocm, chk_tuning_key, chk_env_read, chk_proofs, chk_post_check, chk_dirsize, chk_shim, chk_regime, chk_results,
          chk_presets, chk_memory, chk_harness_args, chk_gate_words, chk_crlf, chk_queue, chk_spec_lint]
CHECK_IDS = [f.__name__[4:] for f in CHECKS]


def run(card, env, only=None):
    F = []
    t0 = time.time()
    for fn in CHECKS:
        if only and fn.__name__[4:] not in only:
            continue
        try:
            fn(card, env, F)
        except Exception as e:      # a broken check must never pass silently
            F.append(Finding(fn.__name__[4:], "FAIL", "check crashed: %r" % (e,)))
        if fn is chk_card and F[-1].level == "FAIL":
            break
    return F


def summarize(F):
    c = {"PASS": 0, "WARN": 0, "FAIL": 0, "SKIP": 0}
    for f in F:
        c[f.level] += 1
    return c


def verdict(F):
    return "FAIL" if any(f.level == "FAIL" for f in F) else ("WARN" if any(f.level == "WARN" for f in F) else "PASS")


def main(argv=None):
    ap = argparse.ArgumentParser(description="L0 static preflight of a feature card")
    ap.add_argument("card", nargs="?")
    ap.add_argument("--box", default=BOX_D)
    ap.add_argument("--map", action="append", default=[])
    ap.add_argument("--logs")
    ap.add_argument("--facts")
    ap.add_argument("--stages")
    ap.add_argument("--shim")
    ap.add_argument("--json")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args(argv)
    if not a.card or a.card == "selftest":
        return selftest()
    t0 = time.time()
    try:
        card = C.load(a.card)
    except C.CardError as e:
        print("FAIL card: %s" % e)
        return 1
    maps = [tuple(m.split("=", 1)) for m in a.map]
    facts = json.load(open(a.facts)) if a.facts else None
    env = Env(a.box, maps, a.logs, facts, a.stages, a.shim)
    F = run(card, env)
    for f in F:
        if a.v or f.level != "PASS":
            print(f.line())
    c = summarize(F)
    print("PREFLIGHT %s: %s  (%d PASS, %d WARN, %d FAIL, %d SKIP; %.1f s)" % (card["id"], verdict(F), c["PASS"], c["WARN"], c["FAIL"], c["SKIP"], time.time() - t0))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump({"card": card["id"], "verdict": verdict(F), "counts": c, "findings": [f.as_dict() for f in F]}, fh, indent=1)
    return 1 if c["FAIL"] else 0


def selftest():
    import runpy
    path = os.path.join(HERE, "test_preflight_v2.py")
    if os.path.exists(path):
        runpy.run_path(path, run_name="__main__")
        return 0
    print("no test file")
    return 1


if __name__ == "__main__":
    sys.exit(main())
