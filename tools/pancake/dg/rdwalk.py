#!/usr/bin/env python3
"""rdwalk.py - the directory walk of the rd_run shim (nb102/rd_patch_x.py), replayed as a PURE function.  Stdlib only, no GPU, read-only.

THE REAL RULES (read 2026-12-07 from $D/nb102/rd_patch_x.py, class Patcher.run / dir_of_ref / dir_needs_copy):
  1. every $D/<path> string of the stage command names a directory: the directory of the file, the path itself when it is a directory, else the PARENT of a path that does
     not exist (only when the path has a '/' inside); a first component on the skip list (results tmp out state wt bin rd nb models packs llama-vk) or named build-* / *wt / env-* /
     stages* maps to nothing; $D itself maps to nothing;
  2. such a directory is COPIED when any text file in it (<= 2 MiB, no NUL, utf-8) carries a TOKEN (build-<fam>, <fam>wt, an env-NAME.sh of the 10.0 class, a make .rc name, tpparity.rc,
     ink-*.bin, ink_*_bin.sha256, /opt/rocm/core-10.0); a directory without a token is left alone and its files are not read any further;
  3. a copied directory is REFUSED when it holds more than 600 files (the walk skips .git and __pycache__) or more than 40 MiB of text; REFUSED = rc 2, nothing started;
  4. the text of every copied file is searched for further $D/... strings (transitive, up to 8 rounds): this is how pf27cmpo reached hl (2052 files) through
     pf27_cmp.sh -> hl/ft -> packplan.py's doc line naming $D/hl/reorder_queue.py.
The filesystem is an object (DiskFs for a real tree, JsonFs for the saved fixture testdata/rdwalk_pf27.json, RecordFs to make such a fixture).
"""
import json
import os
import re

MAXFILES, MAXBYTES, BIGFILE, ROUNDS = 600, 40 * 1024 * 1024, 2 * 1024 * 1024, 8
SKIP_TOP = {"results", "tmp", "out", "state", "wt", "bin", "rd", "nb", "models", "packs", "llama-vk"}
FAM = "p24|d24|dm|q20|trn|q36pf|tp|kn|b4|q3k"
TOKENS = [re.compile(x) for x in (
    r"build-(?:%s)(?:-102)?(?![A-Za-z0-9_-])" % FAM,
    r"(?<![A-Za-z0-9_])(?:%s)wt(?![A-Za-z0-9_])" % FAM,
    r"(?<![A-Za-z0-9_-])(?:dmmake|d24make|q20r2make|q36pfmake|trnmake|knmake|b4make|tpmake|p24make|p102make)\.rc",
    r"(?<![A-Za-z0-9_-])tpparity\.rc",
    r"ink-(?:all|fast|q8)\.bin",
    r"ink_(?:all|fast|q8t)_bin\.sha256",
    r"/opt/rocm/core-10\.0")]
ENV_ANY = re.compile(r"(?<![A-Za-z0-9_-])env-([A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)\.sh(?![A-Za-z0-9_-])")
ENV_LEGACY = {"p24", "p24-102", "d24", "d24-102", "hl102d"}
REF = [re.compile(p + r"/([A-Za-z0-9_.@+-]+(?:/[A-Za-z0-9_.@+-]+)*)") for p in (r"\$\{D\}", r"\$D")]
TOP_SKIP_RE = re.compile(r"build-|.*wt$|env-|stages")


def env_is_rewrite(name, env_text):
    """EnvRule: env-NAME.sh is a 10.0-class file (a token) when it is a legacy name or its non-comment lines name core-10.0."""
    if name in ENV_LEGACY:
        return True
    if env_text is None:
        return False
    return any("core-10.0" in l for l in env_text.splitlines() if not l.strip().startswith("#"))


def has_token(text, env_text_of):
    if any(r.search(text) for r in TOKENS):
        return True
    return any(env_is_rewrite(m.group(1), env_text_of(m.group(1))) for m in ENV_ANY.finditer(text))


def paths_in(text, d):
    out = []
    for m in re.finditer(re.escape(d) + r"/([A-Za-z0-9_.@+-]+(?:/[A-Za-z0-9_.@+-]+)*)", text):
        out.append(m.group(1))
    for r in REF:
        out.extend(m.group(1) for m in r.finditer(text))
    return out


def dir_of_ref(rel, fs, skip=SKIP_TOP):
    """rel path under D -> directory to consider (relative to D), or None.  Mirrors Patcher.dir_of_ref."""
    if rel.split("/")[0] in skip or TOP_SKIP_RE.match(rel.split("/")[0]):
        return None
    k = fs.kind(rel)
    if k == "dir":
        d = rel
    elif k == "file":
        d = os.path.dirname(rel)
    else:
        parent = os.path.dirname(rel)
        d = parent if (parent and rel.count("/") >= 1 and fs.kind(parent) == "dir") else None
    return d or None


def walk(cmd, fs, d, maxfiles=MAXFILES, maxbytes=MAXBYTES, rounds=ROUNDS, skip=SKIP_TOP):
    """{'copied': {dir: (n, bytes)}, 'kept': [dir], 'refused': [{'dir','n','bytes','via'}], 'via': {dir: reference text}} for the stage command `cmd`.
    The first refusal ends the walk, as rd_patch does (sys.exit 2): `refused` has one entry."""
    work = [(cmd, "stage command")]
    seen, copied, kept, via = set(), {}, [], {}
    for _ in range(rounds):
        new = []
        for txt, src in work:
            for rel in paths_in(txt, d):
                dd = dir_of_ref(rel, fs, skip)
                if dd and dd not in seen:
                    seen.add(dd)
                    new.append(dd)
                    via[dd] = "$D/%s named by %s" % (rel, src)
        work = []
        for dd in new:
            info = fs.dir_info(dd)
            if not any(has_token(t, fs.env_text) for t in info["texts"].values()) and not info.get("token"):
                kept.append(dd)
                continue
            if info["n"] > maxfiles or info["bytes"] > maxbytes:
                return {"copied": copied, "kept": kept, "via": via, "refused": [{"dir": dd, "n": info["n"], "bytes": info["bytes"], "via": via[dd]}]}
            copied[dd] = (info["n"], info["bytes"])
            work.extend((t, dd + "/" + name) for name, t in info["texts"].items())
    return {"copied": copied, "kept": kept, "via": via, "refused": []}


# ---- filesystems ------------------------------------------------------------------------------------------------------------------------------------------------
def _is_text(path):
    try:
        if os.path.getsize(path) > BIGFILE:
            return False
        b = open(path, "rb").read()
        if b"\0" in b:
            return False
        b.decode("utf-8")
        return True
    except (OSError, UnicodeDecodeError):
        return False


class DiskFs:
    """A real tree under `root` (the box's leads-test dir, or a mirror of it).  `override` = {rel_dir: [n, bytes, token_or_missing]} for trees too large to ship."""

    def __init__(self, root, override=None):
        self.root, self.override = root.rstrip("/\\"), override or {}

    def _p(self, rel):
        return os.path.join(self.root, rel)

    def kind(self, rel):
        if rel in self.override:
            return "dir"
        p = self._p(rel)
        return "dir" if os.path.isdir(p) else "file" if os.path.isfile(p) else None

    def env_text(self, name):
        try:
            return open(self._p("env-%s.sh" % name), encoding="utf-8", errors="replace").read()
        except OSError:
            return None

    def dir_info(self, rel):
        if rel in self.override:
            o = self.override[rel]
            return {"n": o[0], "bytes": o[1], "token": bool(o[2]) if len(o) > 2 else True, "texts": {}}
        n = b = 0
        texts = {}
        for root, dirs, files in os.walk(self._p(rel)):
            dirs[:] = [x for x in dirs if x not in (".git", "__pycache__")]
            for f in files:
                p = os.path.join(root, f)
                n += 1
                if _is_text(p):
                    try:
                        t = open(p, encoding="utf-8", newline="").read()
                    except (OSError, UnicodeDecodeError):
                        continue
                    b += len(t.encode("utf-8"))
                    texts[os.path.relpath(p, self._p(rel)).replace("\\", "/")] = t
        return {"n": n, "bytes": b, "token": False, "texts": texts}


class JsonFs:
    """The saved fixture: {'kinds': {rel: 'dir'|'file'}, 'envs': {name: text}, 'dirs': {rel: {'n','bytes','token','texts'}}}."""

    def __init__(self, data):
        self.data = data

    def kind(self, rel):
        return self.data["kinds"].get(rel)

    def env_text(self, name):
        return self.data.get("envs", {}).get(name)

    def dir_info(self, rel):
        i = self.data["dirs"][rel]
        return {"n": i["n"], "bytes": i["bytes"], "token": i.get("token", False), "texts": i.get("texts", {})}


class RecordFs:
    """Wraps another fs and records what the walk asked: dumps a JsonFs fixture.  Texts are reduced to the lines that matter ($D references, token lines, env names)."""

    def __init__(self, fs, d, keep_lines=None):
        self.fs, self.d = fs, d
        self.data = {"kinds": {}, "envs": {}, "dirs": {}}

    def kind(self, rel):
        k = self.fs.kind(rel)
        self.data["kinds"][rel] = k
        if k is None:
            self.data["kinds"].pop(rel)
        return k

    def env_text(self, name):
        t = self.fs.env_text(name)
        if t is not None:
            self.data["envs"][name] = "\n".join(l for l in t.splitlines() if "core-10" in l or l.strip().startswith("#"))
        return t

    def dir_info(self, rel):
        i = self.fs.dir_info(rel)
        keep = {}
        tok = bool(i.get("token"))
        for name, t in i["texts"].items():
            if has_token(t, self.fs.env_text):
                tok = True
            lines = sorted(set(self._matches(t)))
            if lines:
                keep[name] = chr(10).join(lines) + chr(10)
        self.data["dirs"][rel] = {"n": i["n"], "bytes": i["bytes"], "token": tok, "texts": keep if i["n"] <= MAXFILES else {}}
        return i

    def _matches(self, t):
        """The substrings of a text that decide the walk (tokens, env names, $D paths): all the fixture needs of it."""
        for r in TOKENS + [ENV_ANY] + [re.compile(re.escape(self.d) + r"/[A-Za-z0-9_.@+-]+(?:/[A-Za-z0-9_.@+-]+)*")] + REF:
            for m in r.finditer(t):
                yield m.group(0)

    def dump(self, path):
        json.dump(self.data, open(path, "w"), indent=1, sort_keys=True)


def seed_command(stage_line):
    """The text rd_patch gets for a stage line 'name|quiet|command': the part after the shim runner and its build name (the real call: rd_run.sh BUILD <command...>)."""
    cmd = stage_line.split("|", 2)[-1]
    m = re.search(r"rd_run\.sh\s+\S+\s+(.*)$", cmd)
    return m.group(1) if m else cmd
