#!/usr/bin/env python3
"""disk_report.py - read-only disk usage report for the Linux box (T-1186).  OWNER RULE: THIS TOOL DELETES NOTHING.

It prints (1) df of every mount, (2) the top-N space consumers of one filesystem (`du -x`, depth 2-3, under nice / ionice when
they exist), grouped (home caches, venvs, build dirs, snaps, journal, apt cache, old kernels, results, other) and marked
REGENERABLE / ASK / NEVER by the RULES table below, (3) the exact commands that would free each REGENERABLE item, split into
'no sudo' and 'needs sudo'.  The commands are only PRINTED, never run: the owner (or an agent he told) runs them by hand.

Why: the box root `/` is 97% full (3.9 GiB free of ~107 GB) and cron disk-guard.sh (/home/dan/bin/disk-guard.sh, log
/home/dan/disk-guard.log) only deletes caches that are already empty.

    python3 tools/pancake/disk_report.py                      report for the filesystem of /
    python3 tools/pancake/disk_report.py --path /home --top 40 --depth 3
    python3 tools/pancake/disk_report.py --json               the same as JSON

Stdlib only, POSIX (df -P -k, du -x -k -d N).  Read-only: it runs only `df` and `du`.
"""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys

# ------------------------------------------------------------------------------------------------ rules (edit here)
# (regex on the path with the home directory written as "~", verdict, group, note, [(needs_sudo, command template)]).  First match wins, so the
# NEVER rows come first.  {path} is the shell-quoted path.  needs_sudo None = decide by path: outside the home directory needs sudo.
# Verdicts: REGENERABLE (a tool rebuilds or refetches it), ASK (decide with the owner), NEVER (measured data, models, backups: never delete).
RM = [(None, "rm -rf -- {path}")]
RULES = [
    (r"(^|/)(auto-runs|models?|packs?|Strata-data|benchsweep|backups?)(/|$)", "NEVER", "protected data",
     "auto-runs, models, packs, Strata-data, benchsweep, backups: measured data and model files (owner rule)", []),
    (r"^~/\.cache/huggingface(/|$)", "ASK", "home caches", "downloaded model files: refetchable, but slow and big", []),
    (r"^~/\.cache$", "REGENERABLE", "home caches", "~/.cache: tools refill it (everything except huggingface, which is ASK)",
     [(False, "find {path} -mindepth 1 -maxdepth 1 ! -name huggingface -exec rm -rf -- {{}} +")]),
    (r"^~/\.cache/", "REGENERABLE", "home caches", "~/.cache: tools refill it", RM),
    (r"(^|/)build-[^/]+(/|$)", "REGENERABLE", "build dirs", "build-* directory: cmake / ninja rebuild it", RM),
    (r"^/var/cache/apt(/|$)", "REGENERABLE", "apt cache", "apt package cache", [(True, "apt-get clean")]),
    (r"^/var/log/journal(/|$)", "REGENERABLE", "journal", "systemd journal: vacuum to a size",
     [(True, "journalctl --vacuum-size=200M")]),
    (r"^/var/lib/snapd/snaps(/|$)|^/snap(/|$)", "REGENERABLE", "snaps", "disabled snap revisions only (the enabled ones are in use)",
     [(True, "snap list --all | awk '/disabled/{{print $1, $3}}' | while read n r; do snap remove \"$n\" --revision=\"$r\"; done")]),
    (r"^/(usr/lib/modules|boot)(/|$)|^/lib/modules(/|$)", "REGENERABLE", "old kernels", "old kernels and modules: keep the running one and one spare",
     [(True, "apt-get autoremove --purge")]),
    (r"\.local/share/claude/versions(/|$)", "REGENERABLE", "old claude versions", "old Claude Code versions: keep the newest",
     [(False, "cd {versions} && ls -1t | tail -n +2 | xargs -r rm -rf --")]),
    (r"(^|/)(\.venv|venv|\.virtualenvs/[^/]+)(/|$)", "ASK", "venvs", "virtual environments: recreate with pip, but check what uses them", []),
    (r"(^|/)(results?|bench/results)(/|$)", "ASK", "results", "benchmark outputs: raw evidence (AGENTS.md), decide with the owner", []),
]
DEFAULT = ("ASK", "other", "not in the rules table", [])
GROUP_ORDER = ["protected data", "home caches", "venvs", "build dirs", "snaps", "journal", "apt cache", "old kernels",
               "old claude versions", "results", "other"]


# ------------------------------------------------------------------------------------------------ pure parts
def parse_df(text):
    """`df -P -k` output -> [{fs, size_kib, used_kib, avail_kib, use_pct, mount}]."""
    rows = []
    for line in text.splitlines()[1:]:
        p = line.split(None, 5)
        if len(p) < 6 or not p[1].isdigit():
            continue
        rows.append({"fs": p[0], "size_kib": int(p[1]), "used_kib": int(p[2]), "avail_kib": int(p[3]),
                     "use_pct": p[4], "mount": p[5].strip()})
    return rows


def parse_du(text):
    """`du -k` output -> [(kib, path)]."""
    out = []
    for line in text.splitlines():
        k, _, path = line.partition("\t")
        if k.isdigit() and path:
            out.append((int(k), path.rstrip("/") or "/"))
    return out


def tilde(path, home):
    home = home.rstrip("/")
    return "~" + path[len(home):] if home and (path == home or path.startswith(home + "/")) else path


def classify(path, home):
    """(verdict, group, note, commands) of one path; commands = [(needs_sudo, command)] with {path} / {versions} filled in."""
    t = tilde(path, home)
    for rx, verdict, group, note, cmds in RULES:
        m = re.search(rx, t)
        if not m:
            continue
        outside = not (path == home.rstrip("/") or path.startswith(home.rstrip("/") + "/"))
        versions = t[:m.end()].rstrip("/")
        versions = home.rstrip("/") + versions[1:] if versions.startswith("~") else versions
        out = []
        for sudo, tpl in cmds:
            cmd = tpl.format(path=shlex.quote(path), versions=shlex.quote(versions))
            out.append((outside if sudo is None else sudo, cmd))
        return verdict, group, note, out
    return DEFAULT[0], DEFAULT[1], DEFAULT[2], []


def is_under(child, parent):
    return child != parent and child.startswith(parent.rstrip("/") + "/")


def top_consumers(entries, root, n, home):
    """The n biggest entries of du's list, without double counting: a parent is dropped when one listed child holds >= 80% of it or has a rule, a child is
    dropped when its parent has a rule (the rule covers the subtree).  entries: [(kib, path)]; the root itself is not a consumer."""
    cand = [(k, p) for k, p in entries if p != (root.rstrip("/") or "/") and k > 0]
    cand.sort(key=lambda x: (-x[0], x[1]))
    keep = []
    for k, p in cand:
        if classify(p, home)[0] == "REGENERABLE" and any(is_under(q, p) and classify(q, home)[0] != "REGENERABLE" for _, q in cand):
            continue   # a regenerable directory that holds listed ASK / NEVER children: the children are listed instead, never the whole
        if any(is_under(q, p) and (kq >= 0.8 * k or classify(q, home)[1] != DEFAULT[1]) for kq, q in cand):
            continue   # a container: one listed child holds >= 80% of it, or a child has a rule (the child is the consumer)
        keep.append((k, p))
    out = []
    for k, p in keep:
        if any(is_under(p, q) and classify(q, home)[1] != DEFAULT[1] for _, q in out):
            continue
        out.append((k, p))
    return out[:n]


def human(kib):
    v = float(kib)
    for u in ("KiB", "MiB", "GiB", "TiB"):
        if v < 1024 or u == "TiB":
            return f"{v:.1f} {u}"
        v /= 1024


def build_report(df_rows, du_entries, root, n, home):
    items = []
    for kib, path in top_consumers(du_entries, root, n, home):
        verdict, group, note, cmds = classify(path, home)
        items.append({"path": path, "kib": kib, "size": human(kib), "verdict": verdict, "group": group, "note": note,
                      "commands": [{"sudo": s, "command": c} for s, c in cmds]})
    groups = {}
    for it in items:
        g = groups.setdefault(it["group"], {"kib": 0, "items": 0, "verdicts": set()})
        g["kib"] += it["kib"]
        g["items"] += 1
        g["verdicts"].add(it["verdict"])
    cmds = {"no_sudo": [], "needs_sudo": []}
    for it in items:
        if it["verdict"] != "REGENERABLE":
            continue
        for c in it["commands"]:
            key = "needs_sudo" if c["sudo"] else "no_sudo"
            line = ("sudo " if c["sudo"] and not c["command"].startswith("sudo ") else "") + c["command"]
            if line not in [x["command"] for x in cmds[key]]:
                cmds[key].append({"command": line, "frees": it["size"], "for": it["path"]})
    regen = sum(it["kib"] for it in items if it["verdict"] == "REGENERABLE")
    return {"read_only": True, "root": root, "df": df_rows, "top": items,
            "groups": {g: {"kib": v["kib"], "size": human(v["kib"]), "items": v["items"], "verdicts": sorted(v["verdicts"])}
                       for g, v in sorted(groups.items(), key=lambda kv: GROUP_ORDER.index(kv[0]) if kv[0] in GROUP_ORDER else 99)},
            "regenerable_kib": regen, "regenerable": human(regen), "commands": cmds}


def render(rep):
    L = ["disk_report.py: READ-ONLY (deletes nothing; the commands below are printed, never run)", "", "df (every mount)"]
    L.append(f"  {'filesystem':24s} {'size':>10s} {'used':>10s} {'avail':>10s} {'use':>5s}  mounted on")
    for r in rep["df"]:
        L.append(f"  {r['fs'][:24]:24s} {human(r['size_kib']):>10s} {human(r['used_kib']):>10s} {human(r['avail_kib']):>10s} {r['use_pct']:>5s}  {r['mount']}")
    L += ["", f"top {len(rep['top'])} space consumers on the filesystem of {rep['root']} (du -x)"]
    for it in rep["top"]:
        L.append(f"  {it['size']:>10s}  {it['verdict']:11s} {it['group']:19s} {it['path']}")
    L += ["", "groups"]
    for g, v in rep["groups"].items():
        L.append(f"  {g:19s} {v['size']:>10s}  {v['items']} item(s)  {'/'.join(v['verdicts'])}")
    L += ["", f"REGENERABLE in the list: {rep['regenerable']}.  Commands to free it (NOT run; the owner decides):"]
    for key, title in (("no_sudo", "no sudo"), ("needs_sudo", "needs sudo")):
        L.append(f"  {title}:")
        for c in rep["commands"][key] or [{"command": "(none)", "frees": "", "for": ""}]:
            L.append(f"    {c['command']}" + (f"    # {c['frees']}, {c['for']}" if c["frees"] else ""))
    L += ["", "ASK items need the owner; NEVER items (auto-runs, models, packs, Strata-data, benchsweep, backups) are never deleted."]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ the only two commands it runs
def run(argv, timeout=900):
    """df / du; a non-zero exit (du: permission denied somewhere) still returns what was printed."""
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"disk_report: {argv[0]} failed: {e}", file=sys.stderr)
        return ""
    return r.stdout


def low_priority():
    """['nice', '-n', '19', 'ionice', '-c', '3'] with whatever exists."""
    pre = []
    if shutil.which("nice"):
        pre += ["nice", "-n", "19"]
    if shutil.which("ionice"):
        pre += ["ionice", "-c", "3"]
    return pre


def main(argv=None, runner=run, home=None, prefix=None):
    ap = argparse.ArgumentParser(description="read-only disk report (deletes nothing)")
    ap.add_argument("--path", default="/", help="scan the filesystem that holds this path (default /); du -x stays on it")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--depth", type=int, default=3, help="du depth, 2-3 (default 3)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    home = home if home is not None else os.path.expanduser("~")
    df_rows = parse_df(runner(["df", "-P", "-k"]))
    du = parse_du(runner((low_priority() if prefix is None else prefix) + ["du", "-x", "-k", "-d", str(max(1, a.depth)), a.path]))
    rep = build_report(df_rows, du, a.path, a.top, home)
    print(json.dumps(rep, indent=1) if a.json else render(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
