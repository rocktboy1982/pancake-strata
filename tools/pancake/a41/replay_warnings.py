"""Replay every recorded A41 warning (hook_success attachments in ~/.claude/projects transcripts on the box) through the
new logic of read_before_edit_hook.py. Prints counts and writes one TSV row per warning to argv[1] if given.
Run: python3 -I replay_warnings.py [out.tsv]"""
import glob
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import read_before_edit_hook as h

root = os.path.expanduser("~/.claude/projects")
pat = re.compile(r"read-before-edit: (.+?) was not read in this session")
warns = {}
for f in glob.glob(root + "/**/*.jsonl", recursive=True):
    with open(f, errors="replace") as fh:
        for line in fh:
            if "read-before-edit: " not in line or '"hook_success"' not in line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            a = d.get("attachment") or {}
            if a.get("type") != "hook_success" or "read_before_edit_hook" not in (a.get("command") or ""):
                continue
            m = pat.search((a.get("stdout") or "") + (a.get("stderr") or ""))
            if not m:
                continue
            warns.setdefault(a["toolUseID"], dict(file=f, target=m.group(1), ts=d.get("timestamp"),
                                                  agent=d.get("agentId") or "main", cwd=d.get("cwd"),
                                                  session=d.get("sessionId")))
print("warnings (unique toolUseID):", len(warns))
res = Counter()
rows = []
for tid, w in sorted(warns.items(), key=lambda kv: kv[1]["ts"] or ""):
    target = w["target"]
    own_read = set()
    # own transcript: the file the warning sits in (agent file for a subagent, main file otherwise)
    own = h.reads_in_transcript(w["file"], w["cwd"], stop_id=tid)
    # Read-tool-only view of the same transcript, to separate Read from Bash
    tool_only = set()
    write_only = set()
    with open(w["file"], errors="replace") as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            c = (d.get("message") or {}).get("content")
            if not isinstance(c, list):
                continue
            stop = False
            for b in c:
                if isinstance(b, dict) and b.get("type") == "tool_use":
                    if b.get("id") == tid:
                        stop = True
                        break
                    if b.get("name") == "Read":
                        tool_only.add(h.norm((b.get("input") or {}).get("file_path", ""), d.get("cwd") or w["cwd"]))
                    elif b.get("name") == "Write":
                        write_only.add(h.norm((b.get("input") or {}).get("file_path", ""), d.get("cwd") or w["cwd"]))
            if stop:
                break
    if target in tool_only:
        cat = "own-transcript Read tool (old hook false alarm)"
    elif target in write_only:
        cat = "own-transcript Write tool, agent wrote the file itself"
    elif target in own:
        cat = "own-transcript Bash view or redirect-create"
    else:
        cat = "STILL FLAGGED"
    res[cat] += 1
    rows.append((w["ts"], w["agent"], cat, target))
for k, v in res.items():
    print(v, k)
print("by kind: main-session warnings", sum(1 for r in rows if r[1] == "main"),
      "subagent warnings", sum(1 for r in rows if r[1] != "main"))
print("still flagged by kind:", Counter("main" if r[1] == "main" else "subagent" for r in rows if r[2] == "STILL FLAGGED"))
print("first/last ts:", rows[0][0], rows[-1][0])
for r in rows:
    if r[2] == "STILL FLAGGED":
        print("FLAG", r[0], r[1], r[3])

if len(sys.argv) > 1:
    with open(sys.argv[1], "w") as out:
        out.write("\t".join(["ts", "agent", "new_logic", "path"]) + "\n")
        for r in rows:
            out.write("\t".join(x or "" for x in r) + "\n")
