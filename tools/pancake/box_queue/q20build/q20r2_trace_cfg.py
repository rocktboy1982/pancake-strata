#!/usr/bin/env python3
"""q20r2_trace_cfg.py - resolves ONE arm of a bench spec into the preset JSON that tools/pancake/conv_trace.py takes (exe, args, env, cwd, lib_dirs, tokenizer).
Same rules as tools/pancake/abtest.py make_config / render_preset (placeholders <REPO> <STRATA_DATA> <MODELS>; arm env/args/config/exe laid over the spec's base preset), re-implemented here
because abtest.py cannot be imported without POSIX os.sysconf only on Windows (the PC test); on the box the result is identical in content.  Stdlib only.
usage: q20r2_trace_cfg.py REPO_ROOT SPEC.json ARM OUT.json     (REPO_ROOT = the checkout whose configs/pancake/<base> and terminal/ the preset points into: the q20-r2 worktree)
"""
import json
import os
import sys

repo, spec_path, arm_name, out = sys.argv[1:5]
repo = os.path.abspath(repo).replace("\\", "/")


def render(text):
    return text.replace("<REPO>", repo).replace("<STRATA_DATA>", "/home/dan/clone-of-d/Strata-data").replace("<MODELS>", "/home/dan/clone-of-d/models")


spec = json.load(open(spec_path, encoding="utf-8"))
arm = spec["arms"][arm_name]
base = spec["base"]
c = json.loads(render(open(base if os.path.isabs(base) else os.path.join(repo, base), encoding="utf-8").read()))
for k, v in (arm.get("env") or {}).items():
    if v is None:
        c["env"].pop(k, None)
    else:
        c["env"][k] = render(str(v))
a = c["args"]
for k, v in (arm.get("args") or {}).items():
    if k in a:
        i = a.index(k)
        n = 2 if i + 1 < len(a) and not a[i + 1].startswith("--") else 1
        del a[i:i + n]
    if v is not None:
        a += [k] + ([render(str(v))] if v != "" else [])
for k, v in (arm.get("config") or {}).items():
    if v is None:
        c.pop(k, None)
    else:
        c[k] = render(v) if isinstance(v, str) else v
if arm.get("exe"):
    c["exe"] = arm["exe"] if os.path.isabs(arm["exe"]) else os.path.join(repo, arm["exe"])
json.dump(c, open(out, "w"), indent=1)
print("wrote", out, "exe", c["exe"], "args", len(c["args"]), "env", sorted(c.get("env", {})))
