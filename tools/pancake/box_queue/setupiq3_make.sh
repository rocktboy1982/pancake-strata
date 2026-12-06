#!/bin/sh
# setupiq3_make.sh (NOT RUN; PC-side text for the box): fetch branch setup3-iq3 (bundle setup3-iq3.bundle = origin/main..setup3-iq3), render the preset
# configs/pancake/flashnext-iq3_s-v0224-pancake-iq3-hip.json with the box paths, CHECK it equals the arena arm of spec 1121 (env, args), and write the
# spec 1140-v24-iq3s-setup-profile.json: arms iq3s-stack (the 1121 reference, resident mode) and setup-iq3 (the rendered profile, arena + overlap).
# The engine is the p24 build of spec 1121 (the profile is setup-side only: it changes no engine code).  Needs $D/setup3-iq3.bundle on the box and
# the commit 91375fa56 (origin/main) in $D/wt.  Assumes the spec folder $D/mrgwt/bench/specs (where 1121 / 1131 sit): adjust SPECDIR if not.
D=/home/dan/clone-of-d/pancake-box/leads-test
SPECDIR=${SPECDIR:-$D/mrgwt/bench/specs}
DATA=${STRATA_DATA:-/home/dan/clone-of-d/Strata-data}
[ -f $D/setup3-iq3.bundle ] || { echo "ERROR: $D/setup3-iq3.bundle missing (copy it first)"; exit 1; }
cd $D/wt && git cat-file -e 91375fa56 || { echo "ERROR: prerequisite 91375fa56 (origin/main) missing in $D/wt"; exit 1; }
git fetch -q -f ../setup3-iq3.bundle setup3-iq3:refs/heads/setup3iq3 || { echo "ERROR fetch"; exit 1; }
[ -d $D/setup3wt ] || git worktree add -q --detach ../setup3wt setup3iq3 || { echo "ERROR worktree"; exit 1; }
git -C $D/setup3wt checkout -q -f --detach setup3iq3 || { echo "ERROR checkout"; exit 1; }
mkdir -p $D/results; git -C $D/setup3wt log --oneline -1 | tee $D/results/setup3iq3-head.txt
python3 - "$D/setup3wt" "$SPECDIR" "$DATA" <<'PY' || { echo "ERROR render/check"; exit 1; }
import json, sys
wt, specdir, data = sys.argv[1:4]
pre = json.load(open(f"{wt}/configs/pancake/flashnext-iq3_s-v0224-pancake-iq3-hip.json"))
sub = lambda s: str(s).replace("<STRATA_DATA>", data).replace("<REPO>", wt)
env = {k: sub(v) for k, v in pre["env"].items() if k != "STRATA_HIPBLASLT_TUNING"}
args = {}
cur = None
for a in pre["args"]:
    a = sub(a)
    if a.startswith("--"):
        cur = a; args[cur] = ""
    else:
        args[cur] = (args[cur] + " " + a).strip()
ref = json.load(open(f"{specdir}/1121-v24-iq3s-arena.json"))["arms"]
arena = ref["arena-keep2-overlap"]
want_env = {k: v for k, v in arena["env"].items() if k != "STRATA_DECODE_TIMING"}
assert env == want_env, ("env differs from the 1121 arena arm", env, want_env)
for k, v in arena["args"].items():
    assert args[k] == sub(v), ("arg differs from the 1121 arena arm", k, args[k], sub(v))
assert pre["tokenizer"] and sub(pre["tokenizer"]) == sub(arena["config"]["tokenizer"]) and pre["model_name"] == arena["config"]["model_name"]
print("OK: the rendered profile config equals the arena-keep2-overlap arm of 1121 (env without STRATA_DECODE_TIMING, args, tokenizer, model_name)")
spec = json.load(open(f"{specdir}/1121-v24-iq3s-arena.json"))
exe = ref["iq3s-stack"]["exe"]
prof = {"exe": exe, "env": {**env, "STRATA_DECODE_TIMING": "1"}, "args": args,         # DECODE_TIMING in both arms: the harness's diagnostic, same as 1121
        "config": {"tokenizer": sub(pre["tokenizer"]), "model_name": pre["model_name"]}}
proof_common = ["STRATA_ADAPT_SWAPS_AUTO: swaps per round chosen online", r"STRATA_PROMPT_TAIL: \d+-token prompt",
                "STRATA_ADAPT_KMISS=2,4: the tier admits", r"STRATA_VERIFY_ECAP=0 \(changes the output\)"]
out = {"base": spec["base"], "drift_check": True, "lossy": True, "prefill": True, "cases": ["short", "edit"], "reps": 1,
       "note": "SETUP-PROFILE SMOKE (setup --profile pancake-iq3, branch setup3-iq3): the rendered profile config against the 1121 iq3s-stack reference, short and edit. "
               "CAP=58G is exported by the stage. If the arena line is absent from the setup-iq3 log (resident RAM mode instead) the arm is INERT; "
               "if the scope is OOM-killed the start fails. Expected: setup-iq3 equals the 1121 arena-keep2-overlap arm (+27..39% short, +21..46% edit against the stack).",
       "proof": {"iq3s-stack": proof_common + ["strata generate: resident RAM mode: [0-9.]+ GiB of experts in RAM"],
                 "setup-iq3": proof_common + ["expert arena:", "STRATA_ADAPT_OVERLAP"]},
       "stop": ["setup-iq3 proof lines count 0 (no 'expert arena:' line): INERT, not a result",
                "iq3s-stack differs from the 1121/1122 stack rows by more than 8% on short or edit: the box state changed",
                "a start killed by the memory scope (OOM) on setup-iq3: stop that arm, do not repeat without the owner"],
       "arms": {"iq3s-stack": ref["iq3s-stack"], "setup-iq3": prof}}
json.dump(out, open(f"{specdir}/1140-v24-iq3s-setup-profile.json", "w"), indent=1)
print("wrote", f"{specdir}/1140-v24-iq3s-setup-profile.json")
PY
echo "setupiq3_make done"
exit 0
