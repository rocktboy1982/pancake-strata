# one-off (owner 2026-11-28: 2 repeats are enough): end the s315 confirm once every arm has reps 0 and 1, between two engine starts
import json, os, signal, subprocess, time
TPID = 4149369
def mine():
    try: return b"315-v0223-confirm" in open(f"/proc/{TPID}/cmdline", "rb").read()
    except OSError: return False
while mine():
    have = {}
    for l in open("s315.jsonl"):
        try: d = json.loads(l)
        except ValueError: continue
        if d["arm"] != "warmup": have.setdefault(d["arm"], set()).add(d["rep"])
    if all({0, 1} <= have.get(a, set()) for a in ("base", "plus-expert-profile", "plus-combine-cpu")):
        if subprocess.run(["pgrep", "-x", "strata"], capture_output=True).returncode != 0:   # no engine loaded
            os.kill(TPID, signal.SIGTERM); print("stopped after 2 reps per arm", time.strftime("%T")); break
        time.sleep(2); continue
    time.sleep(10)
else:
    print("the s315 run ended by itself", time.strftime("%T"))
time.sleep(20)
print("engine processes left:", subprocess.run(["pgrep", "-x", "strata"], capture_output=True, text=True).stdout.split() or "none seen (the next queued test may start one after 60 s)")
print({k: sorted(v) for k, v in have.items()})
