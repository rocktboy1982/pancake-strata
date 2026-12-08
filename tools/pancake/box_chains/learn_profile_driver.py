#!/usr/bin/env python3
"""learn_profile_driver.py - learn an expert profile ON THIS BOX from edit-like and code-like prompts (spec 617, arm plus-learned-profile).

One engine is started by hand in `--serve` mode with the stdin protocol of terminal/tools/force_check.py (`GEN <n> <ids>` lines in, `T <id>` / `DONE`
lines out, `QUIT` to leave).  The engine is started with `--expert-profile <seed profile>` (the preset's own) and `--expert-profile-save <OUT>
--expert-profile-save-every 0`: the adaptive tier counts what the requests route to and writes OUT on QUIT.  The prompts are slices of this repository's
own source files (code) followed by an edit instruction, plus short chat prompts, so the routing is that of an agent session.  Output of the run:
the profile at OUT, a JSON receipt next to it (prompts, tokens, seconds per request), and the engine log.  Nothing else is written.

    python3 learn_profile_driver.py --exe /home/dan/clone-of-d/pancake-box/leads-test/build-prefill/strata --out /home/dan/clone-of-d/pancake-box/leads-test/profiles/learned-edit.bin

The engine command line is printed first: <exe> --serve <the preset's args with --expert-profile-save added>, the preset's env, LD_LIBRARY_PATH = <rocm>/lib.
Idle box only (the wrapper learn-profile.v1.sh checks).  Spec 617 points `plus-learned-profile` at OUT: `--expert-profile <OUT>`.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(HERE.parent))
import rocm_root  # noqa: E402   (the one ROCm-root rule, tools/pancake/rocm_root.py)
sys.path.insert(0, str(REPO / "terminal" / "tools"))

INSTRUCTIONS = [
    "Rename the main function of this code to a clearer name and update every use. Show only the changed lines.",
    "Add a docstring and type hints to the first function. Show only the changed lines.",
    "There may be a bug in this code. Explain it in two sentences and give the fix as a diff.",
    "Write a unit test for the first function in this code.",
    "Refactor the longest function into two smaller ones. Show only the new code.",
    "Add error handling for a missing file and a bad value. Show only the changed lines.",
]
SHORT = [
    "Hi. In one sentence, what does a mixture-of-experts layer do?",
    "Give me a one-line shell command that counts lines in all .py files.",
    "What is the difference between a mutex and a semaphore? Two sentences.",
    "Write a Python one-liner that reverses a string.",
]
SOURCES = ["tools/pancake/abtest.py", "terminal/serve/server.py", "engine/src/core/arch_defaults.cpp", "tools/pancake/plan_page.py",
           "terminal/tools/force_check.py", "engine/src/prefill/gemm.cu", "tools/settings_register.py", "terminal/serve/startup_warm.py"]


def render(text, repo):
    return (text.replace("<REPO>", str(repo)).replace("<STRATA_DATA>", "/home/dan/clone-of-d/Strata-data")
                .replace("<MODELS>", "/home/dan/clone-of-d/models"))


def arg_value(args, flag):
    return args[args.index(flag) + 1] if flag in args else None


def build_prompts(tok, repo, n_edit, edit_tokens):
    """[(label, ids, max_new)]: edit-like turns (a code slice of ~edit_tokens + an instruction), interleaved with short chat turns."""
    out, shorts = [], iter(SHORT * 100)
    for i in range(n_edit):
        src = repo / SOURCES[i % len(SOURCES)]
        try:
            lines = src.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        start = (i * 137) % max(1, len(lines) - 60)
        text, ids = "", []
        for take in (60, 120, 240, 480, 960):
            text = "\n".join(lines[start:start + take]) + "\n\n" + INSTRUCTIONS[i % len(INSTRUCTIONS)]
            ids = tok.encode(text)
            if len(ids) >= edit_tokens:
                break
        out.append(("edit-%02d %s" % (i, src.name), ids[-edit_tokens:] if len(ids) > edit_tokens else ids, 128))
        if i % 2 == 1:
            out.append(("short-%02d" % i, tok.encode(next(shorts)), 96))
    return out


class Engine:
    def __init__(self, exe, args, env, cwd, log):
        self.errf = open(log, "wb")
        self.p = subprocess.Popen([exe, "--serve"] + args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errf, text=True,
                                  cwd=cwd, env=env, bufsize=1, start_new_session=True)

    def ready(self):
        for line in self.p.stdout:
            if line.startswith("READY"):
                return True
        return False

    def gen(self, ids, n):
        self.p.stdin.write("GEN %d %s\n" % (n, ",".join(map(str, ids))))
        self.p.stdin.flush()
        got = 0
        for line in self.p.stdout:
            if line.startswith("T "):
                got += 1
            elif line.startswith("DONE"):
                return got
            elif line.startswith("ERR"):
                raise SystemExit("engine: " + line.strip())
        raise SystemExit("the engine closed its output")

    def quit(self, wait=600):
        try:
            self.p.stdin.write("QUIT\n")
            self.p.stdin.flush()
            self.p.wait(timeout=wait)    # the profile is written while the engine leaves
        except Exception:
            try:
                os.killpg(self.p.pid, signal.SIGKILL)
            except Exception:
                self.p.kill()
        self.errf.close()
        return self.p.returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preset", default=str(REPO / "configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json"))
    ap.add_argument("--exe", required=True, help="the engine binary (the build of branch port/v0223-prefill)")
    ap.add_argument("--out", required=True, help="where the learned profile is written (spec 617: .../leads-test/profiles/learned-edit.bin)")
    ap.add_argument("--rocm", default=os.environ.get("ROCM") or rocm_root.resolve())
    ap.add_argument("--edit-turns", type=int, default=24)
    ap.add_argument("--edit-tokens", type=int, default=2000)
    ap.add_argument("--dry-run", action="store_true", help="print the command line and the prompt sizes, start nothing (needs the model files only for the tokenizer)")
    a = ap.parse_args()

    cfg = json.loads(render(Path(a.preset).read_text(encoding="utf-8"), REPO))
    args = list(cfg["args"])
    seed = arg_value(args, "--expert-profile")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for flag in ("--expert-profile-save", "--expert-profile-save-every"):
        if flag in args:
            i = args.index(flag)
            del args[i:i + 2]
    args += ["--expert-profile-save", str(out), "--expert-profile-save-every", "0"]
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("STRATA_"):
            env.pop(k)
    env.update({k: render(str(v), REPO) for k, v in (cfg.get("env") or {}).items()})
    env["LD_LIBRARY_PATH"] = a.rocm + "/lib:" + env.get("LD_LIBRARY_PATH", "")
    env["HIP_VISIBLE_DEVICES"] = "0"
    print("ENGINE COMMAND:", a.exe, "--serve", " ".join(args), flush=True)
    print("ENGINE ENV:", {k: v for k, v in env.items() if k.startswith(("STRATA_", "LD_LIBRARY", "HIP_"))}, flush=True)
    print("SEED PROFILE:", seed, "-> OUT:", out, flush=True)

    import strata_tokenizer as ST
    tok = ST.Tokenizer.from_gguf(arg_value(args, "--native"))
    prompts = build_prompts(tok, REPO, a.edit_turns, a.edit_tokens)
    print("PROMPTS: %d (%d tokens in all)" % (len(prompts), sum(len(p[1]) for p in prompts)), flush=True)
    if a.dry_run:
        return 0
    log = str(out) + ".engine.log"
    eng = Engine(a.exe, args, env, cfg.get("cwd"), log)
    receipt = {"command": [a.exe, "--serve"] + args, "seed": seed, "turns": []}
    t_start = time.time()
    if not eng.ready():
        print("ERROR the engine ended before READY (log %s)" % log, flush=True)
        eng.quit(30)
        return 2
    print("READY after %.0f s" % (time.time() - t_start), flush=True)
    for label, ids, n in prompts:
        t0 = time.time()
        got = eng.gen(ids, n)
        receipt["turns"].append({"label": label, "prompt_tokens": len(ids), "new_tokens": got, "seconds": round(time.time() - t0, 2)})
        print("%-28s %5d tokens in, %3d out, %.1f s" % (label, len(ids), got, time.time() - t0), flush=True)
    rc = eng.quit()
    ok = out.exists() and out.stat().st_size > 0
    receipt.update({"engine_rc": rc, "profile_bytes": out.stat().st_size if out.exists() else 0, "seconds": round(time.time() - t_start)})
    Path(str(out) + ".receipt.json").write_text(json.dumps(receipt, indent=1))
    print("PROFILE %s: %s (%d bytes, engine rc %s)" % (out, "written" if ok else "MISSING", receipt["profile_bytes"], rc), flush=True)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
