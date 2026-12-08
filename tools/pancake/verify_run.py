#!/usr/bin/env python3
"""verify_run.py - the verification pipeline as ONE command (architecture item B7; stdlib only; tooling, no engine switch).

Today the steps of a careful operator are scattered: abtest.py (the run), proof_check.py, switch_report.py, the regime rule in box shell
functions (env-*.sh screen()), the drift base, quality_gate.py / task_gate.py / replay_turns.py, and the operator's memory as the glue.  Every
void run of the program is a requirement here: the harness that hardcoded LD_LIBRARY_PATH (10.2 arms ran on the 10.0 libraries, twice), the
first-run "table" arm that was the fallback, host tests UNAVAILABLE while the stage rc was 0, a PROMOTE line printed from slow base starts.

    verify_run.py preflight SPEC [--root DIR] [--harness FILE ...] [--kinds run,qg,tg,tgh,ppl] [--pid PID --expect-root ROOT]
        guards before any engine start: arm binaries exist, engine log writable, disk floor, no foreign engine, library root reachable and
        really passed on (the hardcoded-library-path void), model files that are HDD symlinks.  Exit 0 ok, 2 a guard failed.
    verify_run.py run SPEC --out RESULTS.jsonl [--tier screen|confirm] [--go]
        preflight, then abtest.py with the regime floor of the spec's long case and retries 2, then judge.  Without --go: the plan only.
    verify_run.py judge RESULTS [SPEC] [--floor recorded|table|none|N] [--out NAME] [--strict]
        RESULTS = the abtest jsonl, or the folder holding it (the per-attempt <arm>-r<rep>-a<attempt>.engine.log files are read when present;
        a stage .stdout is the fallback record source).  Writes <name>.verdict.json and .txt: per arm and case {value, fast_rows, base_ref,
        delta_pct, interval, state, reasons}.  State per arm: VOID > INERT > MUDDY > ORDER-EFFECT > VALID.  The stage rc is NOT the verdict:
        exit 0 whatever the states are (--strict: 1 when an arm is VOID / INERT / MUDDY).
    verify_run.py report VERDICT.json        markdown table for the ledger, facts only
    verify_run.py gates SPEC --arms a,b --kinds qg,tg,tgh,ppl [--go]     the gate runners with one arm set; without --go the plan only
    verify_run.py gate-class RESULT [...]    summarise finished gate output (verdict.json / task gate summary lines) with the A/B/C/D class
    verify_run.py lint-stage FILE [--stub-run]   box-script checklist (gate words, sh -n, sh -u, unguarded rm, missing rc)

Judging rules (the judge uses fast-regime starts only; a slow start is a retry that is discarded, never averaged; MEASURED rule source: TEST_LEDGER
T-1006 regime, T-1935/T-1936 s525 vs s525c, T-2089 iq3async2):
  * a start is SLOW when its recorded regime says so, or its cold prefill on the first long case is below the floor (--floor: "recorded" = the
    recorded regime, else the box screen() table 880/1500/1900/2000 by case; "table" = always the table; a number; "none");
  * an arm needs >= 2 fast rows on every short/edit case and >= 1 fast row on a long case (one request per start), else MUDDY;
  * base drift = late base against early base per case on fast rows; > 5% = ORDER-EFFECT: the arm is judged against the pooled rows of both
    bases and no PROMOTE stands;  `claim` is "gain" / "loss" only when the state is VALID, the interval is known and excludes 0, and the delta
    exceeds the base drift of the case; otherwise "none" (never a gain below the noise floor).
"""
import argparse
import collections
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import proof_check  # noqa: E402
import switch_report  # noqa: E402

VALID, MUDDY, VOID, INERT, ORDER = "VALID", "MUDDY", "VOID", "INERT", "ORDER-EFFECT"
RANK = {VALID: 0, ORDER: 1, MUDDY: 2, INERT: 3, VOID: 4}
WARM_ARM, DRIFT_ARM, DRIFT_WARN = "warmup", "base-late", 5.0            # abtest.py WARM_ARM / DRIFT_ARM / DRIFT_WARN (a test keeps them equal)
LONG_DEC = ("longdec10k", "longdec32k", "longdec64k", "longdec100k", "longdec128k")   # abtest.LONG_DEC
DISK_FLOOR_GIB = 25.0
MIN_ROWS_SHORT, MIN_ROWS_LONG = 2, 1
QG_MARGIN_PT, TG_MARGIN_PT = 0.5, 5.0                                   # token forcing / task gate margins (AGENTS.md, skill section 8)
# the engine-start busy patterns of abtest.py (a test keeps them equal): a foreign engine or test next to ours voids the run
BUSY = r"^[^ ]*python[0-9.]* ([^ ]+ )*[^ ]*tools/pancake/(abtest|restore_check)\.py( |$)|^[^ ]*/build-(hip|updated)/strata( |$)"
SERVER = r"^[^ ]*python[0-9.]* ([^ ]+ )*[^ ]*serve/server\.py ([^ ]+ )*--engine strata( |$)"
# words the box waiter treats as "a foreign test is running" (skill section 7, GATE-WORD RULE): only inside script files, never in a stage / ssh command line
GATE_WORDS = ("abtest", "strata", "ctest", "ninja", "cmake", "clang", "bench-", "quality_gate", "server.py", "force_check", "replay_turns",
              "build.sh", "smoke.py", "task_gate")
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 15: 2.13, 20: 2.09, 30: 2.04}


def is_long(c):
    return c.startswith("long")


def metric(c):
    """abtest.metric: the judged column of a case (prefill tok/s for a pure prefill case, else decode tok/s)."""
    return "prompt_tps" if is_long(c) and c not in LONG_DEC else "decode_tps"


def t95(df):
    if df < 1:
        return float("nan")
    keys = [k for k in sorted(T95) if k >= df]
    return T95[keys[0]] if keys else 1.96


def mean(xs):
    return sum(xs) / len(xs)


def sd(xs):
    if len(xs) < 2:
        return float("nan")
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


# ------------------------------------------------------------------------------------------------ records
ROW_TOK = re.compile(r"(?P<case>[a-z][a-z0-9]*) (?P<dec>[0-9.]+)(?:/(?P<pf>[0-9.]+)p (?P<n>\d+)t)?")
REP_LINE = re.compile(r"^rep (?P<rep>\d+) (?P<arm>\S+)\s+(?P<body>.*?)\s+foreign CPU")
PAUSE_LINE = re.compile(r"^REGIME-PAUSE (?P<arm>\S+?):")


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]


def records_from_stdout(text):
    """The records of a stage .stdout when the jsonl is gone: abtest prints one "rep R arm case value[/Np Nt] ..." line per attempt and a
    REGIME-PAUSE line when the start before it was slow.  Fields the line does not carry (noise, texts) are absent."""
    recs, nth = [], collections.Counter()
    for line in text.splitlines():
        m = REP_LINE.match(line)
        if m:
            rows = []
            for t in ROW_TOK.finditer(m["body"]):
                rows.append({"case": t["case"], "decode_tps": float(t["dec"]), "prompt_tps": float(t["pf"]) if t["pf"] else None,
                             "prompt": int(t["n"]) if t["n"] else None})
            key = (m["arm"], int(m["rep"]))
            recs.append({"rep": key[1], "arm": m["arm"], "attempt": nth[key], "clean": "NOISY" not in line, "rows": rows, "source": "stdout"})
            nth[key] += 1
            continue
        m = PAUSE_LINE.match(line)
        if m:
            for r in reversed(recs):
                if r["arm"] == m["arm"]:
                    r["regime"] = {"slow": True, "prefill": None, "load": None, "discarded": True}
                    break
    return recs


def find_sources(path):
    """RESULTS (jsonl or folder) -> (records, jsonl-or-stdout path, engine-log folder or None)."""
    p = Path(path)
    if p.is_dir():
        cands = sorted(p.glob("*.jsonl"))
        if cands:
            p = cands[0]
        else:
            outs = sorted(p.glob("*.stdout"))
            if not outs:
                raise SystemExit(f"verify_run: no .jsonl or .stdout in {path}")
            p = outs[0]
    if not p.exists():
        raise SystemExit(f"verify_run: {p} does not exist")
    if p.suffix == ".jsonl":
        recs = load_jsonl(p)
    else:
        recs = records_from_stdout(p.read_text(encoding="utf-8", errors="replace"))
    logs = p.with_suffix("")
    return recs, p, (logs if logs.is_dir() else None)


# ------------------------------------------------------------------------------------------------ regime
def table_floor(cases):
    """The box screen() rule (env-p24.sh): the regime prefill floor from the FIRST long case of the spec: 2000 for the 64K cases, 1900 for the
    32K ones, 1500 for long10k, 880 for long3k, else 0 (none)."""
    first = next((c for c in cases if is_long(c)), "")
    return 2000 if first in ("long64k", "longdec64k") else 1900 if first in ("long32k", "longdec32k") else 1500 if first == "long10k" else 880 if first == "long3k" else 0


def first_long_prefill(rec):
    for r in rec.get("rows", []):
        if is_long(r["case"]) and r.get("prompt_tps"):
            return r["prompt_tps"]
    return None


def start_state(rec, floor_mode, cases):
    """(fast, reason) of one engine start.  A recorded 'slow' always counts; the floor adds to it per floor_mode."""
    reg = rec.get("regime")
    if reg and reg.get("slow"):
        return False, f"slow start (recorded regime: prefill {reg.get('prefill')}, load {reg.get('load')} GiB/s)"
    pf = first_long_prefill(rec)
    if floor_mode == "none" or pf is None:
        return True, ""
    if floor_mode == "recorded":
        floor = 0 if reg else table_floor(cases)
    elif floor_mode == "table":
        floor = table_floor(cases)
    else:
        floor = float(floor_mode)
    if floor and pf < floor:
        return False, f"slow start (cold prefill {pf:.0f} tok/s < floor {floor:g})"
    return True, ""


# ------------------------------------------------------------------------------------------------ the void-run guards (pure, one function each)
def _hits(text, rx):
    return [(i + 1, ln.strip()) for i, ln in enumerate(text.splitlines()) if re.search(rx, ln)]


def _finding(code, state, hits, detail):
    return {"code": code, "state": state, "count": len(hits), "line": hits[0][1][:260] if hits else "", "detail": detail}


RX_VERSION = r"hipBLASLt version mismatch: file=(\d+) runtime=(\d+)"
RX_NO_TABLE = r"no (?:hipBLASLt )?tuning table"
RX_CANNOT_OPEN = r"cannot open tuning file"
RX_TUNING_OK = r"hipBLASLt tuning enabled \((\d+) rows"
TABLE_FALLBACK_OK_ENV = ("STRATA_HIPBLASLT_HEURISTIC", "STRATA_HIPBLASLT_AUTOTUNE")   # arms that mean to run without a table


def guard_version_mismatch(text, ctx=None):
    """The library the engine loaded is not the one the table was made for: every prompt GEMM ran on hipBLASEx.  The 10.2 arms of hlscreen / hlnk-run2 ran
    on the 10.0 libraries and printed this (hlreport: 'file=100500 runtime=100401')."""
    h = _hits(text, RX_VERSION)
    if not h:
        return []
    m = re.search(RX_VERSION, h[0][1])
    return [_finding("version_mismatch", VOID, h, f"table file={m[1]} but the loaded library is {m[2]}: the arm did not test what the spec says")]


def guard_no_tuning_table(text, ctx=None):
    """'no hipBLASLt tuning table for key ...' / 'STRATA_HIPBLASLT_WARN_MISSING: no tuning table in use': the table arm was the fallback.  An arm that is
    MEANT to have none (heuristic / autotune switches, or the spec's allow list) gets a note, not VOID."""
    h = _hits(text, RX_NO_TABLE)
    if not h:
        return []
    env = (ctx or {}).get("env") or {}
    meant = any(str(env.get(k, "")).strip().lower() not in ("", "0", "off", "false") for k in TABLE_FALLBACK_OK_ENV)
    return [_finding("no_tuning_table", "NOTE" if meant else VOID, h,
                     "no tuning table in use" + (" (this arm asks for the heuristic / autotune: expected)" if meant else ": prompt GEMMs ran on the fallback"))]


def guard_cannot_open_tuning(text, ctx=None):
    h = _hits(text, RX_CANNOT_OPEN)
    if not h:
        return []
    env = (ctx or {}).get("env") or {}
    meant = any(str(env.get(k, "")).strip().lower() not in ("", "0", "off", "false") for k in TABLE_FALLBACK_OK_ENV)
    return [_finding("cannot_open_tuning", "NOTE" if meant else VOID, h,
                     "the tuning file could not be opened (a missing / absent table path)" + (" (heuristic / autotune arm: expected)" if meant else ""))]


def tier_of_log(text):
    """abtest.tier_of's engine rules plus the resident mode: 'mmap' | 'arena' | 'resident' | None (a test keeps mmap / arena equal to abtest.tier_of)."""
    if any(s in text for s in ("experts via mmap", "not enough RAM for the expert arena", "mapping the experts from the model files")):
        return "mmap"
    if "expert arena:" in text or "experts loaded:" in text:
        return "arena"
    if re.search(r"resident RAM mode: [0-9.]+ GiB of experts in RAM", text):
        return "resident"
    m = re.search(r"capped: tier=(\w+)", text)
    return m[1] if m else None


def guard_tier(text, ctx=None):
    """The memory tier the spec expects (verify.tier: 'arena' | 'mmap' | 'resident', a leading '!' = anything but): a start in the other tier is a
    different experiment (the harness warned that attempts mixed arena and mmap)."""
    want = (ctx or {}).get("tier")
    if not want:
        return []
    got = tier_of_log(text)
    if got is None:
        return [{"code": "tier_unknown", "state": "NOTE", "count": 0, "line": "", "detail": f"expected tier {want}: the log says no tier"}]
    neg = want.startswith("!")
    bad = (got == want[1:]) if neg else (got != want)
    if not bad:
        return []
    ev = _hits(text, r"experts via mmap|expert arena:|experts loaded:|resident RAM mode:|capped: tier=")
    return [_finding("tier_mismatch", MUDDY, ev, f"expected tier {want}, the engine log shows {got}")]


def guard_proof(text, ctx=None):
    """Spec proof regexes (proof_check.py): a count of 0 = the arm's switch never ran = INERT."""
    pats = (ctx or {}).get("proof") or []
    if not pats:
        return []
    counts = proof_check.count_lines(text, pats)
    zero = [p for p, n in counts.items() if not n]
    return [{"code": "proof_zero", "state": INERT, "count": len(zero), "line": zero[0][:200], "detail": f"{len(zero)} of {len(pats)} proof regexes matched no line"}] if zero else []


def guard_switch_will_not_act(text, ctx=None):
    """'strata switch: NAME will not act: why' for a switch the arm set (switch_report.py): the switch did nothing."""
    env = (ctx or {}).get("env") or {}
    parsed = switch_report.parse(text)
    out = []
    for name in switch_report.switches(env):
        st = parsed.get(switch_report.short(name))
        if st and st[0] == switch_report.WILL_NOT:
            out.append({"code": "switch_will_not_act", "state": INERT, "count": 1, "line": f"{name}: {st[1]}"[:260],
                        "detail": f"{name} was set but the engine says it will not act"})
    return out


def guard_expect_lines(text, ctx=None):
    """verify.expect_log: regexes that MUST appear (the wrong binary / wrong engine path prints none of them): no strata-q36 line for a q36 spec, the
    build id line of the expected build, ..."""
    out = []
    for rx in (ctx or {}).get("expect_log") or []:
        if not re.search(rx, text):
            code = "no_q36_line" if "strata-q36" in rx else "expected_line_missing"
            out.append({"code": code, "state": VOID, "count": 0, "line": rx, "detail": f"no engine log line matches /{rx}/: the arm ran another binary or path"})
    return out


GUARDS = (guard_version_mismatch, guard_no_tuning_table, guard_cannot_open_tuning, guard_tier, guard_proof, guard_switch_will_not_act, guard_expect_lines)
Q36_RX = r"strata-q36: .*tensors \(layout checked\)"      # engine/src/qwen35/q36_engine.cu: printed on every q36 start after the weights are checked


def run_guards(text, ctx):
    """All log guards on the engine log text of ONE start -> findings, minus the codes the spec allows for this arm (ctx['allow'])."""
    allow = set((ctx or {}).get("allow") or [])
    return [f for g in GUARDS for f in g(text, ctx) if f["code"] not in allow]


def hdd_models(paths, resolver=os.path.realpath, hdd_roots=("/mnt/hdd",)):
    """Model files whose real path is on a spinning disk: [(path, real)].  A pack moved to the HDD and replaced by a symlink (the Q2_0 shard, state log
    2026-12-03 13:20: /mnt/hdd1/archive-pancake/models/Q2_0/...) makes every start read at ~0.15 GB/s: the run is MUDDY unless the spec allows it."""
    out = []
    for p in paths:
        real = str(resolver(p)).replace("\\", "/")
        if any(real.startswith(r) for r in hdd_roots):
            out.append((p, real))
    return out


def build_problems(exe, expected, reader=None):
    """verify.build: {"sha1": "...", "build_json": {"version": ...}}: the binary of the arm is the one the spec says (wrong-binary arms)."""
    import hashlib
    bad = []
    if not expected:
        return bad
    if expected.get("sha1"):
        try:
            h = hashlib.sha1(Path(exe).read_bytes()).hexdigest()
        except OSError as e:
            return [f"{exe}: cannot read ({e})"]
        if not h.startswith(expected["sha1"]):
            bad.append(f"{exe}: sha1 {h[:12]} differs from the expected {expected['sha1'][:12]}")
    if expected.get("build_json"):
        try:
            meta = json.loads((Path(exe).parent / "BUILD.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return bad + [f"{exe}: no BUILD.json beside the binary (spec expects {sorted(expected['build_json'])})"]
        for k, v in expected["build_json"].items():
            if str(meta.get(k)) != str(v):
                bad.append(f"{exe}: BUILD.json {k}={meta.get(k)!r}, expected {v!r}")
    return bad


# ---- library path (the hardcoded-LD_LIBRARY_PATH void)
RX_LD_ASSIGN = re.compile(r"LD_LIBRARY_PATH\s*=\s*[\"']?([^\s\"';]+)")
RX_ROOT = re.compile(r"core-(\d+\.\d+)")


def arm_rocm_root(env):
    """The ROCm root an arm asks for (abtest.rocm_root_for_config: STRATA_ROCM_ROOT, else ROCM_PATH of the arm env), or None."""
    for k in ("STRATA_ROCM_ROOT", "ROCM_PATH"):
        if (env or {}).get(k):
            return str(env[k]).rstrip("/")
    return None


def rocm_minor(path):
    m = RX_ROOT.search(path or "")
    return m[1] if m else None


def harness_libpath_problems(texts, arms):
    """texts: {name: source text} of the harness files (env-*.sh, runner python files); arms: {arm: env}.  A harness that ASSIGNS LD_LIBRARY_PATH to a
    fixed core-N.M root cannot run an arm that asks for another ROCm root unless the runner re-derives the path from STRATA_ROCM_ROOT (abtest.py does:
    rocm_root_for_config; p24wt's did not).  Returns [problem text]."""
    asked = {a: arm_rocm_root(e) for a, e in arms.items() if arm_rocm_root(e)}
    out = []
    for name, text in texts.items():
        honours = "rocm_root_for_config" in text
        for ln_no, ln in enumerate(text.splitlines(), 1):
            if ln.lstrip().startswith("#"):
                continue
            m = RX_LD_ASSIGN.search(ln)
            if not m or not RX_ROOT.search(m[1]) or honours:
                continue
            fixed = rocm_minor(m[1])
            for a, root in asked.items():
                if rocm_minor(root) and rocm_minor(root) != fixed:
                    out.append(f"{name}:{ln_no}: hardcodes LD_LIBRARY_PATH={m[1]} (ROCm {fixed}); arm {a} asks for {root}: it would run on the {fixed} libraries")
    return out


def environ_problems(environ_bytes, expect_root):
    """/proc/<pid>/environ of the warm-up engine (NUL separated) against the root the arm asked for: LD_LIBRARY_PATH must lead with <root>/lib."""
    env = dict(kv.split("=", 1) for kv in environ_bytes.decode("utf-8", "replace").split("\0") if "=" in kv)
    ld = env.get("LD_LIBRARY_PATH", "")
    want = expect_root.rstrip("/") + "/lib"
    first = ld.split(":")[0] if ld else ""
    return [] if first == want else [f"LD_LIBRARY_PATH of the engine process is {ld!r}, the arm asked for {want}"]


def stage_log_problems(text):
    """A stage that exits 0 while its own tests did not run (q20r2make: 'reported UNAVAILABLE/SKIPPED (targets not configured ...)', rc 0): the rc is not a
    result.  -> [line] of such statements."""
    rx = r"(UNAVAILABLE|SKIPPED)\b.*(targets? not configured|tests_pass=\[\])|host tests?[^\n]*(UNAVAILABLE|not run)"
    return [ln.strip()[:240] for ln in text.splitlines() if re.search(rx, ln)]


# ------------------------------------------------------------------------------------------------ judge
def arm_ctx(spec, arm):
    """Per-arm guard context from the spec: env, proof, allow (verify.allow[arm]), tier (verify.tier or verify.tier_by_arm[arm]), expect_log (+ q36)."""
    spec = spec or {}
    ver = spec.get("verify") or {}
    a = (spec.get("arms") or {}).get(arm) or {}
    exp = list(ver.get("expect_log") or []) + ([Q36_RX] if ver.get("q36") else [])   # q36 is declared by the spec (the one binary hands qwen35moe files to strata-q36)
    return {"env": a.get("env") or {}, "proof": (spec.get("proof") or {}).get(arm) or [], "allow": list((ver.get("allow") or {}).get(arm, [])) + list(ver.get("allow_all", [])),
            "tier": (ver.get("tier_by_arm") or {}).get(arm, ver.get("tier")), "expect_log": exp}


def engine_logs(logs_dir, arm):
    """{(rep, attempt): text} of the per-attempt engine logs abtest kept for an arm."""
    out = {}
    if logs_dir:
        for p in Path(logs_dir).glob(f"{arm}-r*-a*.engine.log"):
            m = switch_report.LOG_NAME.fullmatch(p.name)
            if m and m["arm"] == arm:
                out[(int(m["rep"]), int(m["attempt"]))] = p.read_text(errors="replace")
    return out


def case_stats(rows, c):
    key = metric(c)
    xs = [r[key] for r in rows if r["case"] == c and r.get(key) is not None]
    return xs


def delta_interval(xs, bs):
    """(delta %, half-width %) of mean(xs) against mean(bs); half-width None with fewer than 2 rows on either side."""
    d = (mean(xs) / mean(bs) - 1) * 100
    if len(xs) < 2 or len(bs) < 2:
        return d, None
    se = math.sqrt(sd(xs) ** 2 / len(xs) + sd(bs) ** 2 / len(bs))
    return d, t95(len(xs) + len(bs) - 2) * se / mean(bs) * 100


def judge(records, spec=None, logs_dir=None, floor="recorded", min_short=MIN_ROWS_SHORT, min_long=MIN_ROWS_LONG, name="", harness_promote=()):
    """The verdict dict of a finished run (see the module docstring).  records: abtest jsonl records; spec: the spec dict or None."""
    spec = spec or {}
    ver = spec.get("verify") or {}
    arms = [a for a in (spec.get("arms") or {}) if a != WARM_ARM] or list(dict.fromkeys(r["arm"] for r in records if r["arm"] != WARM_ARM))
    if DRIFT_ARM not in arms and any(r["arm"] == DRIFT_ARM for r in records):
        arms.append(DRIFT_ARM)
    seen = list(dict.fromkeys(x["case"] for r in records for x in r["rows"]))
    cases = [c for c in spec.get("cases", []) if c in seen] or seen
    if ver.get("regime_prefill_min") is not None:
        floor = str(ver["regime_prefill_min"])
    ref = arms[0]
    out = {"name": name, "reference": ref, "drift_arm": DRIFT_ARM if DRIFT_ARM in arms else None, "floor": floor, "cases": cases,
           "rules": {"drift_warn_pct": DRIFT_WARN, "min_fast_rows_short": min_short, "min_fast_rows_long": min_long}, "arms": {}, "drift": {}}
    fast_rows, starts = {}, {}
    for arm in arms:
        recs = [r for r in records if r["arm"] == arm]
        sts = [(r,) + start_state(r, floor, cases) for r in recs]
        starts[arm] = {"total": len(sts), "fast": sum(1 for s in sts if s[1]), "slow": [s[2] for s in sts if not s[1]]}
        fast_rows[arm] = [x for r, ok, _ in sts if ok for x in r["rows"]]
    # base drift per case (fast rows only)
    drift_case = {}
    if DRIFT_ARM in arms:
        for c in cases:
            e, l = case_stats(fast_rows[ref], c), case_stats(fast_rows[DRIFT_ARM], c)
            if e and l:
                drift_case[c] = (mean(l) / mean(e) - 1) * 100
    out["drift"] = {c: round(v, 2) for c, v in drift_case.items()}
    run_order = any(abs(v) > DRIFT_WARN for v in drift_case.values())   # one case over the limit: every label of the run is unconfirmed
    tiers = {}
    for arm in arms:
        t = [r.get("tier") for r in records if r["arm"] == arm and start_state(r, floor, cases)[0] and r.get("tier") not in (None, "unknown")]
        tiers[arm] = collections.Counter(t).most_common(1)[0][0] if t else None
    for arm in arms:
        reasons, state, cdict = [], VALID, {}
        s = starts[arm]
        if s["total"] == 0:
            state, reasons = MUDDY, ["no engine start recorded for the arm"]
        elif s["fast"] == 0:
            state, reasons = MUDDY, [f"no fast start: {s['total']} start(s), all slow ({s['slow'][0]})"]
        elif s["slow"]:
            reasons.append(f"{len(s['slow'])} slow start(s) discarded (a slow start is retried, never averaged)")
        for c in cases:
            xs = case_stats(fast_rows[arm], c)
            need = min_long if is_long(c) else min_short
            base_rows = case_stats(fast_rows[ref], c)
            late_rows = case_stats(fast_rows[DRIFT_ARM], c) if DRIFT_ARM in arms else []
            cs = {"metric": metric(c), "value": round(mean(xs), 2) if xs else None, "fast_rows": len(xs), "base_ref": None, "delta_pct": None,
                  "interval_pct": None, "claim": "none", "state": VALID, "reasons": []}
            cr = cs["reasons"]
            if len(xs) < need and arm != DRIFT_ARM:
                cs["state"] = MUDDY
                cr.append(f"{len(xs)} fast row(s) on {c} (need {need})")
            if arm == ref:
                cs["base_ref"] = cs["value"]
            elif arm != DRIFT_ARM and xs:
                if not base_rows:
                    cs["state"] = MUDDY
                    cr.append(f"the base has no fast row on {c}")
                else:
                    drift = drift_case.get(c)
                    pooled = base_rows + late_rows if (drift is not None and abs(drift) > DRIFT_WARN) else base_rows
                    if drift is not None and abs(drift) > DRIFT_WARN:
                        cs["state"] = MUDDY if cs["state"] == MUDDY else ORDER
                        cr.append(f"base drift {drift:+.1f}% > {DRIFT_WARN:g}%: judged against both bases, unconfirmed")
                    elif DRIFT_ARM in arms and not late_rows:
                        cs["state"] = MUDDY
                        cr.append(f"the late base has no fast row on {c}: drift unknown")
                    elif DRIFT_ARM not in arms:
                        cr.append("no late base arm: drift unknown")
                    d, half = delta_interval(xs, pooled)
                    cs["base_ref"] = round(mean(pooled), 2)
                    cs["delta_pct"] = round(d, 2)
                    cs["interval_pct"] = None if half is None else [round(d - half, 2), round(d + half, 2)]
                    floor_pct = abs(drift) if drift is not None else 0.0
                    if cs["state"] == VALID:
                        if half is None:
                            cr.append("one row on a side: no interval, no claim")
                        elif d - half > 0 and d > floor_pct:
                            cs["claim"] = "gain"
                        elif d + half < 0 and -d > floor_pct:
                            cs["claim"] = "loss"
                        else:
                            cr.append("delta inside the noise band: no claim")
            if run_order and cs["claim"] in ("gain", "loss"):
                cs["claim"] = "unconfirmed-" + cs["claim"]
                cr.append("base drift over the limit on some case: the claim is unconfirmed")
            cdict[c] = cs
            if arm != DRIFT_ARM and RANK[cs["state"]] > RANK[state]:
                state = cs["state"]
            reasons += [f"{c}: {x}" for x in cr if cs["state"] != VALID or "no claim" not in x]
        if arm not in (ref, DRIFT_ARM) and tiers.get(arm) and tiers.get(ref) and tiers[arm] != tiers[ref] and not ver.get("allow_tier_change"):
            state = max(state, MUDDY, key=RANK.get)
            reasons.append(f"memory tier {tiers[arm]} differs from the reference's {tiers[ref]}: only same-tier runs compare (verify.allow_tier_change accepts it)")
            for cs in cdict.values():
                cs["claim"] = "none"
        # guards over the engine logs of every start of the arm
        guards, logs = [], engine_logs(logs_dir, arm)
        if logs_dir is None or not logs:
            guards_run = False
            if (spec.get("proof") or {}).get(arm) or arm_ctx(spec, arm)["env"]:
                reasons.append("no engine logs kept: proof / void guards NOT run (unverified)")
        else:
            guards_run = True
            ctx = arm_ctx(spec, arm)
            alltext = "".join(logs[k] for k in sorted(logs))
            per_start = [f for k in sorted(logs) for f in run_guards(logs[k], {**ctx, "proof": []})]
            proof = guard_proof(alltext, {"proof": [p for p in ctx["proof"]]}) if ctx["proof"] else []
            guards = [f for f in per_start + proof if f["code"] not in ctx["allow"]]
            seen = {}
            for f in guards:
                seen.setdefault(f["code"], f)
            guards = list(seen.values())
            for f in guards:
                if f["state"] in RANK and RANK[f["state"]] > RANK[state]:
                    state = f["state"]
                if f["state"] in RANK:
                    reasons.append(f"guard {f['code']}: {f['detail']}")
        if arm == DRIFT_ARM:
            state = VALID if s["fast"] else MUDDY
        if state == VALID and (run_order and arm not in (ref, DRIFT_ARM) or any(c["state"] == ORDER for c in cdict.values())):
            state = ORDER
        promoted = arm in set(harness_promote)
        if promoted and not any(c["claim"] == "gain" for c in cdict.values()):
            slow_ref = starts[ref]["slow"]
            reasons.append("the harness printed PROMOTE; the fast rows do not support a gain: harness line not trusted"
                           + (f" (the base had {len(slow_ref)} slow start(s))" if slow_ref else ""))
        out["arms"][arm] = {"state": state, "harness_promote": promoted, "reasons": reasons, "starts": {"total": s["total"], "fast": s["fast"], "slow_discarded": len(s["slow"])},
                            "guards_run": guards_run, "guards": guards, "cases": cdict}
    return out


def verdict_text(v):
    lines = [f"verdict {v['name']}: reference {v['reference']}, late base {v['drift_arm'] or 'none'}, floor {v['floor']}; "
             f"drift " + ("  ".join(f"{c} {d:+.1f}%" for c, d in v["drift"].items()) or "n/a")]
    for arm, a in v["arms"].items():
        st = a["starts"]
        lines.append(f"{arm:24s} {a['state']:13s} starts {st['total']} (fast {st['fast']}, slow discarded {st['slow_discarded']})")
        for c, cs in a["cases"].items():
            iv = "" if not cs["interval_pct"] else f" [{cs['interval_pct'][0]:+.1f}, {cs['interval_pct'][1]:+.1f}]"
            dl = "" if cs["delta_pct"] is None else f" delta {cs['delta_pct']:+.1f}%{iv} vs {cs['base_ref']}"
            lines.append(f"    {c:12s} {cs['state']:13s} value {cs['value']} rows {cs['fast_rows']}{dl} claim {cs['claim']}")
        for r in a["reasons"]:
            lines.append(f"    - {r}")
    return "\n".join(lines) + "\n"


def write_verdict(v, base_path):
    base = Path(base_path)
    base.with_suffix(".verdict.json").write_text(json.dumps(v, indent=1) + "\n")
    base.with_suffix(".verdict.txt").write_text(verdict_text(v))
    return base.with_suffix(".verdict.json"), base.with_suffix(".verdict.txt")


def report_md(v):
    """Markdown rows for the ledger: facts only (values, rows, deltas, states and reasons as the verdict file holds them)."""
    rows = ["| arm | case | state | value | fast rows | base | delta % | interval % | claim | reasons |", "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, a in v["arms"].items():
        for c, cs in a["cases"].items():
            iv = "" if not cs["interval_pct"] else f"[{cs['interval_pct'][0]:+.1f}, {cs['interval_pct'][1]:+.1f}]"
            rows.append(f"| {arm} | {c} | {cs['state']} | {cs['value']} | {cs['fast_rows']} | {cs['base_ref']} | "
                        f"{'' if cs['delta_pct'] is None else format(cs['delta_pct'], '+.1f')} | {iv} | {cs['claim']} | {'; '.join(cs['reasons'])} |")
    rows.append("")
    rows.append("| arm | verdict | starts (fast / slow discarded) | guards |")
    rows.append("|---|---|---|---|")
    for arm, a in v["arms"].items():
        rows.append(f"| {arm} | {a['state']} | {a['starts']['fast']} / {a['starts']['slow_discarded']} | "
                    f"{', '.join(g['code'] for g in a['guards']) or ('none' if a['guards_run'] else 'not run')} |")
    return "\n".join(rows) + "\n"


# ------------------------------------------------------------------------------------------------ preflight
def foreign_engines(cmdlines):
    """cmdlines: {pid: command line} of the other processes -> the ones that make a start unsafe (abtest.busy_processes' rule)."""
    rx = re.compile(f"{BUSY}|{SERVER}")
    return {pid: c for pid, c in cmdlines.items() if rx.search(c)}


def render_text(text, root):
    """abtest.render_preset: <REPO>, <STRATA_DATA>, <MODELS> filled the way the harness fills them."""
    return (text.replace("<REPO>", str(Path(root).resolve()).replace("\\", "/")).replace("<STRATA_DATA>", "/home/dan/clone-of-d/Strata-data")
            .replace("<MODELS>", "/home/dan/clone-of-d/models"))


def spec_arm_exe(spec, arm, base_cfg=None):
    a = (spec.get("arms") or {}).get(arm) or {}
    return a.get("exe") or spec.get("exe") or (base_cfg or {}).get("exe")


def model_paths(base_cfg):
    """Paths in a preset's args that are model / pack files (values after --model, -m, --draft-model, --expert-profile ... and any .gguf / .bin)."""
    args = [str(x) for x in (base_cfg or {}).get("args", [])]
    out = [a for a in args if a.lower().endswith((".gguf", ".bin", ".safetensors"))]
    return list(dict.fromkeys(out))


def preflight(spec, root=ROOT, harness_texts=None, kinds=("run",), base_cfg=None, free_gib=None, cmdlines=None, exists=os.path.exists,
              resolver=os.path.realpath, environ=None):
    """The guards before any start -> [{check, ok, detail}].  Everything environmental is injectable (the tests run it on a tree without a box)."""
    res = []

    def add(check, ok, detail=""):
        res.append({"check": check, "ok": bool(ok), "detail": detail})

    if base_cfg is None and spec.get("base"):
        p = Path(spec["base"]) if os.path.isabs(spec["base"]) else Path(root) / spec["base"]
        try:   # the placeholders abtest.render_preset fills (a test keeps them equal)
            base_cfg = json.loads(render_text(p.read_text(encoding="utf-8-sig"), root))
        except (OSError, ValueError):
            add("base_preset", False, f"cannot read the base preset {p}")
    arms = [a for a in (spec.get("arms") or {})]
    for a in arms:
        exe = spec_arm_exe(spec, a, base_cfg)
        if exe:
            add(f"exe:{a}", exists(exe), str(exe))
        elif not (spec.get("arms") or {}).get(a, {}).get("exe"):
            continue
    log = (base_cfg or {}).get("log")
    if log:
        parent = Path(log).parent
        add("engine_log_dir", exists(parent) and os.access(parent, os.W_OK) if exists(parent) else False, str(parent))
    if free_gib is None:
        try:
            free_gib = shutil.disk_usage(root).free / 2 ** 30
        except OSError:
            free_gib = None
    if free_gib is not None:
        add("disk_floor", free_gib >= DISK_FLOOR_GIB, f"{free_gib:.1f} GiB free, floor {DISK_FLOOR_GIB:g}")
    if cmdlines is not None:
        fe = foreign_engines(cmdlines)
        add("box_idle", not fe, "; ".join(f"pid {p}: {c[:100]}" for p, c in list(fe.items())[:3]) or "no foreign engine or test")
    arms_env = {a: (spec.get("arms") or {}).get(a, {}).get("env") or {} for a in arms}
    texts = dict(harness_texts or {})
    for k in kinds:   # the in-repo runners: abtest.py (also under task_gate.py) re-derives LD_LIBRARY_PATH from STRATA_ROCM_ROOT; quality_gate.py takes it from rocm_root.py (same rule)
        fname = RUNNER_FILES.get(k)
        if fname and (HERE / fname).exists():
            texts.setdefault(f"tools/pancake/{fname}", (HERE / fname).read_text(encoding="utf-8", errors="replace"))
    for prob in harness_libpath_problems(texts, arms_env):
        add("library_path", False, prob)
    if not any(r["check"] == "library_path" for r in res) and any(arm_rocm_root(e) for e in arms_env.values()):
        add("library_path", True, "no harness file assigns a fixed LD_LIBRARY_PATH that conflicts with an arm's ROCm root")
    if environ is not None:
        for a, root_ in [(a, arm_rocm_root(e)) for a, e in arms_env.items() if arm_rocm_root(e)][:1]:
            for prob in environ_problems(environ, root_):
                add("proc_environ", False, prob)
    if not (spec.get("verify") or {}).get("allow_hdd"):
        for p, real in hdd_models(model_paths(base_cfg), resolver):
            add("model_on_hdd", False, f"{p} -> {real}: reads come from the HDD (spec verify.allow_hdd to accept)")
    return res


def preflight_ok(res):
    return all(r["ok"] for r in res)


# ------------------------------------------------------------------------------------------------ run
def abtest_command(spec_path, out, tier="screen", python=None, regime_pause=10, retries=2, floor=None, spec=None):
    """The abtest.py command line of a careful screen: the regime floor of the spec's long case (the box screen() table), --regime-all, retries."""
    spec = spec if spec is not None else json.loads(Path(spec_path).read_text(encoding="utf-8"))
    pmin = floor if floor is not None else table_floor(spec.get("cases") or [])
    return [python or sys.executable, str(HERE / "abtest.py"), str(spec_path), "--tier", tier, "--regime-all", "--regime-prefill-min", str(pmin),
            "--regime-retries", str(retries), "--regime-pause", str(regime_pause), "--out", str(out)]


# ------------------------------------------------------------------------------------------------ gates
GATE_KINDS = ("qg", "tg", "tgh", "ppl", "wkl")
RUNNER_FILES = {"run": "abtest.py", "tg": "abtest.py", "tgh": "abtest.py", "qg": "quality_gate.py"}   # the file whose LD_LIBRARY_PATH handling a kind depends on


def trim_spec(spec, arms):
    """The same arm set for every gate: the spec with exactly `arms` (the first is the reference), in that order; no warmup, no late base."""
    missing = [a for a in arms if a not in (spec.get("arms") or {})]
    if missing:
        raise SystemExit(f"verify_run: arms not in the spec: {missing}")
    if len(arms) < 2:
        raise SystemExit("verify_run: a gate needs the reference and at least one candidate arm")
    return {**{k: v for k, v in spec.items() if k not in ("arms", "proof", "predict", "stop", "cases", "drift_check")}, "arms": {a: spec["arms"][a] for a in arms}}


def gate_commands(spec_path, outdir, kinds, python=None, history_set=None, qg_set=None, ppl_args=None, tasks=None):
    """kind -> command line.  qg: quality_gate.py (reference scored twice, 0.5 pt), tg: task_gate.py default set (reference once per run pair, 5 pts), tgh: the history set
    (100 tasks x 3 reps, --tasks-only), ppl: ppl_gate.py, wkl: NOT IMPLEMENTED (spec only)."""
    py = python or sys.executable
    o = Path(outdir)
    cmds = {}
    for k in kinds:
        if k == "qg":
            cmds[k] = [py, str(HERE / "quality_gate.py"), str(spec_path), "--out", str(o / "qg")] + (["--set", qg_set] if qg_set else [])
        elif k == "tg":
            cmds[k] = [py, str(HERE / "task_gate.py"), str(spec_path), "--out", str(o / "tg")] + (["--tasks", tasks] if tasks else [])
        elif k == "tgh":
            if not history_set:
                raise SystemExit("verify_run: the history gate needs --history-set (the repo-history task set is not in this tree)")
            cmds[k] = [py, str(HERE / "task_gate.py"), str(spec_path), "--out", str(o / "tgh"), "--tasks", history_set, "--limit", "100", "--reps", "3", "--tasks-only"]
        elif k == "ppl":
            cmds[k] = [py, str(HERE / "ppl_gate.py"), "run", str(spec_path), "--out", str(o / "ppl")] + list(ppl_args or [])
        elif k == "wkl":
            cmds[k] = None
        else:
            raise SystemExit(f"verify_run: unknown gate kind {k!r} (one of {', '.join(GATE_KINDS)})")
    return cmds


def window_kl_spec():
    """SPEC ONLY (not implemented): the window-forcing KL harness for verify caps (ECAP / WBUDGET).  token forcing and --kld-eval never run the verify
    window with its caps on a forced continuation, so a cap's approximation error is invisible to them."""
    return {"status": "NOT IMPLEMENTED",
            "needs": ["an engine hook that takes the forced continuation INSIDE a verify window with the cap on (STRATA_FOLLOW already forces the accepted token; the window rows' "
                      "FP32 head logits come out through STRATA_FOLLOW_LOGPOS)",
                      "the same windows with the cap off (reference) on the same tokens: one scoring each, same prompt cache state",
                      "KL(ref || cap) per window position from the top-K log-probabilities (score --topk 10) and the mismatch rate at the window rows only"],
            "report": "per window size (rows 1..N): mean KL, p99 KL, top-1 flip rate, positions; gate = same margins as token forcing (0.5 pt rate rule)",
            "why_missing": "force_check.py scores decode windows through STRATA_FOLLOW but never compares a capped window with an uncapped one"}


QG_VERDICT = re.compile(r"\"verdict\": \"(PASS|REJECT|INCONCLUSIVE)\"")
TG_LINE = re.compile(r"^\S+ (?P<arm>\S+): (?P<verdict>PASS|REJECT|INCONCLUSIVE) success (?P<k>\d+)/(?P<n>\d+) = [0-9.]+%, diff (?P<diff>[+-][0-9.]+) pts, "
                     r"95% interval \[(?P<lo>[+-][0-9.]+), (?P<hi>[+-][0-9.]+)\]")


def gate_class(verdicts):
    """PROVISIONAL class of an arm from its gate results [{kind, verdict, diff, margin, loss_direction}] (the B3 definitions are not in this tree; this follows the
    wording of the state log, 'class A = NO LOSS BEYOND NOISE'):  A every gate PASS;  B no REJECT, some INCONCLUSIVE, every point estimate inside its margin;
    C no REJECT, some INCONCLUSIVE with a point loss beyond the margin;  D any REJECT.  UNVERIFIED mapping: change here and in its test together."""
    if not verdicts:
        return "none"
    if any(v["verdict"] == "REJECT" for v in verdicts):
        return "D"
    if all(v["verdict"] == "PASS" for v in verdicts):
        return "A"
    loss = [v for v in verdicts if v["verdict"] == "INCONCLUSIVE" and v.get("loss") is not None and v["loss"] > v["margin"]]
    return "C" if loss else "B"


def parse_qg_verdict(json_text):
    d = json.loads(json_text)
    return {"kind": "qg", "verdict": d["verdict"], "diff": d.get("diff_pts"), "margin": QG_MARGIN_PT, "loss": d.get("diff_pts"),
            "ci": d.get("diff_ci90_pts")}


def parse_tg_summary(text):
    """Arm lines of a task gate summary (the reference has no verdict word) -> {arm: gate entry}; loss = -diff (a lower pass rate is the loss)."""
    out = {}
    for ln in text.splitlines():
        m = TG_LINE.match(ln)
        if m:
            diff = float(m["diff"])
            out[m["arm"]] = {"kind": "tg", "verdict": m["verdict"], "diff": diff, "margin": TG_MARGIN_PT, "loss": -diff, "ci": [float(m["lo"]), float(m["hi"])]}
    return out


# ------------------------------------------------------------------------------------------------ lint-stage
UNSET_OK = set("HOME PATH PWD USER SHELL TMPDIR IFS OPTIND OPTARG LINENO RANDOM HOSTNAME PS1 UID EUID PPID 0 1 2 3 4 5 6 7 8 9 # ? $ ! @ * -".split())
RX_ASSIGN = re.compile(r"(?:^\s*|[;&|{(]\s*|\bexport\s+|\blocal\s+|\bfor\s+|\bread\s+(?:-\w+\s+)*)([A-Za-z_][A-Za-z0-9_]*)=")
RX_FOR = re.compile(r"\bfor\s+([A-Za-z_]\w*)\s+in\b")
RX_READ = re.compile(r"\bread\s+(?:-\w+\s+)*((?:[A-Za-z_]\w*\s*)+)")
RX_VAR = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)([^}]*)\}|([A-Za-z_][A-Za-z0-9_]*))")


def strip_comment(line):
    out, q = [], ""
    for i, ch in enumerate(line):
        if q:
            if ch == q:
                q = ""
        elif ch in "'\"":
            q = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t;"):
            break
        out.append(ch)
    return "".join(out)


def lint_stage_text(text, name="stage"):
    """Checklist for a box script or a stages.txt-style file ('name|quiet_min|command' lines).  -> [{code, line, text, severity}].  A checklist, not a guarantee:
    scripts written on the PC and never run on the box failed at their first run (audit lesson); run them through `sh -u` with stubs as well (--stub-run)."""
    f = []

    def add(code, ln, txt, sev="ERROR"):
        f.append({"code": code, "line": ln, "text": txt.strip()[:200], "severity": sev})

    lines = text.splitlines()
    stage_lines = [i for i, l in enumerate(lines, 1) if re.match(r"^[A-Za-z0-9_.-]+\|\d+\|", l)]
    for i in stage_lines:
        cmd = lines[i - 1].split("|", 2)[2]
        hit = next((w for w in GATE_WORDS if w in cmd), None)   # the waiter matches the substring, case-sensitive
        if hit:
            add("gate_word_in_stage_line", i, f"{hit!r} in the command line: put it inside a script file (sh name.sh)")
    for i, l in enumerate(lines, 1):
        s = strip_comment(l)
        if i in stage_lines:
            continue
        if re.match(r"\s*(ssh|scp)\b", s):
            for w in GATE_WORDS:
                if w in s:
                    add("gate_word_in_ssh_line", i, f"{w!r} in an ssh / scp command line (the waiter and the classifier read it)")
                    break
        if re.search(r"\brm\b", s) and not re.match(r"\s*#", l):
            args = re.split(r"\brm\b", s, maxsplit=1)[1]
            if "$" in args and not re.search(r"\$\{[A-Za-z_]\w*:\?", args):
                add("unguarded_rm", i, "rm with a variable path and no ${VAR:?} guard (an unset variable deletes the wrong tree)")
            elif re.search(r"-\w*r\w*f?\s+(/|\*|~)(\s|$)", args):
                add("unguarded_rm", i, "recursive rm of a root-like path")
    body = "\n".join(strip_comment(l) for l in lines)
    is_script = not stage_lines
    if is_script and re.search(r"\bexit\b|\bsay\b|\bfail\b", body) and not re.search(r"\.rc\b|DONE rc=|rc=\$", body):
        add("missing_rc_write", 0, "no results/<name>.rc and no 'DONE rc=' line: the stage rc is the only record of success (and rc is not the verdict)", "WARN")
    if is_script and re.search(r"\bpgrep\b|\bpkill\b", body) and re.search(r"pkill\s+-f", body):
        add("pkill_f", 0, "pkill -f can kill a foreign engine (skill: never pkill -f)")
    # sh -u heuristic: a $VAR with no default that is never assigned / sourced-from-a-known-file / a for or read target
    assigned = set(UNSET_OK)
    for l in lines:
        s = strip_comment(l)
        assigned |= set(RX_ASSIGN.findall(s)) | set(RX_FOR.findall(s))
        for m in RX_READ.finditer(s):
            assigned |= set(m[1].split())
    sources = re.findall(r"(?:^|\s)(?:\.|source)\s+(\S+)", body)
    if is_script:
        for i, l in enumerate(lines, 1):
            s = strip_comment(l)
            for m in RX_VAR.finditer(s):
                var, rest, plain = m[1], m[2], m[3]
                v = var or plain
                if var and rest[:1] in (":", "-", "+", "=", "?") or v in assigned:
                    continue
                if not sources:
                    add("unset_variable", i, f"${v} is used and never assigned in this file (sh -u aborts on it)")
                    assigned.add(v)
                else:
                    add("unset_variable_sourced", i, f"${v} is not assigned here; it must come from {sources[0]} (check that file)", "WARN")
                    assigned.add(v)
    return f


def sh_syntax(path, sh="sh"):
    """`sh -n FILE` -> (ok, stderr).  None when no sh is found."""
    exe = shutil.which(sh)
    if not exe:
        return None, "no sh on this machine"
    r = subprocess.run([exe, "-n", str(path)], capture_output=True, text=True)
    return r.returncode == 0, r.stderr.strip()


def stub_run(path, extra_env=None, timeout=20, sh="sh"):
    """The stub-run recipe: run the script under `sh -u` in a throw-away directory with stub executables (exit 0, print their name) for every external command it
    calls first on a line, and with HOME / TMPDIR inside that directory.  -> (rc, stderr).  Catches unbound variables and syntax errors; says nothing about
    what the real commands would do.  Never touches the network or a GPU: the stubs replace ssh, scp, sudo, python, ..."""
    import tempfile
    exe = shutil.which(sh)
    if not exe:
        return None, "no sh on this machine"
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    builtin = set("cd echo exit export set unset test [ . source read return shift if then else elif fi for do done while case esac in true false : eval exec wait trap printf pwd umask".split())
    cmds = set()
    for l in text.splitlines():
        s = strip_comment(l).strip()
        m = re.match(r"(?:[A-Za-z_]\w*=\S*\s+)*([A-Za-z_][\w.+-]*)\b", s)
        if m and m[1] not in builtin and not re.match(r"[A-Za-z_]\w*\s*\(\)", s) and "=" not in s.split()[0]:
            cmds.add(m[1])
    with tempfile.TemporaryDirectory() as d:
        bindir = Path(d) / "bin"
        bindir.mkdir()
        for c in sorted(cmds):
            if c in ("sh", "bash"):
                continue
            p = bindir / c
            rc_stub = 1 if c in ("pgrep", "pidof", "fuser", "lsof", "mountpoint") else 0   # "nothing found": a wait-while-busy loop must end
            p.write_text("#!/bin/sh\necho \"stub " + c + " $*\"\nexit " + str(rc_stub) + "\n")
            p.chmod(0o755)
        env = {"PATH": str(bindir) + os.pathsep + os.environ.get("PATH", ""), "HOME": d, "TMPDIR": d}
        env.update(extra_env or {})
        try:
            r = subprocess.run([exe, "-u", str(Path(path).resolve())], capture_output=True, text=True, cwd=d, env=env, timeout=timeout)
        except subprocess.TimeoutExpired:
            return 124, f"no end after {timeout} s with stubs (a wait loop the stubs cannot satisfy?)"
        return r.returncode, r.stderr.strip()[-600:]


# ------------------------------------------------------------------------------------------------ command line
def load_spec(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


PROMOTE_LINE = re.compile(r"^  (?P<arm>\S+)\s+.*->\s+PROMOTE to confirm")


def harness_promotes(stdout_path):
    """Arms the abtest harness itself labelled 'PROMOTE to confirm' in the stage .stdout beside the jsonl (read-only cross-check, never trusted as a verdict)."""
    p = Path(stdout_path).with_suffix(".stdout")
    if not p.is_file():
        return set()
    return {m["arm"] for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if (m := PROMOTE_LINE.match(ln))}


def cmd_judge(a):
    recs, src, logs = find_sources(a.results)
    spec = load_spec(a.spec) if a.spec else {}
    floor = a.floor
    v = judge(recs, spec, logs, floor=floor, name=a.out or src.stem, harness_promote=harness_promotes(src))
    base = Path(src).parent / (a.out or src.stem)
    jp, tp = write_verdict(v, base)
    sys.stdout.write(verdict_text(v))
    print(f"wrote {jp} and {tp}")
    bad = [x for x, y in v["arms"].items() if y["state"] in (VOID, INERT, MUDDY)]
    return 1 if (a.strict and bad) else 0


def cmd_preflight(a):
    spec = load_spec(a.spec)
    harness = {Path(p).name: Path(p).read_text(encoding="utf-8", errors="replace") for p in a.harness or []}
    environ = None
    if a.pid:
        try:
            environ = Path(f"/proc/{a.pid}/environ").read_bytes()
        except OSError as e:
            print(f"verify_run: cannot read /proc/{a.pid}/environ ({e})", file=sys.stderr)
            return 1
    cmdlines = None
    if os.path.isdir("/proc"):
        cmdlines = {}
        for p in Path("/proc").iterdir():
            if p.name.isdigit() and int(p.name) != os.getpid():
                try:
                    cmdlines[int(p.name)] = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").rstrip()
                except OSError:
                    pass
    res = preflight(spec, root=Path(a.root), harness_texts=harness, kinds=tuple(a.kinds.split(",")), cmdlines=cmdlines, environ=environ)
    for r in res:
        print(f"{'ok  ' if r['ok'] else 'FAIL'} {r['check']}: {r['detail']}")
    print("preflight: " + ("ok" if preflight_ok(res) else "FAILED (no engine is started)"))
    return 0 if preflight_ok(res) else 2


def cmd_run(a):
    spec = load_spec(a.spec)
    cmd = abtest_command(a.spec, a.out, a.tier, spec=spec)
    print("plan: " + " ".join(cmd))
    if not a.go:
        print("plan only (no --go): nothing was started")
        return 0
    res = preflight(spec, root=Path(a.root))
    for r in res:
        print(f"{'ok  ' if r['ok'] else 'FAIL'} {r['check']}: {r['detail']}")
    if not preflight_ok(res):
        print("preflight FAILED: no engine started")
        return 2
    rc = subprocess.run(cmd, cwd=a.root).returncode
    print(f"abtest rc={rc} (not the verdict)")
    ns = argparse.Namespace(results=a.out, spec=a.spec, floor="recorded", out=None, strict=False)
    cmd_judge(ns)
    return 0


def cmd_gates(a):
    spec = load_spec(a.spec)
    kinds = [k for k in a.kinds.split(",") if k]
    arms = [x for x in a.arms.split(",") if x]
    out = Path(a.out)
    trimmed = trim_spec(spec, arms)
    cmds = gate_commands(out / "gate-spec.json", out, kinds, history_set=a.history_set, qg_set=a.qg_set, tasks=a.tasks,
                         ppl_args=(["--set", a.ppl_set] if a.ppl_set else []))
    print(f"arm set (the same for every gate; the first is the reference): {', '.join(arms)}")
    print("margins: token forcing 0.5 pt (reference scored twice), task gate 5 pts (reference once per gate), history gate 5 pts")
    for k, c in cmds.items():
        print(f"{k}: " + (" ".join(c) if c else "NOT IMPLEMENTED (spec only: verify_run.window_kl_spec())"))
    if not a.go:
        print("plan only (no --go flag): nothing was started")
        return 0
    res = preflight(spec, root=Path(a.root), kinds=tuple(k for k in kinds if k in ("qg", "tg", "tgh")) or ("run",))
    for r in res:
        print(f"{'ok  ' if r['ok'] else 'FAIL'} {r['check']}: {r['detail']}")
    if not preflight_ok(res):
        print("preflight FAILED: no gate started")
        return 2
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate-spec.json").write_text(json.dumps(trimmed, indent=1))
    worst = 0
    for k, c in cmds.items():
        if c is None:
            print(f"{k}: NOT IMPLEMENTED")
            worst = max(worst, 3)
            continue
        rc = subprocess.run(c, cwd=a.root).returncode
        print(f"{k} rc={rc} (read the verdict files, not the rc)")
    return worst


def cmd_gate_class(a):
    per_arm = collections.defaultdict(list)
    for p in a.results:
        t = Path(p).read_text(encoding="utf-8", errors="replace")
        if p.endswith(".json"):
            d = json.loads(t)
            arm = Path(p).name.split(".")[0]
            if "verdict" in d and "diff_pts" in d:
                per_arm[arm].append(parse_qg_verdict(t))
        else:
            for arm, e in parse_tg_summary(t).items():
                per_arm[arm].append(e)
    for arm, vs in per_arm.items():
        print(f"{arm}: class {gate_class(vs)} (PROVISIONAL mapping) from " + ", ".join(f"{v['kind']} {v['verdict']} diff {v['diff']:+g}" for v in vs))
    return 0


def cmd_lint_stage(a):
    text = Path(a.file).read_text(encoding="utf-8", errors="replace")
    findings = lint_stage_text(text, a.file)
    ok, err = sh_syntax(a.file) if not re.search(r"^[A-Za-z0-9_.-]+\|\d+\|", text, re.M) else (None, "stage-line file: sh -n not applicable")
    if ok is False:
        findings.append({"code": "sh_n", "line": 0, "text": err[:200], "severity": "ERROR"})
    if a.stub_run and ok is not None:
        rc, err2 = stub_run(a.file, dict(kv.split("=", 1) for kv in a.stub_env))
        if rc not in (0, None):
            findings.append({"code": "stub_run", "line": 0, "text": f"sh -u with stubs: rc {rc}: {err2[-200:]}", "severity": "ERROR"})
    for f in findings:
        print(f"{f['severity']:5s} {f['code']} {a.file}:{f['line']}: {f['text']}")
    errs = [f for f in findings if f["severity"] == "ERROR"]
    print(f"lint-stage: {len(errs)} error(s), {len(findings) - len(errs)} warning(s); a checklist, not a guarantee")
    return 1 if errs else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("preflight")
    p.add_argument("spec")
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--harness", nargs="*")
    p.add_argument("--kinds", default="run")
    p.add_argument("--pid", type=int)
    p = sp.add_parser("run")
    p.add_argument("spec")
    p.add_argument("--out", required=True)
    p.add_argument("--tier", choices=("screen", "confirm"), default="screen")
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--go", action="store_true")
    p = sp.add_parser("judge")
    p.add_argument("results")
    p.add_argument("spec", nargs="?")
    p.add_argument("--floor", default="recorded")
    p.add_argument("--out")
    p.add_argument("--strict", action="store_true")
    p = sp.add_parser("report")
    p.add_argument("verdict")
    p = sp.add_parser("gates")
    p.add_argument("spec")
    p.add_argument("--arms", required=True)
    p.add_argument("--kinds", default="qg,tg")
    p.add_argument("--out", required=True)
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--history-set")
    p.add_argument("--qg-set")
    p.add_argument("--tasks")
    p.add_argument("--ppl-set", help="DIR/ppl-set.json made by ppl_gate.py set (corpora live outside the repo)")
    p.add_argument("--go", action="store_true")
    p = sp.add_parser("gate-class")
    p.add_argument("results", nargs="+")
    p = sp.add_parser("lint-stage")
    p.add_argument("file")
    p.add_argument("--stub-run", action="store_true")
    p.add_argument("--stub-env", action="append", default=[], help="K=V for the stub run (e.g. TFA_D=/tmp/x: the scripts' own directory overrides)")
    a = ap.parse_args(argv)
    if a.cmd == "report":
        sys.stdout.write(report_md(json.loads(Path(a.verdict).read_text())))
        return 0
    return {"preflight": cmd_preflight, "run": cmd_run, "judge": cmd_judge, "gates": cmd_gates, "gate-class": cmd_gate_class, "lint-stage": cmd_lint_stage}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
