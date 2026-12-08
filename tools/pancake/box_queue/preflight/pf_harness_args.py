#!/usr/bin/env python3
"""pf_harness_args.py - validate an abtest.py argument list WITHOUT starting an engine (no GPU, no server, no network).  PC-written 2026-12-05, NOT RUN on the box.

abtest.py builds its parser inside main() (no build_parser()) and keeps the cross-argument rules (e.g. '--block / --outlier robust are for --tier confirm')
right after parse_args() as `ap.error(...)` calls.  This module reads the harness SOURCE of the tool tree the stage will use, takes the statements of main()
from `ap = argparse.ArgumentParser()` up to (not including) the first statement that uses busy_processes (= everything that only builds the parser,
parses, and applies the cross rules), rewrites `ap.parse_args()` to `ap.parse_args(ARGV)`, and runs exactly that.  So every rule of THAT tree's harness
is reused, a rule added later is picked up, and nothing is replicated by hand.

    python3 pf_harness_args.py --abtest TREE/tools/pancake/abtest.py -- bench/specs/x.json --tier screen --outlier robust --out /tmp/x.jsonl
    -> prints  OK tier=screen ...   or   FAIL <the argparse / ap.error message>   (exit 0 / 1; 2 = the parser could not be extracted: UNKNOWN)

API: check_args(abtest_path, argv) -> (status, message, namespace_dict)   status 'OK' | 'FAIL' | 'UNKNOWN'
     extract_commands(script_text) -> [argv list after 'abtest.py' with $VAR placeholders resolved to plausible values]
"""
import ast, contextlib, io, os, re, shlex, sys

_CACHE = {}


def _build_checker(path):
    src = open(path, encoding="utf-8", errors="replace").read()
    tree = ast.parse(src)
    main = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"), None)
    if main is None:
        return None, "no main() in %s" % path
    body = [s for s in main.body if not isinstance(s, ast.Global)]
    start = next((i for i, s in enumerate(body) if isinstance(s, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ap" for t in s.targets)
                  and "ArgumentParser" in ast.dump(s.value)), None)
    if start is None:
        return None, "no `ap = argparse.ArgumentParser(...)` in main() of %s" % path
    end = next((i for i, s in enumerate(body) if i > start and "busy_processes" in ast.dump(s)), None)
    if end is None:
        return None, "cannot find the end of the parse section (no busy_processes use) in %s" % path
    stmts = body[start:end]

    class Fix(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Attribute) and node.func.attr == "parse_args" and not node.args:
                node.args = [ast.Name(id="ARGV", ctx=ast.Load())]
            return node
    fn = ast.FunctionDef(name="_chk", args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="ARGV")], kwonlyargs=[], kw_defaults=[], defaults=[]),
                         body=stmts + [ast.Return(value=ast.Call(func=ast.Name(id="vars", ctx=ast.Load()), args=[ast.Name(id="a", ctx=ast.Load())], keywords=[]))],
                         decorator_list=[], lineno=1, col_offset=0)
    mod = ast.Module(body=[Fix().visit(fn)], type_ignores=[])
    ast.fix_missing_locations(mod)
    m = re.search(r"^RECLAIM_MAX\s*=\s*([0-9.]+)", src, re.M)
    g = {"argparse": __import__("argparse"), "RECLAIM_MAX": float(m.group(1)) if m else 1.0, "__name__": "pf_abtest_parse"}
    # every other module-level constant the parse section may name (defaults): take plain `NAME = number|string` assignments
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                g.setdefault(node.targets[0].id, ast.literal_eval(node.value))
            except Exception:
                pass
    exec(compile(mod, path, "exec"), g)
    return g["_chk"], ""


def check_args(abtest_path, argv):
    """('OK'|'FAIL'|'UNKNOWN', message, namespace dict)."""
    if abtest_path not in _CACHE:
        try:
            _CACHE[abtest_path] = _build_checker(abtest_path)
        except Exception as e:   # unreadable / unparsable harness: say so, never guess
            _CACHE[abtest_path] = (None, "%s: %s" % (type(e).__name__, e))
    fn, why = _CACHE[abtest_path]
    if fn is None:
        return "UNKNOWN", why, {}
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            ns = fn(list(argv))
        return "OK", "", ns
    except SystemExit as e:
        text = [l for l in err.getvalue().strip().splitlines() if l.strip()]
        msg = text[-1] if text else "exit %s" % (e.code,)
        return "FAIL", re.sub(r"^.*?: error: ", "", msg, count=1), {}
    except Exception as e:
        return "UNKNOWN", "%s: %s" % (type(e).__name__, e), {}


# ---------------------------------------------------------------------------------------------- shell side
NUMERIC_FLAGS = {"--reps", "--max-load", "--foreign-cpu", "--retries", "--port", "--max-wait", "--reclaim-max", "--block", "--warmup", "--regime-pause",
                 "--regime-retries", "--regime-prefill-min", "--regime-load-min", "--bar-stop"}
KNOWN_VARS = {"PMIN": "1000", "PORT": "8080", "REPS": "3", "BLOCK": "5", "WARMUP": "1"}
INV_RE = re.compile(r"""(?:^|[\s(=])"?(?:\$\{?\w+\}?|python3?)"?(?:\s+-\w+)*\s+["']?(?:[\w./${}~-]*/)?abtest\.py["']?(?=\s|$)""")
STOP_RE = re.compile(r"""(\s>|\s\d?>&?\d?|\s\|\s|;|&&|\|\||`|\)\s*(?:;|$)|\s&\s*$)""")


def _logical_lines(text):
    out, cur = [], ""
    for l in text.splitlines():
        if l.rstrip().endswith("\\"):
            cur += l.rstrip()[:-1] + " "
            continue
        out.append(cur + l)
        cur = ""
    if cur:
        out.append(cur)
    return out


def _resolve(tok, flag):
    """Replace shell expansions inside one token by a plausible plain value; returns None when the value is unknowable (then the flag is skipped)."""
    if "$" not in tok and "`" not in tok:
        return tok
    name = re.sub(r"[^A-Za-z0-9_]", "", tok)
    if flag in NUMERIC_FLAGS:
        return KNOWN_VARS.get(name, "1")
    if flag in ("--tier", "--outlier"):
        return None
    if flag in ("--out",):
        return "/tmp/pf-out.jsonl"
    return "X"


def _assignments(text):
    """{VAR: [literal values containing '--']} from plain `VAR="..."` lines (every assignment of the script: a default and an overriding branch both count)."""
    out = {}
    for l in _logical_lines(text):
        m = re.match(r"""^\s*(?:export\s+)?([A-Za-z_]\w*)=(?:"([^"$`]*)"|'([^'$`]*)')\s*$""", l)
        if m:
            v = m.group(2) if m.group(2) is not None else m.group(3)
            if "--" in v:
                out.setdefault(m.group(1), []).append(v)
    return out


def extract_commands(text):
    """[(line_no, [argv...], notes)] for every abtest.py invocation in a shell script's text (variables resolved to plausible values; an unknowable
    value of --tier / --outlier is dropped and noted, so the other rules still run).  A `$VAR` whose literal assignments in the same script hold options
    (TAIL="--tier screen ...") is expanded once per assignment (one command per alternative); other option-expanding variables are noted UNRESOLVED."""
    cmds = []
    assigns = _assignments(text)
    for no, l in enumerate(_logical_lines(text), 1):
        if l.lstrip().startswith("#") or "abtest.py" not in l:
            continue
        im = INV_RE.search(l)
        if not im:
            continue
        rest = l[im.end():]
        m = STOP_RE.search(rest)
        if m:
            rest = rest[:m.start()]
        if re.match(r"^\s*CMD=\"", l) or re.match(r"^\s*(export\s+)?\w+=\"", l):
            rest = rest.rstrip().rstrip('"')
        variants = [rest]
        for vm in re.finditer(r"\$\{?([A-Za-z_]\w*)\}?", rest):
            if vm.group(1) in assigns:
                variants = [rest.replace(vm.group(0), v, 1) for v in assigns[vm.group(1)]]
                break
        for rest in variants:
            try:
                toks = shlex.split(rest, posix=True)
            except ValueError:
                toks = rest.split()
            notes, argv, prev = [], [], ""
            for t in toks:
                if t in ("$OPTS", "${OPTS}", "$ARGS", "$XARGS", "$EXTRA", "${EXTRA}", "$TAIL", "${TAIL}") or re.fullmatch(r"\$\{?\w*(OPTS|ARGS|EXTRA|FLAGS|TAIL)\w*\}?", t):
                    notes.append("option-expanding variable %s not resolvable (UNVERIFIED part of the argument list)" % t)
                    continue
                r = _resolve(t, prev if prev.startswith("--") else "")
                if r is None:
                    notes.append("value of %s is a shell variable (%s): that option is not checked" % (prev, t))
                    if argv and argv[-1] == prev:
                        argv.pop()
                    prev = ""
                    continue
                argv.append(r)
                prev = r
            cmds.append((no, argv, notes))
    return cmds


def main(argv):
    if "--" not in argv or not argv[:1] == ["--abtest"]:
        print(__doc__)
        return 2
    path = argv[1]
    st, msg, ns = check_args(path, argv[argv.index("--") + 1:])
    print("%s %s" % (st, msg or ("tier=%s reps=%s block=%s warmup=%s outlier=%s" % (ns.get("tier"), ns.get("reps"), ns.get("block"), ns.get("warmup"), ns.get("outlier")))))
    return {"OK": 0, "FAIL": 1}.get(st, 2)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
