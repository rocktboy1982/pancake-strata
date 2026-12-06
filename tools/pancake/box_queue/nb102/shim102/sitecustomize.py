# sitecustomize.py - rd102 shim (failfast 2026-12-05).  Installed by rd_run.sh through PYTHONPATH=$N/shim102 and RD102_SHIM=1; inert without RD102_SHIM=1.
# Policy of the 10.2-only program (rd_run refuses the 10.0 builds; rd_patch rewrites core-10.0 in every copied text): a process of a rd_run stage never starts a child on ROCm 10.0.
# Every python process of the stage (the harness, the quality gate, the force-check child, the server) imports this file; subprocess.Popen (so also subprocess.run / call / check_output / os.popen) and os.system are wrapped:
#   * any '/opt/rocm/core-10.0' in the command (string or list items) or in an environment VALUE -> '/opt/rocm/core-10.2'   (LD_LIBRARY_PATH, PATH, ROCM_PATH, HIP_PATH, STRATA_ROCM_ROOT, a preset's lib_dirs that a launcher prepends ...)
#   * env STRATA_HIPBLASLT_TUNING naming a table of another key than 100500 (-hipblaslt-100401.txt of the v0223 stock preset) -> emptied = the engine's packaged table route (same rule as harn102 P2)
#     (also as an inline 'STRATA_HIPBLASLT_TUNING=<path>' in a shell command string)
# What it does NOT cover (the end-of-stage proof and rd_watch.py still do): children started by os.exec* / os.spawn* / posix_spawn / ctypes, a python run with -I / -S / -E (no PYTHONPATH, no site), a non-python launcher that reads a cfg json itself.
# Opt-out: RD102_SHIM=0.  Log: RD102_SHIM_LOG=FILE gets one line per kind of rewrite per process.  Nothing is written when nothing is rewritten.
import os
import re
import sys

if os.environ.get("RD102_SHIM") == "1":
    _R0, _R2 = "/opt/rocm/core-10.0", "/opt/rocm/core-10.2"
    _TUNE_VAL = re.compile(r"-hipblaslt-(\d+)\.txt$")
    _TUNE_INL = re.compile(r"(STRATA_HIPBLASLT_TUNING=)(\S*-hipblaslt-(\d+)\.txt)")
    _seen = set()

    def _note(kind, what=""):
        if kind in _seen:
            return
        _seen.add(kind)
        p = os.environ.get("RD102_SHIM_LOG")
        if p:
            try:
                with open(p, "a") as f:
                    f.write("pid %d %s %s\n" % (os.getpid(), kind, what[:160]))
            except OSError:
                pass

    def _fix_str(s, kind):
        if _R0 in s:
            s = s.replace(_R0, _R2)
            _note("core-10.0->10.2 in " + kind)
        if "STRATA_HIPBLASLT_TUNING=" in s:
            n = _TUNE_INL.sub(lambda m: m.group(1) if m.group(3) != "100500" else m.group(0), s)
            if n != s:
                _note("stale tuning table emptied in " + kind)
                s = n
        return s

    def _fix_args(a):
        if isinstance(a, str):
            return _fix_str(a, "command")
        if isinstance(a, (list, tuple)):
            out = [(_fix_str(x, "argv") if isinstance(x, str) else x) for x in a]
            return out if out != list(a) else a
        return a

    def _fix_env(env):
        """-> a fixed COPY when something changes, else the same object"""
        if env is None:
            return None
        out = None
        for k, v in list(env.items()):
            if not isinstance(v, str):
                continue
            nv = v
            if _R0 in nv:
                nv = nv.replace(_R0, _R2)
                _note("core-10.0->10.2 in env " + k)
            if k == "STRATA_HIPBLASLT_TUNING":
                m = _TUNE_VAL.search(nv)
                if m and m.group(1) != "100500":
                    nv = ""
                    _note("stale tuning table emptied (env)", v)
            if nv != v:
                if out is None:
                    out = dict(env)
                out[k] = nv
        return out if out is not None else env

    try:
        import subprocess as _sp
        _orig_init = _sp.Popen.__init__

        def _init(self, args, *a, **kw):
            args = _fix_args(args)
            if "env" in kw:
                kw["env"] = _fix_env(kw["env"]) if kw["env"] is not None else _fix_env_none()
            elif len(a) > 8 and a[8] is not None:
                a = list(a)
                a[8] = _fix_env(a[8])
            else:
                e = _fix_env_none()
                if e is not None:
                    kw["env"] = e
            return _orig_init(self, args, *a, **kw)

        def _fix_env_none():
            """env=None means 'inherit os.environ': hand over a fixed copy only when os.environ itself needs a fix"""
            e = _fix_env(dict(os.environ))
            return e if e != dict(os.environ) else None

        _sp.Popen.__init__ = _init
        _orig_system = os.system
        os.system = lambda cmd: _orig_system(_fix_args(cmd))
        for _k in ("LD_LIBRARY_PATH", "PATH", "ROCM_PATH", "HIP_PATH", "STRATA_ROCM_ROOT", "INK_ROCM"):
            _v = os.environ.get(_k)
            if _v and _R0 in _v:
                os.environ[_k] = _v.replace(_R0, _R2)
                _note("core-10.0->10.2 in os.environ " + _k)
    except Exception as _e:        # never break the interpreter of a stage
        sys.stderr.write("rd102 shim not installed: %r\n" % (_e,))
