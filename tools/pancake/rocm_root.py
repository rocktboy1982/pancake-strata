"""The ROCm root, one rule for every runner (owner 2026-12-06, ROCm 10.0 removed from the box).

  1. STRATA_ROCM_ROOT, when set and not empty (a trailing slash is dropped);
  2. else the highest installed <base>/core-X.Y[.Z] (version-sorted, numbers not text: core-10.10 > core-10.2);
  3. else <base> itself when it is a directory;
  4. else <base> (check() then fails).
<base> is /opt/rocm; STRATA_ROCM_BASE changes it (host tests only).  Plain names such as core and core-10 (alternatives links,
which can point at an old tree) never count as a version.  check() is the loud part: a root that is not a directory or has no
libamdhip64 gives one line.  Same rule in sh: tools/pancake/rocm_root.sh.

CLI: python3 rocm_root.py [--check]    prints the root; with --check exits 3 and prints the one-line message on stderr when it is bad."""
import glob
import os
import re
import sys

BASE_DEFAULT = "/opt/rocm"
_VER = re.compile(r"^core-(\d+(?:\.\d+)+)$")


def base_dir(environ=None):
    e = os.environ if environ is None else environ
    return (e.get("STRATA_ROCM_BASE") or "").strip().rstrip("/") or BASE_DEFAULT


def installed_trees(base=BASE_DEFAULT):
    """The <base>/core-X.Y[.Z] directories, lowest to highest version."""
    out = []
    try:
        names = os.listdir(base)
    except OSError:
        return []
    for n in names:
        m = _VER.match(n)
        if m and os.path.isdir(os.path.join(base, n)):
            out.append((tuple(int(x) for x in m.group(1).split(".")), base + "/" + n))
    return [p for _, p in sorted(out)]


def resolve(environ=None):
    e = os.environ if environ is None else environ
    v = (e.get("STRATA_ROCM_ROOT") or "").strip().rstrip("/")
    if v:
        return v
    base = base_dir(e)
    trees = installed_trees(base)
    if trees:
        return trees[-1]
    return base


def check(root):
    """None when the root is usable, else one line of text."""
    if not os.path.isdir(root):
        return "ROCM_ROOT %s does not exist (set STRATA_ROCM_ROOT to an installed ROCm tree)" % root
    if not glob.glob(os.path.join(root, "lib", "libamdhip64.so*")):
        return "ROCM_ROOT %s has no lib/libamdhip64.so (not a ROCm tree; set STRATA_ROCM_ROOT)" % root
    return None


def resolve_checked(environ=None):
    """The root; SystemExit(3) with the one line when it is unusable."""
    root = resolve(environ)
    msg = check(root)
    if msg:
        sys.stderr.write(msg + "\n")
        raise SystemExit(3)
    return root


def main(argv):
    root = resolve()
    if "--check" in argv:
        msg = check(root)
        if msg:
            sys.stderr.write(msg + "\n")
            return 3
    print(root)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
