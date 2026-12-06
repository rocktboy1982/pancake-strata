#!/usr/bin/env python3
"""q20r2_conv_trace.py - runs tools/pancake/conv_trace.py of a checkout WITHOUT editing it.  conv_trace.py (recovered from the old line) has two stale paths in the current tree:
  1. `from q36_harness import Eng` / `import strata_tokenizer`: the modules live in terminal/tools/qwen35 and terminal/tools (the script's own sys.path.insert points at <root>/tools/qwen35, which
     does not exist) -> ModuleNotFoundError at import;
  2. its conversation A reads the prompt file `src/core/expert_cache.cpp` (now engine/src/core/expert_cache.cpp) -> FileNotFoundError when the conversations are built.
Found on the PC 2026-12-03 by importing the script against the q20-r2 tree.  This wrapper adds the two import dirs and maps `src/...` to `engine/src/...`; everything else is conv_trace.py unchanged.
usage: q20r2_conv_trace.py CHECKOUT_ROOT <the arguments of conv_trace.py>
"""
import importlib.util
import os
import sys

root = os.path.abspath(sys.argv[1])
sys.argv = ["conv_trace.py"] + sys.argv[2:]
sys.path[:0] = [os.path.join(root, "terminal", "tools", "qwen35"), os.path.join(root, "terminal", "tools")]
spec = importlib.util.spec_from_file_location("conv_trace", os.path.join(root, "tools", "pancake", "conv_trace.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
_orig = m.src


def _src(path, chars=14000):
    if path.startswith("src/") and not os.path.exists(os.path.join(root, path)):
        path = "engine/" + path
    return _orig(path, chars)


m.src = _src
m.main()
