"""host test of tools/pancake/ppl_gate_av.py (synthetic fixtures, no engine, no corpus)"""
import subprocess, sys
from pathlib import Path
import ppl_gate_av as ppl_gate


def test_selftest():
    assert ppl_gate.selftest() == 0


def test_cli_selftest():
    r = subprocess.run([sys.executable, str(Path(ppl_gate.__file__)), "selftest"], capture_output=True, text=True)
    assert r.returncode == 0 and "selftest OK" in r.stdout
