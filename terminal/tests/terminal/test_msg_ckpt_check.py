"""terminal/tools/msg_ckpt_check.py: the statistics, the parsing and the verdicts on synthetic rows (no engine, no model)."""
import subprocess
import sys
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parents[2] / "tools" / "msg_ckpt_check.py"


class MsgCkptCheck(unittest.TestCase):
    def test_selftest(self):
        done = subprocess.run([sys.executable, str(TOOL), "selftest"], capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("msg_ckpt_check selftest: ok", done.stdout)


if __name__ == "__main__":
    unittest.main()
