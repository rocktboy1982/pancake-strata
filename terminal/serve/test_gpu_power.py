"""STRATA_GPU_POWER_PROFILE (serve/gpu_power.py): the parser, the card pick, apply / restore / refusal, against a fake sysfs tree.

    python -m unittest serve.test_gpu_power -v
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import gpu_power as gp

TABLE = """PROFILE_INDEX(NAME)  CLOCK_TYPE(NAME)  FPS  MinActiveFreqType  MinActiveFreq  PD_Data_limit_c  PD_Data_error_coeff
  0 BOOTUP_DEFAULT*:  0(GFXCLK)  0  0  0  0  0
  1   3D_FULL_SCREEN:  0(GFXCLK)  0  0  0  0  0
  2      POWER_SAVING:  0(GFXCLK)  0  0  0  0  0
  3             VIDEO:  0(GFXCLK)  0  0  0  0  0
  4                VR:  0(GFXCLK)  0  0  0  0  0
  5           COMPUTE:  0(GFXCLK)  0  0  0  0  0
  6            CUSTOM:  0(GFXCLK)  0  0  0  0  0
"""


def table_with(active: int) -> str:
    out = []
    for line in TABLE.splitlines():
        out.append(line.replace("*", ""))
    res = []
    for line in out:
        s = line.lstrip()
        if s[:1].isdigit() and int(s.split()[0]) == active:
            line = line.replace(":", "*:", 1)
        res.append(line)
    return "\n".join(res) + "\n"


class Fake:
    """A fake card; the 'driver' rewrites the table's active row when the profile file is written."""

    def __init__(self, root: Path, vendor="0x1002", vram=20 * 2 ** 30, name="card0"):
        self.dev = root / name / "device"
        self.dev.mkdir(parents=True)
        (self.dev / "vendor").write_text(vendor + "\n")
        (self.dev / "mem_info_vram_total").write_text(str(vram) + "\n")
        (self.dev / gp.LEVEL).write_text("high\n")
        (self.dev / gp.PROFILE).write_text(table_with(0))
        self.writes = []

    def write(self, p: Path, value: str):
        self.writes.append((p.name, value))
        if p.name == gp.PROFILE:
            p.write_text(table_with(int(value)))
        else:
            p.write_text(value + "\n")


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.msgs = []

    def say(self, m, flush=False):
        self.msgs.append(m)

    def test_parse(self):
        rows, active = gp.parse_profiles(TABLE)
        self.assertEqual(active, 0)
        self.assertEqual(rows[5], (5, "COMPUTE"))
        self.assertEqual(len(rows), 7)
        self.assertEqual(gp.parse_profiles(table_with(5))[1], 5)

    def test_value(self):
        self.assertEqual(gp.parse_value(None), (None, False, None))
        self.assertEqual(gp.parse_value(""), (None, False, None))
        self.assertEqual(gp.parse_value("off"), (None, False, None))
        self.assertEqual(gp.parse_value("0"), (None, False, None))
        self.assertEqual(gp.parse_value("compute"), ("COMPUTE", False, None))
        self.assertEqual(gp.parse_value("Compute,sudo"), ("COMPUTE", True, None))
        self.assertEqual(gp.parse_value("compute,helper=/usr/local/sbin/s1-pwr-root"), ("COMPUTE", False, "/usr/local/sbin/s1-pwr-root"))

    def test_card_pick(self):
        Fake(self.root, vram=8 * 2 ** 30, name="card0")
        big = Fake(self.root, vram=20 * 2 ** 30, name="card1")
        Fake(self.root, vendor="0x10de", vram=99 * 2 ** 30, name="card2")
        (self.root / "card3").mkdir()
        self.assertEqual(gp.find_card(str(self.root)), big.dev)
        self.assertIsNone(gp.find_card(str(self.root / "nope")))

    def test_off_and_foreign_platform(self):
        Fake(self.root)
        self.assertIsNone(gp.GpuPower.create(None, self.say, str(self.root), "linux"))
        self.assertIsNone(gp.GpuPower.create("compute", self.say, str(self.root), "win32"))
        self.assertTrue(any("Linux amdgpu only" in m for m in self.msgs))

    def test_apply_and_restore(self):
        f = Fake(self.root)
        with mock.patch.object(gp, "_write_direct", side_effect=f.write), mock.patch.object(gp.atexit, "register") as reg:
            g = gp.GpuPower.create("compute", self.say, str(self.root), "linux")
        self.assertIsNotNone(g)
        self.assertEqual(f.writes, [(gp.LEVEL, "manual"), (gp.PROFILE, "5")])
        self.assertEqual(gp.parse_profiles((f.dev / gp.PROFILE).read_text())[1], 5)
        reg.assert_called_once()
        with mock.patch.object(gp, "_write_direct", side_effect=f.write):
            g.restore()
        self.assertEqual(f.writes[2:], [(gp.PROFILE, "0"), (gp.LEVEL, "high")])
        self.assertEqual((f.dev / gp.LEVEL).read_text().strip(), "high")
        self.assertEqual(gp.parse_profiles((f.dev / gp.PROFILE).read_text())[1], 0)
        self.assertIn("echo high | sudo tee", g.revert_text())

    def test_unknown_profile_changes_nothing(self):
        f = Fake(self.root)
        with mock.patch.object(gp, "_write_direct", side_effect=f.write):
            self.assertIsNone(gp.GpuPower.create("turbo", self.say, str(self.root), "linux"))
        self.assertEqual(f.writes, [])
        self.assertTrue(any("no profile named TURBO" in m for m in self.msgs))

    @unittest.skipIf(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0), "needs a non-root POSIX user for the permission refusal")
    def test_not_writable_prints_one_line(self):
        f = Fake(self.root)
        os.chmod(f.dev / gp.PROFILE, 0o444)
        g = gp.GpuPower.create("compute", self.say, str(self.root), "linux")
        self.assertIsNone(g)
        self.assertEqual(len([m for m in self.msgs if "not writable" in m]), 1)
        self.assertEqual((f.dev / gp.LEVEL).read_text().strip(), "high")

    def test_write_failure_undoes(self):
        f = Fake(self.root)

        def flaky(p, value):
            if p.name == gp.PROFILE and value == "5":
                raise OSError("busy")
            f.write(p, value)

        with mock.patch.object(gp, "_write_direct", side_effect=flaky), mock.patch.object(gp.os, "access", return_value=True):
            g = gp.GpuPower.create("compute", self.say, str(self.root), "linux")
        self.assertIsNone(g)
        self.assertEqual((f.dev / gp.LEVEL).read_text().strip(), "high")   # level put back
        self.assertTrue(any("could not set COMPUTE" in m for m in self.msgs))

    def test_already_active_is_a_no_op(self):
        f = Fake(self.root)
        (f.dev / gp.PROFILE).write_text(table_with(5))
        (f.dev / gp.LEVEL).write_text("manual\n")
        with mock.patch.object(gp, "_write_direct", side_effect=f.write):
            self.assertIsNone(gp.GpuPower.create("compute", self.say, str(self.root), "linux"))
        self.assertEqual(f.writes, [])

    def test_sudo_path_uses_tee(self):
        f = Fake(self.root)
        calls = []

        def fake_run(cmd, input=None, **kw):
            calls.append((cmd, input))
            p = Path(cmd[-1])
            f.write(p, input.decode().strip())
            return mock.Mock(returncode=0, stderr=b"")

        with mock.patch.object(gp.subprocess, "run", side_effect=fake_run), mock.patch.object(gp.atexit, "register"):
            g = gp.GpuPower.create("compute,sudo", self.say, str(self.root), "linux")
        self.assertIsNotNone(g)
        self.assertEqual([c[0][:3] for c in calls], [["sudo", "-n", "tee"]] * 2)

    def test_helper_path_calls_set_then_restore(self):
        f = Fake(self.root)
        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            if cmd[3] == "set":
                (f.dev / gp.LEVEL).write_text("manual\n")
                (f.dev / gp.PROFILE).write_text(table_with(5))
            else:
                (f.dev / gp.LEVEL).write_text("high\n")
                (f.dev / gp.PROFILE).write_text(table_with(0))
            return mock.Mock(returncode=0, stderr=b"")

        with mock.patch.object(gp.subprocess, "run", side_effect=fake_run), mock.patch.object(gp.atexit, "register") as reg:
            g = gp.GpuPower.create("compute,helper=/usr/local/sbin/s1-pwr-root", self.say, str(self.root), "linux")
            self.assertIsNotNone(g)
            reg.assert_called_once()
            g.restore()
        self.assertEqual(calls, [["sudo", "-n", "/usr/local/sbin/s1-pwr-root", "set", "COMPUTE"],
                                 ["sudo", "-n", "/usr/local/sbin/s1-pwr-root", "restore"]])
        self.assertEqual(gp.parse_profiles((f.dev / gp.PROFILE).read_text())[1], 0)

    def test_helper_failure_reports_and_changes_nothing(self):
        f = Fake(self.root)
        with mock.patch.object(gp.subprocess, "run", return_value=mock.Mock(returncode=3, stderr=b"not writable")):
            g = gp.GpuPower.create("compute,helper=/x/h", self.say, str(self.root), "linux")
        self.assertIsNone(g)
        self.assertTrue(any("could not set COMPUTE" in m for m in self.msgs))
        self.assertEqual((f.dev / gp.LEVEL).read_text().strip(), "high")


if __name__ == "__main__":
    unittest.main()
