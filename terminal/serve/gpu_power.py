"""Opt-in GPU power profile for the serving session (STRATA_GPU_POWER_PROFILE, default off, never changes a number).

Why: on the 7900 XT box the amdgpu driver's default state (power_dpm_force_performance_level = high, active profile
BOOTUP_DEFAULT) let the memory clock sag between decode bursts.  Setting the COMPUTE profile (pp_power_profile_mode index of
COMPUTE with the level `manual`) gave +7.6..+13.3 % decode and cut the start-to-start spread from 12-17 % to 0.1-2.3 %
(TEST_LEDGER.md: the GPU power profile ABBA of 2026-12-05, n = 2 per arm: screen-level evidence; the confirm is spec 1920).

What it does: STRATA_GPU_POWER_PROFILE=compute (a profile NAME of pp_power_profile_mode, case-insensitive; `,sudo` after it
writes through `sudo -n tee`, for a box that has a passwordless rule for exactly these two files) saves the card's level and
active profile, writes `manual` and the profile index, and puts the saved state back when the server exits.  Without the right
to write (the sysfs files belong to root) it prints ONE line with the command that gives the right, changes nothing, and the
server runs as before.  A server that is killed hard cannot restore: `echo high | sudo tee .../power_dpm_force_performance_level`
and `echo 0 | sudo tee .../pp_power_profile_mode` put the default back (the startup line prints both).

Exactness: E0 (the numerics are the GPU's own; only clocks move).  Linux amdgpu only; elsewhere it prints one line and does nothing.
"""
from __future__ import annotations

import atexit
import os
import re
import subprocess
import sys
from pathlib import Path

DRM_ROOT = "/sys/class/drm"
LEVEL = "power_dpm_force_performance_level"
PROFILE = "pp_power_profile_mode"
_ROW = re.compile(r"^\s*(\d+)\s+([A-Za-z0-9_]+)(\*?)")


def parse_profiles(text: str):
    """pp_power_profile_mode text -> (list of (index, NAME), active index or None).  The active row carries a `*` after its name."""
    rows, active = [], None
    for line in text.splitlines():
        m = _ROW.match(line)
        if not m or line.lstrip().startswith("PROFILE_INDEX"):
            continue
        idx = int(m.group(1))
        rows.append((idx, m.group(2).upper()))
        if m.group(3) == "*":
            active = idx
    return rows, active


def parse_value(v):
    """The env value -> (wanted NAME or None, use_sudo, helper path or None).  `NAME[,sudo][,helper=/path]`.  None, empty, 0, off, false, no -> (None, False, None).
    helper=PATH: a root-owned program that takes `set NAME` and `restore` (the box's /usr/local/sbin/s1-pwr-root has that shape) and is run as `sudo -n PATH ...`."""
    if v is None:
        return None, False, None
    parts = [p.strip() for p in v.split(",") if p.strip()]
    if not parts or parts[0].lower() in ("0", "off", "false", "no"):
        return None, False, None
    helper = next((p[7:] for p in parts[1:] if p.lower().startswith("helper=") and len(p) > 7), None)
    return parts[0].upper(), any(p.lower() == "sudo" for p in parts[1:]), helper


def find_card(root: str = DRM_ROOT):
    """The amdgpu device directory with the most VRAM that has the profile file, or None."""
    best, best_vram = None, -1
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return None
    for n in names:
        if not re.fullmatch(r"card\d+", n):
            continue
        dev = Path(root) / n / "device"
        try:
            if (dev / "vendor").read_text().strip().lower() != "0x1002" or not (dev / PROFILE).exists():
                continue
        except OSError:
            continue
        try:
            vram = int((dev / "mem_info_vram_total").read_text().strip())
        except (OSError, ValueError):
            vram = 0
        if vram > best_vram:
            best, best_vram = dev, vram
    return best


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace").strip()


def _write_direct(p: Path, value: str) -> None:
    with open(p, "w", encoding="ascii") as f:
        f.write(value + "\n")


def _write_sudo(p: Path, value: str) -> None:
    r = subprocess.run(["sudo", "-n", "tee", str(p)], input=(value + "\n").encode("ascii"), stdout=subprocess.DEVNULL,
                       stderr=subprocess.PIPE, timeout=10)
    if r.returncode != 0:
        raise OSError(r.stderr.decode("utf-8", "replace").strip() or f"sudo -n tee failed ({r.returncode})")


class GpuPower:
    def __init__(self, dev: Path, name: str, index: int, saved_level: str, saved_index, use_sudo: bool, say=print, helper=None):
        self.dev, self.name, self.index = dev, name, index
        self.saved_level, self.saved_index = saved_level, saved_index
        self.use_sudo, self.say, self.helper = use_sudo, say, helper
        self.applied = False

    def _helper(self, *args: str) -> None:
        r = subprocess.run(["sudo", "-n", self.helper, *args], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=20)
        if r.returncode != 0:
            raise OSError(r.stderr.decode("utf-8", "replace").strip() or f"{self.helper} {' '.join(args)} failed ({r.returncode})")

    def _w(self, fname: str, value: str) -> None:
        (_write_sudo if self.use_sudo else _write_direct)(self.dev / fname, value)

    def apply(self) -> bool:
        """level manual, then the profile index; any failure undoes what was written.  True when the profile is active."""
        try:
            if self.helper:
                self._helper("set", self.name)
            else:
                self._w(LEVEL, "manual")
                self._w(PROFILE, str(self.index))
        except OSError as e:
            self.restore()
            self.say(f"[strata] STRATA_GPU_POWER_PROFILE: could not set {self.name} ({e}); nothing changed", flush=True)
            return False
        rows, active = parse_profiles(_read(self.dev / PROFILE))
        self.applied = True
        if active != self.index:        # read back: a driver that ignores the write is reported, not hidden
            self.say(f"[strata] STRATA_GPU_POWER_PROFILE: the driver reports profile {active}, not {self.index} ({self.name}); "
                     "the level stays manual until the server exits", flush=True)
        return True

    def restore(self) -> None:
        errs = []
        if self.helper:
            try:
                self._helper("restore")
            except OSError as e:
                errs.append(f"restore: {e}")
            if self.applied and errs:
                self.say("[strata] STRATA_GPU_POWER_PROFILE: could not restore (" + "; ".join(errs) + "): " + self.revert_text(), flush=True)
            self.applied = False
            return
        for fname, val in ((PROFILE, None if self.saved_index is None else str(self.saved_index)), (LEVEL, self.saved_level or None)):
            if val is None:
                continue
            try:
                self._w(fname, val)
            except OSError as e:
                errs.append(f"{fname}: {e}")
        if self.applied and errs:
            self.say("[strata] STRATA_GPU_POWER_PROFILE: could not restore (" + "; ".join(errs) + "): " + self.revert_text(), flush=True)
        self.applied = False

    def revert_text(self) -> str:
        return (f"echo {self.saved_level or 'auto'} | sudo tee {self.dev / LEVEL}; "
                f"echo {0 if self.saved_index is None else self.saved_index} | sudo tee {self.dev / PROFILE}")

    @classmethod
    def create(cls, value, say=print, root: str = DRM_ROOT, platform: str = sys.platform):
        """None when the switch is off or cannot act (one line says why); else the GpuPower, already applied and registered with atexit."""
        want, use_sudo, helper = parse_value(value)
        if want is None:
            return None
        if not platform.startswith("linux"):
            say("[strata] STRATA_GPU_POWER_PROFILE is for Linux amdgpu only: ignored here", flush=True)
            return None
        dev = find_card(root)
        if dev is None:
            say("[strata] STRATA_GPU_POWER_PROFILE: no amdgpu card with pp_power_profile_mode found: ignored", flush=True)
            return None
        try:
            rows, active = parse_profiles(_read(dev / PROFILE))
            level = _read(dev / LEVEL)
        except OSError as e:
            say(f"[strata] STRATA_GPU_POWER_PROFILE: cannot read the power state ({e}): ignored", flush=True)
            return None
        idx = next((i for i, n in rows if n == want), None)
        if idx is None:
            say(f"[strata] STRATA_GPU_POWER_PROFILE: no profile named {want} (the card has {', '.join(n for _, n in rows)}): ignored", flush=True)
            return None
        gp = cls(dev, want, idx, level, active, use_sudo, say, helper)
        if active == idx and level == "manual":
            say(f"[strata] STRATA_GPU_POWER_PROFILE: {want} is already active: nothing to do", flush=True)
            return None
        if not use_sudo and not helper and not (os.access(dev / PROFILE, os.W_OK) and os.access(dev / LEVEL, os.W_OK)):
            say(f"[strata] STRATA_GPU_POWER_PROFILE: {dev / PROFILE} is not writable by this user (root owns it): ignored. "
                f"Either run once as root: echo manual | tee {dev / LEVEL}; echo {idx} | tee {dev / PROFILE}, "
                "or allow `sudo -n tee` on those two files and set STRATA_GPU_POWER_PROFILE=" + want.lower() + ",sudo", flush=True)
            return None
        if not gp.apply():
            return None
        atexit.register(gp.restore)
        say(f"[strata] STRATA_GPU_POWER_PROFILE: {want} active on {dev.parent.name} (was level {level}, profile {active}); restored at exit. "
            f"By hand: {gp.revert_text()}", flush=True)
        return gp
