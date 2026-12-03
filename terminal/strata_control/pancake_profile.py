"""Tuned pancake profiles for setup: `setup --profile stock|pancake-exact|pancake`.

`pancake-exact` is the DEFAULT of this fork's setup (owner decision 2026-12-02), but only where it applies: a HIP install on a gfx1100
card, one card, Qwen3.8-Flash-Next (family qwen) at IQ2_XS.  Everywhere else (NVIDIA, other AMD arches, other models or packs, a layer
split, a non-HIP backend) the default is silent and the run config is the one setup always wrote, byte for byte.  `--profile stock`
writes that stock config also on the gfx1100 box.  `pancake` (the LOSSY speculative-window cap) stays opt-in until its quality and
task gates are rerun on v0.2.24.  The tuned profiles add the measured pancake settings of one preset file on top of the stock config.  The presets in `configs/pancake/` are the single source: the profile is what the preset
has beyond `flashnext-iq2_xs-v0223-stock-hip.json` (the extra `env` entries and the extra engine options), so a change of a
preset is a change of the profile and nothing is written twice.

* `pancake-exact`  - `flashnext-iq2_xs-v0224-pancake-exact-hip.json`: exact members only (tier hill climb, k-miss, prompt tail,
  `--adapt-every 1 --adapt-swaps 32`); the output equals stock.
* `pancake`        - `flashnext-iq2_xs-v0224-pancake-hip.json`: the same plus the LOSSY speculative-window expert cap
  (`STRATA_VERIFY_ECAP=0`, `STRATA_VERIFY_ECAP_MIN_ROWS=5`).  Measured on v0.2.24, RX 7900 XT: edit +92% cold / +40% warm; the
  quality gates passed on an earlier build and were not rerun on v0.2.24.

* `pancake-iq3`    - EXPERIMENTAL, explicit opt-in only (never the default): the IQ3_S pack on one gfx1100 card (HIP, Linux).
  `flashnext-iq3_s-v0224-pancake-iq3-hip.json` = the EXACT arena recipe (owner 2026-12-03): the exact tier members
  (`STRATA_ADAPT_SWAPS_AUTO=1`, `STRATA_PROMPT_TAIL=1` W=64, `STRATA_ADAPT_KMISS=2,4`, `--adapt-every 1 --adapt-swaps 32`) plus the IQ3_S
  ARENA mode (`STRATA_RAM_KEEP_GIB=2`) and `STRATA_ADAPT_OVERLAP=1`; no lossy switch (the output equals the exact stack).  It needs a PC
  with >= 62 GB RAM and a 58 GB memory scope (`systemd-run --user --scope -p MemoryMax=58G -p MemorySwapMax=0`, as
  tools/pancake/capped.sh): setup writes the run script with the scope.  Below 62 GB RAM it falls back to the plain exact stack (no arena,
  no cap).  Gates passed (bench spec 1123 arm `arena-overlap-exact`): token forcing class A, history task gate PASS (204/300 against the
  reference 207/300, -1.0 pts, 95% [-3.0, +0.7]); experimental until a second pair.  `--profile stock` undoes it.
* `pancake-iq3-ecap` - the same plus the LOSSY speculative-window cap (`STRATA_VERIFY_ECAP=0`, `STRATA_VERIFY_ECAP_MIN_ROWS=5`), explicit
  opt-in: `flashnext-iq3_s-v0224-pancake-iq3-ecap-hip.json` (the arena arm of bench spec 1122).  Lossy-small: about -3 points on the
  history task gate (197/300 against 207/300, 95% [-6.7, -0.0], inconclusive); edit decode 178-182 tok/s.

Only the HIP backend is touched (the settings are engine-wide, but only measured on gfx1100); another backend gets one warning
and the stock config.  `STRATA_TUNED_FLAGS` / `--no-tuned-flags` belong to the server's per-hardware file
(strata_control/tuned_flags.py) and are not changed here.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable

PROFILES = ("stock", "pancake-exact", "pancake", "pancake-iq3", "pancake-iq3-ecap")
IQ3 = "pancake-iq3"            # explicit opt-in only: never the default (see apply()); since 2026-12-03 the EXACT arena recipe
IQ3_ECAP = "pancake-iq3-ecap"  # explicit opt-in only: the same plus the LOSSY speculative-window cap
IQ3_PROFILES = (IQ3, IQ3_ECAP)
DEFAULT = "pancake-exact"    # the fork default; only where it applies (see applies())
STOCK = "stock"
#: the one context the presets were measured in (Qwen3.8-Flash-Next IQ2_XS, one RX 7900 XT / gfx1100, HIP)
MEASURED = {"arch": "gfx1100", "family": "qwen", "model": "IQ2_XS"}
STOCK_PRESET = "flashnext-iq2_xs-v0223-stock-hip.json"
PRESETS = {"pancake-exact": "flashnext-iq2_xs-v0224-pancake-exact-hip.json",
           "pancake": "flashnext-iq2_xs-v0224-pancake-hip.json",
           "pancake-iq3": "flashnext-iq3_s-v0224-pancake-iq3-hip.json",
           "pancake-iq3-ecap": "flashnext-iq3_s-v0224-pancake-iq3-ecap-hip.json"}
#: pancake-iq3 / pancake-iq3-ecap: the one context they were measured in (specs 1121-1123, Qwen3.8-Flash-Next IQ3_S, RX 7900 XT / gfx1100, HIP, Linux)
IQ3_MEASURED = {"arch": "gfx1100", "family": "qwen", "model": "IQ3_S"}
IQ3_CAP = "58G"                # the scope memory cap of the arena arm (tools/pancake/capped.sh: CAP=58G; its default is 54G)
IQ3_MIN_RAM_GIB = 62.0         # the box has 63.6 GB; the cap leaves 5.6 GB for the OS
#: the env entries that make the arena arm (without them: the plain iq3s-stack)
IQ3_ARENA_ENV = ("STRATA_RAM_KEEP_GIB", "STRATA_ADAPT_OVERLAP")
IQ3_ENV_NAMES = frozenset(IQ3_ARENA_ENV)       # setup-owned in an IQ3_S config only (setup.carry_over)
#: engine options of the low-RAM modes: they replace the arena, so the arena arm does not apply with any of them
LOW_RAM_ARGS = ("--resident-experts", "--mmap-experts", "--resident-budget-gib", "--ssd-experts")
IQ3_LINE = ("profile pancake-iq3 (experimental, 58 GB memory cap, needs >= 62 GB RAM; exact: output equals the exact stack, gates: token "
            "forcing class A, history task gate PASS; --profile stock to undo)")
IQ3_PLAIN_LINE = ("profile pancake-iq3 (experimental; exact; plain stack, no arena: this PC cannot give the 58 GB scope; "
                  "--profile stock to undo)")
IQ3_ECAP_LINE = ("profile pancake-iq3-ecap (experimental, lossy, 58 GB memory cap, needs >= 62 GB RAM; --profile stock to undo)")
IQ3_ECAP_PLAIN_LINE = ("profile pancake-iq3-ecap (experimental, lossy; plain stack, no arena: this PC cannot give the 58 GB scope; "
                       "--profile stock to undo)")
IQ3_LOSSY_NOTE = ("pancake-iq3-ecap includes the LOSSY speculative-window cap (STRATA_VERIFY_ECAP=0, MIN_ROWS 5): lossy-small, about -3 points "
                  "on the history task gate on IQ3_S (300 runs per arm: 197/300 against the reference 207/300, -3.3 pts, 95% [-6.7, -0.0], "
                  "inconclusive; standard task gate 88/90 against 90/90; token forcing class A); edit decode 178-182 tok/s.  "
                  "--profile pancake-iq3 is the exact recipe without it (history task gate 204/300, PASS)")
#: every "env" name a profile can write: setup's own (a re-run without the profile takes them out again)
ENV_NAMES = frozenset({"STRATA_VERIFY_ECAP", "STRATA_VERIFY_ECAP_MIN_ROWS", "STRATA_ADAPT_SWAPS_AUTO", "STRATA_PROMPT_TAIL",
                       "STRATA_PROMPT_TAIL_W", "STRATA_ADAPT_KMISS"})
LOSSY_NOTE = ("lossy: STRATA_VERIFY_ECAP caps the experts of speculative-window draft rows (measured on v0.2.24: edit +92% cold / "
              "+40% warm; quality gates passed on an earlier build, not rerun on v0.2.24)")


def preset_dir(root: Path) -> Path:
    """`root` is the terminal folder (setup.py's ROOT); the presets sit beside it in a checkout."""
    return Path(root).parent / "configs" / "pancake"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def split_args(args: list[str]) -> list[list[str]]:
    out: list[list[str]] = []
    for a in args:
        a = str(a)
        if a.startswith("--") or not out:
            out.append([a])
        else:
            out[-1].append(a)
    return out


def delta(profile: str, root: Path) -> tuple[dict[str, str], list[list[str]]]:
    """(env entries, option groups) the profile's preset has beyond the stock preset."""
    d = preset_dir(root)
    stock, prof = _load(d / STOCK_PRESET), _load(d / PRESETS[profile])
    senv = stock.get("env") or {}
    env = {k: str(v) for k, v in (prof.get("env") or {}).items() if str(senv.get(k)) != str(v)}
    have = {g[0] for g in split_args(stock.get("args") or [])}
    groups = [g for g in split_args(prof.get("args") or []) if g[0] not in have]
    return env, groups


def applies(*, hip: bool, arch: Any = None, family: Any = None, model: Any = None, multi: Any = None) -> bool:
    """True when the install is the one the presets were measured on: HIP, gfx1100, one card, Flash-Next (qwen) IQ2_XS."""
    return bool(hip) and not multi and str(arch or "").split(":")[0].lower() == MEASURED["arch"]         and family == MEASURED["family"] and str(model or "").upper() == MEASURED["model"]


def _merge(cfg: dict[str, Any], env: dict[str, str], groups: list[list[str]]) -> None:
    """Add the profile's env entries and option groups to `cfg` (in place)."""
    cfg["env"] = {**(cfg.get("env") or {}), **env}
    args = [str(a) for a in cfg.get("args") or []]
    for g in groups:                                   # an option the config has already is replaced, never doubled
        i = next((n for n, a in enumerate(args) if a == g[0]), None)
        if i is not None:
            j = i + 1
            while j < len(args) and not args[j].startswith("--"):
                j += 1
            args[i:j] = g
        else:
            args += g
    if isinstance(cfg.get("args"), list):
        cfg["args"][:] = args                          # in place: setup keeps other names for this list
    else:
        cfg["args"] = args


def applies_iq3(*, hip: bool, arch: Any = None, family: Any = None, model: Any = None, multi: Any = None, linux: bool = True) -> bool:
    """True when the install is the one pancake-iq3 was measured on: HIP on Linux, gfx1100, one card, Flash-Next (qwen) IQ3_S."""
    return bool(hip) and bool(linux) and not multi and str(arch or "").split(":")[0].lower() == IQ3_MEASURED["arch"] \
        and family == IQ3_MEASURED["family"] and str(model or "").upper() == IQ3_MEASURED["model"]


def scope_cap(cfg: dict[str, Any]) -> str | None:
    """The memory cap ("58G") the run script of `cfg` needs, or None.  Only a config with the whole arena arm (STRATA_RAM_KEEP_GIB=2 and
    STRATA_ADAPT_OVERLAP=1 on the IQ3_S pack) gets one; every other config is None, so its run script is the one setup always wrote."""
    env = cfg.get("env") or {}
    if str(env.get("STRATA_RAM_KEEP_GIB")) == "2" and str(env.get("STRATA_ADAPT_OVERLAP")) == "1" \
            and "iq3_s" in str(cfg.get("model_name") or "").lower():
        return IQ3_CAP
    return None


def scope_prefix(cap: str = IQ3_CAP) -> list[str]:
    """The command words that start a program in a capped scope, as tools/pancake/capped.sh does."""
    return ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={cap}", "-p", "MemorySwapMax=0", "--"]


def _apply_iq3(cfg: dict[str, Any], root: Path, *, hip: bool, say: Callable[[str], None], warn: Callable[[str], None], arch: Any,
               family: Any, model: Any, multi: Any, ram: Any, linux: bool, profile: str = IQ3) -> dict[str, Any]:
    """`--profile pancake-iq3` (exact arena recipe) or `--profile pancake-iq3-ecap` (plus the lossy cap), explicit only.  Not applicable
    here: one warning and the stock config, untouched."""
    ecap = profile == IQ3_ECAP
    if not applies_iq3(hip=hip, arch=arch, family=family, model=model, multi=multi, linux=linux):
        warn(f"--profile {profile}: measured only on HIP / Linux, one gfx1100 card, Qwen3.8-Flash-Next IQ3_S; this install is another, "
             "the stock config is kept")
        return cfg
    try:
        env, groups = delta(profile, root)
    except (OSError, ValueError, KeyError) as e:
        warn(f"--profile {profile}: the preset {PRESETS[profile]} could not be read ({e}); the stock config is kept")
        return cfg
    try:
        ram_gib = float(ram)
    except (TypeError, ValueError):
        ram_gib = 0.0
    low_ram = [a for a in (cfg.get("args") or []) if str(a) in LOW_RAM_ARGS]
    arena = ram_gib >= IQ3_MIN_RAM_GIB and not low_ram
    if not arena:
        for k in IQ3_ARENA_ENV:
            env.pop(k, None)
        why = (f"this PC has {ram_gib:.0f} GB RAM (the arena needs >= {IQ3_MIN_RAM_GIB:.0f} GB)" if ram_gib < IQ3_MIN_RAM_GIB
               else f"the config uses a low-RAM mode ({' '.join(low_ram)})")
        warn(f"--profile {profile}: {why}; falling back to the plain IQ3_S stack (no arena, no STRATA_RAM_KEEP_GIB / STRATA_ADAPT_OVERLAP, "
             "no memory cap)")
    _merge(cfg, env, groups)
    say((IQ3_ECAP_LINE if ecap else IQ3_LINE) if arena else (IQ3_ECAP_PLAIN_LINE if ecap else IQ3_PLAIN_LINE))
    say("  " + ", ".join([f"{k}={v}" for k, v in env.items()] + [" ".join(g) for g in groups]))
    if arena:
        say(f"  run it in a {IQ3_CAP} memory scope: {' '.join(scope_prefix())} <server command> (the run script setup writes does this; "
            "tools/pancake/capped.sh with CAP=58G is the same)")
        if not shutil.which("systemd-run"):
            warn("systemd-run was not found: no scope can be made here.  Start the server with exactly: "
                 f"{' '.join(scope_prefix())} python terminal/serve/server.py --engine strata --config <this config>; the run script refuses to start "
                 "the arena without the cap (PANCAKE_IQ3_NOCAP=1 overrides)")
    if ecap:
        warn(IQ3_LOSSY_NOTE)
    return cfg


def apply(cfg: dict[str, Any], profile: str | None, root: Path, *, hip: bool, say: Callable[[str], None] = print,
          warn: Callable[[str], None] = print, arch: Any = None, family: Any = None, model: Any = None,
          multi: Any = None, ram: Any = None, linux: bool = True) -> dict[str, Any]:
    """`cfg` with the profile applied (in place).  `stock`, an unknown name or a non-HIP config is left exactly as it is.
    `profile` None or "" is the DEFAULT (pancake-exact): it acts only where applies() holds, and is silent everywhere else, so
    every other setup is unchanged.  An explicit profile name acts on any HIP install (and warns on another backend)."""
    implicit = profile in (None, "")
    if profile == STOCK:
        return cfg
    if implicit:
        if not applies(hip=hip, arch=arch, family=family, model=model, multi=multi):
            return cfg
        profile = DEFAULT
    if profile not in PRESETS:
        warn(f"unknown profile {profile!r} (stock, pancake-exact, pancake, pancake-iq3, pancake-iq3-ecap): the stock config is kept")
        return cfg
    if profile in IQ3_PROFILES:                        # explicit only: the implicit default above is always pancake-exact
        if not hip:
            warn(f"--profile {profile}: measured on the HIP backend (RX 7900 XT) only; this install is not HIP, the stock config is kept")
            return cfg
        return _apply_iq3(cfg, root, hip=hip, say=say, warn=warn, arch=arch, family=family, model=model, multi=multi, ram=ram, linux=linux,
                          profile=profile)
    if not hip:
        warn(f"--profile {profile}: measured on the HIP backend (RX 7900 XT) only; this install is not HIP, the stock config is kept")
        return cfg
    try:
        env, groups = delta(profile, root)
    except (OSError, ValueError, KeyError) as e:
        warn(f"--profile {profile}: the preset {PRESETS[profile]} could not be read ({e}); the stock config is kept")
        return cfg
    _merge(cfg, env, groups)
    body = ", ".join([f"{k}={v}" for k, v in env.items()] + [" ".join(g) for g in groups])
    if implicit:
        say(f"profile {profile} (default): {body}; exact, the output equals stock.  Switch: --profile stock (plain upstream setup) "
            "or --profile pancake (adds the lossy speculative-window cap)")
    else:
        say(f"profile {profile}: {body}")
    if profile == "pancake":
        warn(LOSSY_NOTE)
    return cfg
