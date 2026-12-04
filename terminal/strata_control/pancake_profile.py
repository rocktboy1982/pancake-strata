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

* `pancake-q36`    - Qwen3.6-35B-A3B / Ornith-1.5 (the q36 engine path), explicit opt-in only (never the default): `--kv fp16`, nothing else; HIP,
  one card, gfx1100.  The q36 engine's K/V cache is fp32 by default (4 KiB per token per attention layer); fp16 halves it.  Measured on
  Qwen3.6 UD-Q4_K_XL, RX 7900 XT: decode at 32K +36% (47.7 -> 65.1 tok/s, ONE repeat), text identical to fp32 on the short cases; the
  64K prefill is unchanged.  Quality at long context and the other models are being gated (see Q36_NOTE); `--profile stock` undoes it.

Only the HIP backend is touched (the settings are engine-wide, but only measured on gfx1100); another backend gets one warning
and the stock config.  `STRATA_TUNED_FLAGS` / `--no-tuned-flags` belong to the server's per-hardware file
(strata_control/tuned_flags.py) and are not changed here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

Q36 = "pancake-q36"            # explicit opt-in only, the q36 engine path (Qwen3.6 / Ornith, HIP gfx1100): never the default (see apply_q36_kv())
PROFILES = ("stock", "pancake-exact", "pancake", Q36)
DEFAULT = "pancake-exact"    # the fork default; only where it applies (see applies())
STOCK = "stock"
#: the one context the presets were measured in (Qwen3.8-Flash-Next IQ2_XS, one RX 7900 XT / gfx1100, HIP)
MEASURED = {"arch": "gfx1100", "family": "qwen", "model": "IQ2_XS"}
STOCK_PRESET = "flashnext-iq2_xs-v0223-stock-hip.json"
PRESETS = {"pancake-exact": "flashnext-iq2_xs-v0224-pancake-exact-hip.json",
           "pancake": "flashnext-iq2_xs-v0224-pancake-hip.json"}
#: every "env" name a profile can write: setup's own (a re-run without the profile takes them out again)
ENV_NAMES = frozenset({"STRATA_VERIFY_ECAP", "STRATA_VERIFY_ECAP_MIN_ROWS", "STRATA_ADAPT_SWAPS_AUTO", "STRATA_PROMPT_TAIL",
                       "STRATA_PROMPT_TAIL_W", "STRATA_ADAPT_KMISS"})
LOSSY_NOTE = ("lossy: STRATA_VERIFY_ECAP caps the experts of speculative-window draft rows (measured on v0.2.24: edit +92% cold / "
              "+40% warm; quality gates passed on an earlier build, not rerun on v0.2.24)")


#: pancake-q36: exactly one engine option, `--kv fp16`, nothing else (no env entry: the engine's own flag).  Default OFF; the profile never overrides
#: a --kv the person chose.  Written only; the quality gate (KL / needle / text agreement at 32K and 64K) has not run yet.
Q36_KV = "fp16"
Q36_ARCHES = ("gfx1100",)
Q36_FAMILIES = ("qwen36", "ornith")
Q36_DESCRIPTION = ("pancake-q36 (opt-in, Qwen3.6-35B-A3B / Ornith-1.5 on one gfx1100 card, HIP): --kv fp16 (the K/V cache at half the fp32 default); "
                   "MEASURED on Qwen3.6 UD-Q4_K_XL only: decode at 32K +36% (one repeat), text identical to fp32 on the short cases, 64K prefill "
                   "unchanged; frees ~2.75 GiB of VRAM.  NOT yet gated at long context; Q6_K_XL and Ornith not measured")
Q36_NOTE = ("pancake-q36 keeps the K/V cache in fp16 (the default is fp32).  Measured on Qwen3.6 UD-Q4_K_XL: decode at 32K +36% (one repeat), text "
            "identical to fp32 on the short cases; long-context quality and the Q6_K_XL / Ornith models have not been checked yet.  "
            "`--profile stock` (or a re-run without the profile) goes back to fp32; an explicit --kv is always kept")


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


def applies_q36(*, hip: bool, arch: Any = None, family: Any = None, multi: Any = None) -> bool:
    """True when the install is the one pancake-q36 was measured on: HIP, one card, gfx1100, a q36-engine family (Qwen3.6 / Ornith)."""
    return bool(hip) and not multi and str(arch or "").split(":")[0].lower() in Q36_ARCHES and family in Q36_FAMILIES


def apply_q36_kv(kv: str | None, *, hip: bool, say: Callable[[str], None] = print, warn: Callable[[str], None] = print, arch: Any = None,
                 family: Any = None, multi: Any = None) -> str | None:
    """`--profile pancake-q36` for a q36-engine install (explicit only): the K/V width setup writes as `--kv`.  `kv` is what the person asked for
    (--kv): kept as it is, the profile never overrides it.  None (nothing asked) becomes "fp16" where the profile applies; elsewhere one
    warning and None (the engine's fp32 default)."""
    if kv:
        say(f"profile {Q36}: --kv {kv} was asked for explicitly and is kept")
        return kv
    if not applies_q36(hip=hip, arch=arch, family=family, multi=multi):
        warn(f"--profile {Q36}: measured on HIP, one gfx1100 card, Qwen3.6 / Ornith (the q36 engine); this install is another, the stock config is kept")
        return None
    say(f"profile {Q36}: --kv {Q36_KV}")
    warn(Q36_NOTE)
    return Q36_KV


def apply(cfg: dict[str, Any], profile: str | None, root: Path, *, hip: bool, say: Callable[[str], None] = print,
          warn: Callable[[str], None] = print, arch: Any = None, family: Any = None, model: Any = None,
          multi: Any = None) -> dict[str, Any]:
    """`cfg` with the profile applied (in place).  `stock`, an unknown name or a non-HIP config is left exactly as it is.
    `profile` None or "" is the DEFAULT (pancake-exact): it acts only where applies() holds, and is silent everywhere else, so
    every other setup is unchanged.  An explicit profile name acts on any HIP install (and warns on another backend)."""
    implicit = profile in (None, "")
    if profile == Q36:                                 # the q36 engine path only (setup.install_own_path calls apply_q36_kv); another install ignores it
        warn(f"--profile {Q36} applies to Qwen3.6 / Ornith (the q36 engine path) only; this install is another model, the stock config is kept")
        return cfg
    if profile == STOCK:
        return cfg
    if implicit:
        if not applies(hip=hip, arch=arch, family=family, model=model, multi=multi):
            return cfg
        profile = DEFAULT
    if profile not in PRESETS:
        warn(f"unknown profile {profile!r} (stock, pancake-exact, pancake, pancake-q36): the stock config is kept")
        return cfg
    if not hip:
        warn(f"--profile {profile}: measured on the HIP backend (RX 7900 XT) only; this install is not HIP, the stock config is kept")
        return cfg
    try:
        env, groups = delta(profile, root)
    except (OSError, ValueError, KeyError) as e:
        warn(f"--profile {profile}: the preset {PRESETS[profile]} could not be read ({e}); the stock config is kept")
        return cfg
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
    body = ", ".join([f"{k}={v}" for k, v in env.items()] + [" ".join(g) for g in groups])
    if implicit:
        say(f"profile {profile} (default): {body}; exact, the output equals stock.  Switch: --profile stock (plain upstream setup) "
            "or --profile pancake (adds the lossy speculative-window cap)")
    else:
        say(f"profile {profile}: {body}")
    if profile == "pancake":
        warn(LOSSY_NOTE)
    return cfg
