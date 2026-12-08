"""EXPERIMENTAL design skeleton of the Q2_0 pack profiles `pancake-q20` and `pancake-q20-ecap` (Q2_0 pack program, branch q20-audit).

NOT wired into setup: strata_control/pancake_profile.py (PROFILES, the `--profile` choices, the implicit default) is untouched, so `setup` on a
Q2_0 install writes the stock config exactly as before (test_setup_pancake_profile.test_default_is_silent_and_unchanged_elsewhere pins that).
Wiring it is three lines in setup (a `--profile pancake-q20` choice that calls apply_q20), after the box numbers exist; until then this module
only answers "what would the profile write" so the bench stages and the tests can pin it.

* `pancake-q20`      - `flashnext-q2_0-v0224-pancake-q20-hip.json`: the EXACT members of bench spec 1300 arm `q20-exact` (STRATA_ADAPT_SWAPS_AUTO=1,
  STRATA_PROMPT_TAIL=1 W=64, STRATA_ADAPT_KMISS=2,4, `--adapt-every 1 --adapt-swaps 32`).  Output equals stock.  No arena variable and no
  memory scope: the Q2_0 pack (arena payload 31.64 GiB) runs in the engine's own arena mode.  NOT MEASURED on Q2_0 on v0.2.24.
* `pancake-q20-ecap` - `...-pancake-q20-ecap-hip.json`: the same plus the LOSSY speculative-window cap (STRATA_VERIFY_ECAP=0, MIN_ROWS 5).  Separate
  on purpose: Q2_0 is the weakest quant of the family (author KL 0.315 vs IQ3_S 0.144) and no gate has run for ECAP on it.

Explicit opt-in only, never the default.  Only the measured shape applies: HIP, gfx1100, one card, Flash-Next (qwen) at Q2_0; anything else gets
one warning and the config unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from . import pancake_profile as PP

Q20 = "pancake-q20"
Q20_ECAP = "pancake-q20-ecap"
Q20_PROFILES = (Q20, Q20_ECAP)
Q20_PRESETS = {Q20: "flashnext-q2_0-v0224-pancake-q20-hip.json",
               Q20_ECAP: "flashnext-q2_0-v0224-pancake-q20-ecap-hip.json"}
#: the context the skeleton is designed for (nothing is measured in it yet)
Q20_MEASURED = {"arch": "gfx1100", "family": "qwen", "model": "Q2_0"}
Q20_ENV_NAMES = PP.ENV_NAMES      # the same stack members; nothing arena-specific
EXPERIMENTAL_LINE = ("profile {name} (EXPERIMENTAL, not measured on Q2_0; confirm with --profile stock to undo)")
Q20_LOSSY_NOTE = ("pancake-q20-ecap includes the LOSSY speculative-window cap (STRATA_VERIFY_ECAP=0): no quality or task gate has run for it on Q2_0, "
                  "the weakest quant of the family (author KL 0.315 vs IQ3_S 0.144)")


def applies_q20(*, hip: bool, arch: Any = None, family: Any = None, model: Any = None, multi: Any = None, linux: bool = True) -> bool:
    """True for the one setup the skeleton is designed for: HIP on Linux, gfx1100, one card, Flash-Next (qwen) Q2_0."""
    return bool(hip) and bool(linux) and not multi and str(arch or "").split(":")[0].lower() == Q20_MEASURED["arch"] \
        and family == Q20_MEASURED["family"] and str(model or "").upper() == Q20_MEASURED["model"]


def delta_q20(profile: str, root: Path) -> tuple[dict[str, str], list[list[str]]]:
    """(env entries, option groups) the profile's preset has beyond the stock preset (the same rule as pancake_profile.delta)."""
    d = PP.preset_dir(root)
    stock, prof = PP._load(d / PP.STOCK_PRESET), PP._load(d / Q20_PRESETS[profile])
    senv = stock.get("env") or {}
    env = {k: str(v) for k, v in (prof.get("env") or {}).items() if str(senv.get(k)) != str(v)}
    have = {g[0] for g in PP.split_args(stock.get("args") or [])}
    groups = [g for g in PP.split_args(prof.get("args") or []) if g[0] not in have]
    return env, groups


def apply_q20(cfg: dict[str, Any], profile: str, root: Path, *, hip: bool, say: Callable[[str], None] = print,
              warn: Callable[[str], None] = print, arch: Any = None, family: Any = None, model: Any = None, multi: Any = None,
              linux: bool = True) -> dict[str, Any]:
    """`cfg` with the profile applied (in place).  An unknown name, another setup or a non-HIP config: one warning, `cfg` unchanged."""
    if profile not in Q20_PRESETS:
        warn(f"unknown Q2_0 profile {profile!r} ({', '.join(Q20_PROFILES)}): the stock config is kept")
        return cfg
    if not applies_q20(hip=hip, arch=arch, family=family, model=model, multi=multi, linux=linux):
        warn(f"--profile {profile}: designed for HIP / Linux, one gfx1100 card, Qwen3.8-Flash-Next Q2_0 (not measured there yet); this install is "
             "another, the stock config is kept")
        return cfg
    try:
        env, groups = delta_q20(profile, root)
    except (OSError, ValueError, KeyError) as e:
        warn(f"--profile {profile}: the preset {Q20_PRESETS[profile]} could not be read ({e}); the stock config is kept")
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
        cfg["args"][:] = args
    else:
        cfg["args"] = args
    say(EXPERIMENTAL_LINE.format(name=profile))
    say("  " + ", ".join([f"{k}={v}" for k, v in env.items()] + [" ".join(g) for g in groups]))
    if profile == Q20_ECAP:
        warn(Q20_LOSSY_NOTE)
    return cfg
