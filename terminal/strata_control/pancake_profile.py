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

* `pancake-inkling-longctx` - Inkling-2-Mini, explicit opt-in only (never the default): STRATA_INK_GQA_SHARED=1, STRATA_INK_DEC_SPLITS=16,
  STRATA_INK_DEC_FUSE=31 and nothing else; HIP, one card, gfx1100..gfx1103.  Near-equivalent, NOT bit-exact (see INK_DESCRIPTION).
  `--profile stock` or a re-run without the profile takes the three entries out again.
* `pancake-q36`    - Qwen3.6-35B-A3B / Ornith-1.5 (the q36 engine path), explicit opt-in only (never the default): `--kv fp16`, nothing else; HIP,
  one card, gfx1100.  The q36 engine's K/V cache is fp32 by default (4 KiB per token per attention layer); fp16 halves it.  Measured on
  Qwen3.6 UD-Q4_K_XL, RX 7900 XT: decode at 32K +36% (47.7 -> 65.1 tok/s, ONE repeat), text identical to fp32 on the short cases; the
  64K prefill is unchanged.  Quality at long context and the other models are being gated (see Q36_NOTE); `--profile stock` undoes it.

* `pancake-q20` / `pancake-q20-max` - the Q2_0 pack, explicit opt-in only (never the default), applied by the install tiers `balanced` /
  `max` of the engine `flashnext-q20` (terminal/data/install-tiers.json) or by `--profile`: HIP, one gfx1100 card, Qwen3.8-Flash-Next
  (`qwen3.8-flash-next-q2_0`).  They are the two caps of ONE switch, so exclusive: `pancake-q20` = `STRATA_VERIFY_ECAP=1`,
  `pancake-q20-max` = `STRATA_VERIFY_ECAP=0` + `STRATA_VERIFY_ECAP_MIN_ROWS=5`.  Both are LOSSY (default off, the output differs from
  stock) and gain on edit-style prompts only (T-2171, gates T-2189, T-2190, T-2196, T-2197); measured on an earlier build, not re-run on
  the final head.  They add env entries only: the pack and engine options are the ones setup wrote.  The same switch was dropped for
  IQ3_S (history gate -4.7 pts, T-2158), so these profiles never act on another pack.  An explicit user value for
  `STRATA_VERIFY_ECAP` (environment or run config) wins: the profile then writes neither ECAP entry.  Presets:
  `flashnext-q2_0-v0227-pancake-q20-hip.json` / `flashnext-q2_0-v0227-pancake-q20-max-hip.json` (no Q2_0 preset existed; the members
  are the arms of the measured spec 1500 stage, ledger T-2171).

Only the HIP backend is touched (the settings are engine-wide, but only measured on gfx1100); another backend gets one warning
and the stock config.  `STRATA_TUNED_FLAGS` / `--no-tuned-flags` belong to the server's per-hardware file
(strata_control/tuned_flags.py) and are not changed here.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable, Iterable

Q36 = "pancake-q36"            # explicit opt-in only, the q36 engine path (Qwen3.6 / Ornith, HIP gfx1100): never the default (see apply_q36_kv())
INK = "pancake-inkling-longctx"   # explicit opt-in only, Inkling-2-Mini (HIP, gfx1100..gfx1103): never the default (see apply_inkling())
Q20 = "pancake-q20"            # explicit opt-in only (tier balanced of the Q2_0 pack): STRATA_VERIFY_ECAP=1
Q20_MAX = "pancake-q20-max"    # explicit opt-in only (tier max of the Q2_0 pack): STRATA_VERIFY_ECAP=0 + MIN_ROWS 5; the alternative of Q20 (one switch, two caps)
Q20_PROFILES = (Q20, Q20_MAX)
PROFILES = ("stock", "pancake-exact", "pancake", "pancake-iq3", INK, Q20, Q20_MAX, Q36)
IQ3 = "pancake-iq3"            # explicit opt-in only: never the default (see apply()); since 2026-12-03 the EXACT arena recipe
IQ3_PROFILES = (IQ3,)
DEFAULT = "pancake-exact"    # the fork default; only where it applies (see applies())
STOCK = "stock"
#: the one context the presets were measured in (Qwen3.8-Flash-Next IQ2_XS, one RX 7900 XT / gfx1100, HIP)
MEASURED = {"arch": "gfx1100", "family": "qwen", "model": "IQ2_XS"}
STOCK_PRESET = "flashnext-iq2_xs-v0223-stock-hip.json"
PRESETS = {"pancake-exact": "flashnext-iq2_xs-v0224-pancake-exact-hip.json",
           "pancake": "flashnext-iq2_xs-v0224-pancake-hip.json",
           "pancake-iq3": "flashnext-iq3_s-v0224-pancake-iq3-hip.json",
           Q20: "flashnext-q2_0-v0227-pancake-q20-hip.json",
           Q20_MAX: "flashnext-q2_0-v0227-pancake-q20-max-hip.json"}
#: the Q2_0 profiles: the one context they were measured in (spec 1500, T-2171: Q2_0 pack, one RX 7900 XT / gfx1100, HIP, positives-v0227)
Q20_MEASURED = {"arch": "gfx1100", "family": "qwen", "model": "Q2_0"}
Q20_ECAP = "STRATA_VERIFY_ECAP"
Q20_LOSSY_NOTE = ("lossy: STRATA_VERIFY_ECAP caps the experts of speculative-window draft rows, default off; the text differs from stock; "
                  "gains on edit-style prompts only (short and 64K decode flat); measured on an earlier build, not re-run on the final head "
                  "(TEST_LEDGER.md T-2171, T-2189, T-2190, T-2196, T-2197)")
#: pancake-iq3: the one context it was measured in (specs 1121-1123, Qwen3.8-Flash-Next IQ3_S, RX 7900 XT / gfx1100, HIP, Linux)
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
#: every "env" name a profile can write: setup's own (a re-run without the profile takes them out again)
ENV_NAMES = frozenset({"STRATA_VERIFY_ECAP", "STRATA_VERIFY_ECAP_MIN_ROWS", "STRATA_ADAPT_SWAPS_AUTO", "STRATA_PROMPT_TAIL",
                       "STRATA_PROMPT_TAIL_W", "STRATA_ADAPT_KMISS", "STRATA_HIP_RAW_BUFFER_WEIGHTS"})   # the last: L11 raw-buffer weight loads, exact, mode 2 (release 0.2.27)
LOSSY_NOTE = ("lossy: STRATA_VERIFY_ECAP caps the experts of speculative-window draft rows (measured on v0.2.24: edit +92% cold / "
              "+40% warm; quality gates passed on an earlier build, not rerun on v0.2.24)")


#: pancake-inkling-longctx: exactly these three switches, nothing else (owner decision 2026-12-04).  The engine takes them on the generic
#: gfx1100..gfx1103 path only (strata-inkling logs "off" elsewhere), so the profile is refused on any other card.
INK_ENV = {"STRATA_INK_GQA_SHARED": "1", "STRATA_INK_DEC_SPLITS": "16", "STRATA_INK_DEC_FUSE": "31"}
INK_ENV_NAMES = frozenset(INK_ENV)
INK_ARCHES = ("gfx1100", "gfx1101", "gfx1102", "gfx1103")
INK_FAMILY = "inkling-2-mini"
#: the one-line description shown by `setup --profile` (help) and printed when the profile is applied
INK_DESCRIPTION = ("pancake-inkling-longctx (opt-in, Inkling-2-Mini on gfx1100..gfx1103, HIP): STRATA_INK_GQA_SHARED=1, STRATA_INK_DEC_SPLITS=16, "
                   "STRATA_INK_DEC_FUSE=31; NEAR-equivalent, NOT bit-exact (only DEC_FUSE=31 is): decode +3% at 32K, +12.5% at 64K, +14% at 118K "
                   "with the DFlash 2 drafter, edit / 4K -1..-3%; mean KL vs stock logits 1.4e-4..7e-4, top-1 flips 0-3 of 128 rows")
INK_NOTE = ("pancake-inkling-longctx is NOT bit-exact: the shared-K/V attention and the 16-split decode attention reorder reductions "
            "(deterministic run to run; compare with greedy agreement, not hashes).  Measured with the DFlash 2 drafter: decode +3% at 32K, "
            "+12.5% at 64K, +14% at 118K, edit / 4K -1..-3%.  Use it for long contexts; `--profile stock` (or a re-run without the profile) undoes it")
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
    stock, prof = ({} if profile in Q20_PROFILES else _load(d / STOCK_PRESET)), _load(d / PRESETS[profile])   # the Q2_0 presets hold their own members only (setup wrote the pack)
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
def applies_q20(*, hip: bool, arch: Any = None, family: Any = None, model: Any = None, multi: Any = None) -> bool:
    """True when the install is the one the Q2_0 profiles were measured on: HIP, gfx1100, one card, Flash-Next (qwen) Q2_0."""
    return bool(hip) and not multi and str(arch or "").split(":")[0].lower() == Q20_MEASURED["arch"] \
        and family == Q20_MEASURED["family"] and str(model or "").upper() == Q20_MEASURED["model"]


def _apply_q20(cfg: dict[str, Any], root: Path, profile: str, *, hip: bool, say: Callable[[str], None], warn: Callable[[str], None],
               arch: Any, family: Any, model: Any, multi: Any, explicit_env: Iterable[str]) -> dict[str, Any]:
    """`pancake-q20` / `pancake-q20-max` (explicit only): the preset's env entries on a Q2_0 / gfx1100 / HIP config.  Not applicable here: one
    warning and the config untouched (the same switch is not allowed on another pack: IQ3_S history gate, T-2158)."""
    if not applies_q20(hip=hip, arch=arch, family=family, model=model, multi=multi):
        warn(f"--profile {profile}: measured only on HIP, one gfx1100 card, Qwen3.8-Flash-Next Q2_0 (edit-style prompts); this install is "
             "another, the stock config is kept")
        return cfg
    try:
        env, groups = delta(profile, root)
    except (OSError, ValueError, KeyError) as e:
        warn(f"--profile {profile}: the preset {PRESETS[profile]} could not be read ({e}); the stock config is kept")
        return cfg
    if Q20_ECAP in {str(k) for k in explicit_env}:      # the person's own cap wins: neither the cap nor its MIN_ROWS companion is written
        warn(f"--profile {profile}: {Q20_ECAP} was set explicitly and is kept (the profile does not override it)")
        return cfg
    for other in Q20_PROFILES:                          # the two caps are alternatives of one switch: the other one's entries (at its own values) go out
        if other != profile:
            try:
                oenv = delta(other, root)[0]
            except (OSError, ValueError, KeyError):
                continue
            cfg["env"] = {k: v for k, v in (cfg.get("env") or {}).items() if k in env or str(oenv.get(k)) != str(v)}
    _merge(cfg, env, groups)
    say(f"profile {profile} (opt-in, LOSSY): " + ", ".join(f"{k}={v}" for k, v in env.items()) + "; --profile stock (or a re-run without the profile) undoes it")
    warn(Q20_LOSSY_NOTE)
    return cfg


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
    """`--profile pancake-iq3` (exact arena recipe), explicit only.  Not applicable
    here: one warning and the stock config, untouched."""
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
    say(IQ3_LINE if arena else IQ3_PLAIN_LINE)
    say("  " + ", ".join([f"{k}={v}" for k, v in env.items()] + [" ".join(g) for g in groups]))
    if arena:
        say(f"  run it in a {IQ3_CAP} memory scope: {' '.join(scope_prefix())} <server command> (the run script setup writes does this; "
            "tools/pancake/capped.sh with CAP=58G is the same)")
        if not shutil.which("systemd-run"):
            warn("systemd-run was not found: no scope can be made here.  Start the server with exactly: "
                 f"{' '.join(scope_prefix())} python terminal/serve/server.py --engine strata --config <this config>; the run script refuses to start "
                 "the arena without the cap (PANCAKE_IQ3_NOCAP=1 overrides)")
    return cfg


def applies_inkling(*, hip: bool, arch: Any = None, multi: Any = None) -> bool:
    """True when the install is the one pancake-inkling-longctx was measured on: HIP, one card, gfx1100..gfx1103."""
    return bool(hip) and not multi and str(arch or "").split(":")[0].lower() in INK_ARCHES


def apply_inkling(cfg: dict[str, Any], *, hip: bool, say: Callable[[str], None] = print, warn: Callable[[str], None] = print,
                  arch: Any = None, multi: Any = None) -> dict[str, Any]:
    """`--profile pancake-inkling-longctx` for an Inkling-2-Mini config (explicit only): adds the three INK_ENV entries to "env" and nothing
    else.  Not applicable here: one warning and the config untouched."""
    if not applies_inkling(hip=hip, arch=arch, multi=multi):
        warn(f"--profile {INK}: measured on HIP, one card, gfx1100..gfx1103 (the engine takes the switches on that path only); "
             "this install is another, the stock config is kept")
        return cfg
    cfg["env"] = {**(cfg.get("env") or {}), **INK_ENV}
    say(f"profile {INK}: " + ", ".join(f"{k}={v}" for k, v in INK_ENV.items()))
    warn(INK_NOTE)
    return cfg


def drop_inkling_env(old_env: dict[str, Any]) -> set[str]:
    """The profile's entries of an earlier run config that setup owns (the value is the profile's own): a re-run without the profile
    removes them; a value the person set by hand is not touched."""
    return {k for k, v in (old_env or {}).items() if k in INK_ENV and str(v) == INK_ENV[k]}


def apply(cfg: dict[str, Any], profile: str | None, root: Path, *, hip: bool, say: Callable[[str], None] = print,
          warn: Callable[[str], None] = print, arch: Any = None, family: Any = None, model: Any = None,
          multi: Any = None, ram: Any = None, linux: bool = True, explicit_env: Iterable[str] = ()) -> dict[str, Any]:
    """`cfg` with the profile applied (in place).  `stock`, an unknown name or a non-HIP config is left exactly as it is.
    `profile` None or "" is the DEFAULT (pancake-exact): it acts only where applies() holds, and is silent everywhere else, so
    every other setup is unchanged.  An explicit profile name acts on any HIP install (and warns on another backend)."""
    implicit = profile in (None, "")
    if profile == Q36:                                 # the q36 engine path only (setup.install_own_path calls apply_q36_kv); another install ignores it
        warn(f"--profile {Q36} applies to Qwen3.6 / Ornith (the q36 engine path) only; this install is another model, the stock config is kept")
        return cfg
    if profile == INK:                                 # Inkling-2-Mini only (setup.install_inkling2 calls apply_inkling); a Qwen install ignores it
        warn(f"--profile {INK} applies to Inkling-2-Mini only; this install is another model, the stock config is kept")
        return cfg
    if profile == STOCK:
        return cfg
    if implicit:
        if not applies(hip=hip, arch=arch, family=family, model=model, multi=multi):
            return cfg
        profile = DEFAULT
    if profile not in PRESETS:
        warn(f"unknown profile {profile!r} (stock, pancake-exact, pancake, pancake-iq3, pancake-inkling-longctx, pancake-q20, pancake-q20-max, pancake-q36): the stock config is kept")
        return cfg
    if profile in Q20_PROFILES:                        # explicit only (the Q2_0 tiers or --profile): never the implicit default above
        if not hip:
            warn(f"--profile {profile}: measured on the HIP backend (RX 7900 XT) only; this install is not HIP, the stock config is kept")
            return cfg
        return _apply_q20(cfg, root, profile, hip=hip, say=say, warn=warn, arch=arch, family=family, model=model, multi=multi,
                          explicit_env=explicit_env)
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
