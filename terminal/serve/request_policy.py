"""serve/request_policy.py - pancake request-class policy (default OFF): the server picks, per request, the speculative-window cap regime and the drafter.

    STRATA_REQUEST_POLICY=1                         the default table below
    STRATA_REQUEST_POLICY=edit=fast,chat=exact,tool=exact,long=exact,long_tokens=16384,guard=0.15,nockpt=0
    STRATA_POLICY_DRAFTER=1                         per-request drafter choice from the measured outcomes (mtp | dflash2), see DrafterSelector
    STRATA_POLICY_DRAFTER=accept,0.03,8,0.3         reward (tps | accept), switch margin, exploration period, optional candidate spec_min_p (draft length arm)

Unset (the default) nothing here runs: no key is added to any request, no line is printed, the engine line is exactly as before.

WHAT A REQUEST CAN CARRY.  Only two engine settings are read per request: the speculative-window expert cap (the lossy ECAP, key `ecap=<n>|off`, engine
STRATA_REQUEST_ECAP=1, serve/request_mode.py) and the drafter (`strata_tune.draft`, engine `--draft auto`, a dual start).  The "exact" members of the stack
(arena, overlap, swaps-auto, prompt tail, ...) are START-TIME and give the same tokens as stock (T-2007: exact tier == stock within noise), so per request
there are only two regimes that differ: `exact` (stock tokens: `ecap=off`) and `fast` (lossy: `ecap=<cap>`).  `stock` and `exact` are the same per-request
choice; the table accepts `stock` as a spelling of `exact`.

CLASSES (cheap, deterministic, from the request body only; serve/prompt_kind.py is the code-or-prose heuristic, biased to prose):
    tool   tools, a response_format of type json_schema / json_object, a grammar, or tool_choice other than none   -> never fast (HARD HOLD)
    long   estimated prompt tokens >= long_tokens (default 16384; characters / 3, an ESTIMATE that errs long)
    edit   the last user turn reads as code (prompt_kind)
    chat   anything else
Default table: tool=exact long=exact edit=fast chat=exact.  Evidence for it (all box rows, IQ2_XS / IQ3_S, positives build): ECAP lowered gate edit +92% cold /
+40% warm (T-2007), short and long gains smaller; token forcing class A on both packs (T-1889, qgiq3s); task gates: IQ3_S history gate -2.7 / -3.3 pts, interval
reaches -6.7 (INCONCLUSIVE, tgiq3sh); jmnargi's tight cap broke 12 of 20 tool turns (LEADS FK-50).  So fast is the lossy opt-in and the tool class is held exact.

QUALITY-AWARE CAP RULE (cap_rule): a tool / JSON / grammar request is exact whatever the table or the client says (the engine's own hold follows the grammar guard
only with --grammar on and is one window late); a client's explicit `"strata": {"mode": ...}` wins over the table except that it cannot make a tool request fast.
Step-level confidence (rows, windows, acceptance) is the engine's: STRATA_VERIFY_ECAP_MIN_ROWS / _MAX_ROWS (window-size band), _ROWS, _MINP, STRATA_WINDOW_POLICY;
a request's `fast` number REPLACES those for that request (verify_ecap_effective).  RegretGuard (below) is the request-level analogue: a class whose fast requests
accept clearly fewer drafts than its exact ones falls back to exact for a cool-off.  It is a SPEED guard (a cap that costs acceptance does not pay: spec 139
rows3 -25% edit, T-916), not a quality guard.

OPEN RISKS (not solved here): a fast request commits lossy K/V into the conversation cache and a later exact request of the same chat reuses it (hybrid-mode
research note); `nockpt=1` sends ckpt=0 with fast requests (no checkpoint of the lossy turn: costs the next turn's reuse).  Request classes are heuristics: a
wrong label only changes which regime a request gets; tool calls are held by body fields, not by what the model decides to say.

This module is pure Python (no engine, no I/O besides one print); every rule has a test in serve/test_request_policy.py.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field

from serve import prompt_kind, request_mode

POLICY_KEY = "_strata_policy"          # the request's key for the policy's ticket: set by assign() only (a client's value is dropped)
CLASSES = ("tool", "long", "edit", "chat")
REGIMES = ("exact", "fast")
DEFAULT_TABLE = {"tool": "exact", "long": "exact", "edit": "fast", "chat": "exact"}
LONG_TOKENS = 16384                    # the drafter prior's threshold (draft_route.hpp kMtpMinDefault); STRATA_DRAFT_ROUTE_MTP_MIN is the engine's own
CHARS_PER_TOKEN = 3                    # estimate: errs toward "long"
GUARD_TOL = 0.15                       # RegretGuard: fast acceptance more than 15% (relative) under the exact baseline trips it
GUARD_MIN_N = 4
GUARD_COOLOFF = 16
EMA = 0.35                             # the engine's own smoothing (draft_route.hpp record: 0.65 old + 0.35 new)


@dataclass
class Features:
    tools: bool = False
    json_out: bool = False
    grammar: bool = False
    turns: int = 1
    chars: int = 0
    kind: str = prompt_kind.PROSE


def _text_len(content) -> int:
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(len(p.get("text", "")) for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
    return 0


def features(req: dict, messages, tools, response_format) -> Features:
    """The request's features: no model, no I/O."""
    f = Features()
    tc = req.get("tool_choice") if isinstance(req, dict) else None
    f.tools = bool(tools) and tc != "none"
    rf = response_format if isinstance(response_format, dict) else None
    f.json_out = bool(rf) and rf.get("type") in ("json_schema", "json_object")
    f.grammar = bool(isinstance(req, dict) and req.get("grammar"))
    msgs = [m for m in (messages or []) if isinstance(m, dict)]
    f.turns = sum(1 for m in msgs if (m.get("role") or "").lower() == "user")
    f.chars = sum(_text_len(m.get("content")) for m in msgs)
    try:
        f.kind = prompt_kind.classify_messages(msgs).kind
    except Exception:       # a heuristic must never fail a request
        f.kind = prompt_kind.PROSE
    return f


def classify(f: Features, long_tokens: int = LONG_TOKENS) -> str:
    if f.tools or f.json_out or f.grammar:
        return "tool"
    if f.chars // CHARS_PER_TOKEN >= long_tokens:
        return "long"
    if f.kind == prompt_kind.CODE:
        return "edit"
    return "chat"


def size_bucket(f: Features, long_tokens: int = LONG_TOKENS) -> int:
    """Prompt size class for the drafter statistics: 0 under 4K estimated tokens, 1 under long_tokens, 2 from it up (draft_route.hpp's first two cuts)."""
    t = f.chars // CHARS_PER_TOKEN
    return 0 if t < 4096 else (1 if t < long_tokens else 2)


def cap_rule(cls: str, wanted: str, client: str | None, allow_client_fast_tools: bool = False) -> tuple[str, str]:
    """(regime, reason): the quality-aware cap rule.  `wanted` is the table's regime for the class, `client` the client's explicit mode or None."""
    if cls == "tool":
        if client == "fast" and not allow_client_fast_tools:
            return "exact", "tool-call / JSON / grammar request: held exact (the client asked for fast)"
        if client == "fast":
            return "fast", "client asked for fast on a tool request (allowed by the operator)"
        return "exact", "tool-call / JSON / grammar request: held exact"
    if client in REGIMES:
        return client, "client's explicit strata.mode"
    return wanted, f"class {cls}: table"


def parse_policy(value: str | None) -> dict | None:
    """STRATA_REQUEST_POLICY -> {"table", "long_tokens", "guard", "nockpt"} or None (off).  A bad value is off with a printed line (a typo must not enable it)."""
    v = (value or "").strip()
    if v.lower() in ("", "0", "off", "false", "no"):
        return None
    cfg = {"table": dict(DEFAULT_TABLE), "long_tokens": LONG_TOKENS, "guard": GUARD_TOL, "nockpt": False}
    if v.lower() in ("1", "on", "true", "yes"):
        return cfg
    for part in v.split(","):
        k, eq, x = part.strip().partition("=")
        k, x = k.strip().lower(), x.strip().lower()
        try:
            if not eq:
                raise ValueError("no =")
            if k in CLASSES:
                x = "exact" if x == "stock" else x
                if x not in REGIMES:
                    raise ValueError("regime")
                cfg["table"][k] = x
            elif k == "long_tokens":
                cfg["long_tokens"] = max(256, int(x))
            elif k == "guard":
                cfg["guard"] = 0.0 if x in ("off", "0") else min(0.9, max(0.01, float(x)))
            elif k == "nockpt":
                cfg["nockpt"] = x in ("1", "on", "true", "yes")
            else:
                raise ValueError("key")
        except ValueError:
            print(f"[strata] STRATA_REQUEST_POLICY: cannot read {part.strip()!r}: the request policy stays off "
                  f"(class=exact|fast for tool, long, edit, chat; long_tokens=N; guard=0.15|off; nockpt=0|1)", flush=True)
            return None
    return cfg


def parse_drafter(value: str | None) -> dict | None:
    """STRATA_POLICY_DRAFTER -> {"reward", "margin", "explore"} or None (off): `1`, or `reward[,margin[,explore]]`."""
    v = (value or "").strip().lower()
    if v in ("", "0", "off", "false", "no"):
        return None
    cfg = {"reward": "tps", "margin": 0.03, "explore": 8, "minp": None}
    if v in ("1", "on", "true", "yes"):
        return cfg
    parts = [p.strip() for p in v.split(",")]
    try:
        if parts[0] not in ("tps", "accept"):
            raise ValueError("reward")
        cfg["reward"] = parts[0]
        if len(parts) > 1 and parts[1]:
            cfg["margin"] = min(0.5, max(0.0, float(parts[1])))
        if len(parts) > 2 and parts[2]:
            cfg["explore"] = max(2, int(parts[2]))
        if len(parts) > 3 and parts[3]:
            cfg["minp"] = min(1.0, max(0.01, float(parts[3])))     # candidate spec_min_p for the length arm
        if len(parts) > 4:
            raise ValueError("extra")
    except ValueError:
        print(f"[strata] STRATA_POLICY_DRAFTER={value!r}: not 1 or tps|accept[,margin[,explore]]: the drafter policy stays off", flush=True)
        return None
    return cfg


@dataclass
class _Arm:
    ema: float = 0.0
    n: int = 0

    def add(self, x: float) -> None:
        self.ema = x if self.n == 0 else (1 - EMA) * self.ema + EMA * x
        self.n += 1


@dataclass
class DrafterSelector:
    """Per-request drafter choice (mtp | dflash2) per context (size bucket, warm), from the finished requests' reward.  A bandit with a deterministic schedule
    (no random numbers, so a trace replays the same):
      * prior: the MTP from the 16K class up, DFlash2 below (draft_route.hpp prior_df2: MTP +7.7 / +4.3% on the 32K / 64K long decodes, T-1878, thin n);
      * each arm gets `min_n` samples (the prior first, then the other); then the incumbent stays unless the other arm's EMA beats it by `margin` (hysteresis);
      * every `explore` requests of a context the non-incumbent arm is tried once; the period doubles after each exploration that did not change the incumbent
        (to `max_explore`) and resets to `explore` after a change, so a settled context pays little and a drifting one is noticed;
      * reward: `tps` (decode tokens per second of the request: what the owner measures, content-noisy) or `accept` (accepted / offered drafts: ignores the
        drafters' different cost per window, so it is a proxy; a drafter that offers fewer rows can look better).
    HONEST LIMIT: the two arms see DIFFERENT prompts (knob_trial.py states the same), so a margin of 3% is below the content noise; the oracle gain measured for
    the pair is +2.6..2.9% (T-1964) and the dual with a real lookup-12 gave no gain over the plain stack (T-1990).  Treat the selector as a safety net that
    keeps the better drafter per regime, not as a speed source."""
    reward: str = "tps"
    margin: float = 0.03
    explore: int = 8
    max_explore: int = 64
    min_n: int = 2
    arms: tuple = ("dflash2", "mtp")              # (small-prompt prior, large-prompt prior); a length selector uses ("default", "<spec_min_p>")
    prior_bucket: int = 2                         # buckets from this one up start on arms[1]; 99 = always arms[0]
    ctx: dict = field(default_factory=dict)       # (bucket, warm) -> {"arms": {name: _Arm}, "inc": name, "reqs": int, "every": int, "since": int}

    def prior(self, bucket: int) -> str:
        return self.arms[1] if bucket >= self.prior_bucket else self.arms[0]

    def _other(self, inc: str) -> str:
        return self.arms[1] if inc == self.arms[0] else self.arms[0]

    def _c(self, key) -> dict:
        c = self.ctx.get(key)
        if c is None:
            c = {"arms": {a: _Arm() for a in self.arms}, "inc": self.prior(key[0]), "reqs": 0, "every": self.explore, "since": 0}
            self.ctx[key] = c
        return c

    def choose(self, bucket: int, warm: bool) -> tuple[str, str]:
        c = self._c((bucket, bool(warm)))
        inc = c["inc"]
        oth = self._other(inc)
        c["reqs"] += 1
        a_inc, a_oth = c["arms"][inc], c["arms"][oth]
        if a_inc.n < self.min_n:
            return inc, f"first requests of this context: prior {inc}"
        if a_oth.n < self.min_n:
            return oth, f"trying {oth} (n={a_oth.n})"
        c["since"] += 1
        if c["since"] >= c["every"]:
            c["since"] = 0
            c["explored"] = True
            return oth, f"exploring {oth} (every {c['every']})"
        return inc, f"incumbent {inc} ({a_inc.ema:.3g} vs {a_oth.ema:.3g})"

    def feed(self, bucket: int, warm: bool, arm: str, tps: float | None, offered: int | None, accepted: int | None) -> None:
        if arm not in self.arms:
            return
        if self.reward == "accept":
            if not offered or accepted is None or offered <= 0:
                return
            x = accepted / offered
        else:
            if tps is None or tps <= 0:
                return
            x = float(tps)
        c = self._c((bucket, bool(warm)))
        c["arms"][arm].add(x)
        inc = c["inc"]
        oth = self._other(inc)
        a_inc, a_oth = c["arms"][inc], c["arms"][oth]
        if a_inc.n >= self.min_n and a_oth.n >= self.min_n:
            if a_oth.ema > a_inc.ema * (1.0 + self.margin):
                c["inc"], c["since"], c["every"] = oth, 0, self.explore
            elif arm == oth and c.pop("explored", False):
                c["every"] = min(self.max_explore, c["every"] * 2)     # an exploration that did not change the incumbent

    def report(self) -> dict:
        return {f"{k[0]}{'w' if k[1] else 'c'}": {"inc": v["inc"], **{a: (round(x.ema, 3), x.n) for a, x in v["arms"].items()}}
                for k, v in sorted(self.ctx.items())}


@dataclass
class RegretGuard:
    """Per class: fast requests that accept clearly fewer drafts than the class's exact requests (relative drop > tol, each side >= GUARD_MIN_N samples) trip the
    class to exact for `cooloff` requests, then one fast request probes again.  No exact baseline = no trip (nothing to compare with)."""
    tol: float = GUARD_TOL
    cooloff: int = GUARD_COOLOFF
    st: dict = field(default_factory=dict)        # cls -> {"fast": _Arm, "exact": _Arm, "hold": int}

    def _s(self, cls: str) -> dict:
        s = self.st.get(cls)
        if s is None:
            s = {"fast": _Arm(), "exact": _Arm(), "hold": 0}
            self.st[cls] = s
        return s

    def allows_fast(self, cls: str) -> bool:
        if self.tol <= 0:
            return True
        s = self._s(cls)
        if s["hold"] > 0:
            s["hold"] -= 1
            if s["hold"] == 0:
                s["fast"] = _Arm()              # probe afresh after the cool-off
            return False
        return True

    def feed(self, cls: str, regime: str, offered: int | None, accepted: int | None) -> None:
        if self.tol <= 0 or regime not in REGIMES or not offered or accepted is None or offered <= 0:
            return
        s = self._s(cls)
        s[regime].add(accepted / offered)
        if s["fast"].n >= GUARD_MIN_N and s["exact"].n >= GUARD_MIN_N and s["hold"] == 0 \
                and s["fast"].ema < s["exact"].ema * (1.0 - self.tol):
            s["hold"] = self.cooloff


class RequestPolicy:
    def __init__(self, cfg: dict | None, dcfg: dict | None):
        self.cfg, self.dcfg = cfg, dcfg
        self.lock = threading.Lock()
        self.guard = RegretGuard(tol=cfg["guard"]) if cfg else None
        self.drafter = DrafterSelector(reward=dcfg["reward"], margin=dcfg["margin"], explore=dcfg["explore"]) if dcfg else None
        # draft LENGTH: the per-request spec_min_p floor (a lower floor drafts longer) is the engine's per-token length control; one candidate value against
        # the engine default, same bandit.  Not set (no minp in STRATA_POLICY_DRAFTER) = no key sent.
        self.length = DrafterSelector(reward=dcfg["reward"], margin=dcfg["margin"], explore=dcfg["explore"],
                                      arms=("default", repr(dcfg["minp"])), prior_bucket=99) if dcfg and dcfg.get("minp") else None
        self.counts = {c: 0 for c in CLASSES}
        self.fast = 0
        self.guard_held = 0

    def banner(self, engine) -> str:
        takes = request_mode.enabled(engine)
        parts = []
        if self.cfg:
            t = " ".join(f"{c}={self.cfg['table'][c]}" for c in CLASSES)
            parts.append(f"request policy ON (LOSSY where a class is fast): {t}; long_tokens={self.cfg['long_tokens']}; "
                         f"regret guard {'off' if not self.cfg['guard'] else self.cfg['guard']}; nockpt={int(self.cfg['nockpt'])}; "
                         + ("the engine takes the per-request cap key" if takes else
                            "INERT for the cap: the engine did not say ecapreq (start it with STRATA_REQUEST_ECAP=1)"))
        if self.dcfg:
            parts.append(f"drafter policy ON: reward {self.dcfg['reward']}, margin {self.dcfg['margin']}, explore {self.dcfg['explore']} "
                         f"(sends strata_tune.draft; needs --draft auto: a dual start)")
        return "[strata] " + "; ".join(parts)

    def assign(self, req: dict, messages, tools, response_format, engine) -> dict | None:
        """Adds the per-request keys to `req` (request_mode.REQUEST_KEY, strata_tune.draft, strata_checkpoint) and returns the ticket (also under POLICY_KEY)."""
        req.pop(POLICY_KEY, None)
        f = features(req, messages, tools, response_format)
        lt = self.cfg["long_tokens"] if self.cfg else LONG_TOKENS
        cls = classify(f, lt)
        t = {"cls": cls, "regime": None, "arm": None, "bucket": size_bucket(f, lt), "warm": f.turns > 1, "n": 0}
        with self.lock:
            self.counts[cls] += 1
            if self.cfg is not None:
                client = request_mode.mode_of(req)
                regime, why = cap_rule(cls, self.cfg["table"][cls], client)
                if regime == "fast" and not self.guard.allows_fast(cls):
                    regime, why = "exact", f"regret guard: class {cls} fast requests accept fewer drafts than exact ones"
                    self.guard_held += 1
                t["regime"] = regime
                if request_mode.enabled(engine):
                    req[request_mode.REQUEST_KEY] = "off" if regime == "exact" else str(request_mode.fast_cap())
                if regime == "fast":
                    self.fast += 1
                    if self.cfg["nockpt"] and "strata_checkpoint" not in req:
                        req["strata_checkpoint"] = False
            else:
                why = ""
            dwhy = ""
            if self.drafter is not None:
                tune = req.get("strata_tune")
                if not isinstance(tune, dict) or "draft" not in tune:     # a client's own draft= wins
                    arm, dwhy = self.drafter.choose(t["bucket"], t["warm"])
                    t["arm"] = arm
                    req["strata_tune"] = {**(tune if isinstance(tune, dict) else {}), "draft": arm}
            if self.length is not None:
                tune = req.get("strata_tune")
                if not isinstance(tune, dict) or "spec_min_p" not in tune:     # a client's own floor wins
                    larm, lwhy = self.length.choose(t["bucket"], t["warm"])
                    t["larm"] = larm
                    if larm != "default":
                        req["strata_tune"] = {**(tune if isinstance(tune, dict) else {}), "spec_min_p": float(larm)}
                    dwhy += f" len {larm} ({lwhy})"
        req[POLICY_KEY] = t
        print(f"[strata] policy: class={cls} regime={t['regime'] or '-'} draft={t['arm'] or '-'}"
              + (f" ({why})" if why else "") + (f" [{dwhy}]" if dwhy else ""), flush=True)
        return t

    def feed(self, ticket: dict | None, tokens: int | None, tps: float | None, offered: int | None, accepted: int | None, finished: bool) -> None:
        """The finished request's outcome (called once, only for a request that ended normally)."""
        if not isinstance(ticket, dict) or not finished:
            return
        with self.lock:
            if self.guard is not None and ticket.get("regime"):
                self.guard.feed(ticket["cls"], ticket["regime"], offered, accepted)
            if self.drafter is not None and ticket.get("arm") and (tokens or 0) >= 16:
                self.drafter.feed(ticket["bucket"], ticket["warm"], ticket["arm"], tps, offered, accepted)
            if self.length is not None and ticket.get("larm") and (tokens or 0) >= 16:
                self.length.feed(ticket["bucket"], ticket["warm"], ticket["larm"], tps, offered, accepted)

    def report(self) -> dict:
        return {"classes": dict(self.counts), "fast": self.fast, "guard_held": self.guard_held,
                "drafter": self.drafter.report() if self.drafter else None, "length": self.length.report() if self.length else None}


def from_env(environ=None) -> RequestPolicy | None:
    """None unless STRATA_REQUEST_POLICY or STRATA_POLICY_DRAFTER asks for it: then nothing else in the server changes."""
    env = os.environ if environ is None else environ
    cfg = parse_policy(env.get("STRATA_REQUEST_POLICY"))
    dcfg = parse_drafter(env.get("STRATA_POLICY_DRAFTER"))
    return RequestPolicy(cfg, dcfg) if (cfg or dcfg) else None
