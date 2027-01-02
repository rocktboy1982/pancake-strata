# Ported from Project Maya (https://github.com/mw00/project-maya, a Strata fork) serve/server.py at main 7bf15ac (v1.1.56).
# MIT License - Copyright (c) 2026 Peasant Smith and the Project Maya contributors;
#               Copyright (c) 2026 Niko1221 and the Strata contributors.  The licence text: notices/PROJECT-MAYA-MIT.txt.
"""The server side of the loop guard (serve/loop_guard.py): the prompt-side steps across turns, the prompts for the server's own
continuations, the settings and the counts (LoopGuardService, which `serve.server.Service` inherits), and one request's guard
inside Service._run (GuardedRun).

Off by default: STRATA_LOOP_GUARD=1, "loop_guard": true in the run config, or a request's own "loop_guard": true.  On, an exact
block of tokens repeated back to back is seen as it starts and broken (the repeats not sent yet dropped and a short repetition
penalty; a third loop in the thinking closes it; a loop that comes back in the answer ends it).  Precedence with the older
guards, so one event is handled once:
  - a run of ONE token (#606, repeat_stop_tokens) is left to #606 while that is on: the guard ignores a loop whose
    block is a single id repeated (the detector's shortest period is 8, so it would see it first);
  - loops in the THINKING are left to #728 when "reasoning_loop_recovery" is configured (the default for Qwen4): the guard then
    guards the answer and the tool calls only.
The Hy4-Flash, Inkling-2-Mini, Ling-3.2-Air, NemoChonk and Muse engines are left alone (their tool-call markers are not ones
ToolSafeGuard knows), unless a request asks for the guard itself.  A raw completion (/v1/completions) and a reply held to a grammar
or a token mask have no guard inside the reply."""
from __future__ import annotations

import copy
import json
import os
import sys
import time

from serve import agent_loop, constrain, grammar as grammar_api, loop_behaviour, loop_guard, tool_guard
from serve.frontend import CALL_END
from serve.server_parts.base import CTX_SLACK, HOLD_KEY, KEEPALIVE_S
from serve.server_parts.core import Detokenizer
from serve.server_parts.engines import EngineNonFinite

LOOP_STOP_NOTE = "(The answer was stopped: the model kept repeating itself.)"
_OFF = ("0", "off", "false", "no", "none")
_ON = ("1", "on", "true", "yes")


def loop_guard_setting(cfg: dict | None, env=None) -> bool:
    """The loop guard is OFF unless asked for: STRATA_LOOP_GUARD (or Maya's MAYA_LOOP_GUARD) set to anything but 0 / off / false /
    no, or "loop_guard": true in the run config; the environment, when set, wins over the config."""
    v = (os.environ.get("STRATA_LOOP_GUARD", os.environ.get("MAYA_LOOP_GUARD")) if env is None
         else env.get("STRATA_LOOP_GUARD", env.get("MAYA_LOOP_GUARD")))
    if v is not None and str(v).strip():
        return str(v).strip().lower() not in _OFF
    v = (cfg or {}).get("loop_guard")
    if isinstance(v, str):
        return str(v).strip().lower() not in _OFF and bool(v.strip())
    return v is not None and v is not False and v != 0


def reply_from(sampling: dict | None, prompt_len: int) -> int:
    """Where the reply began in an engine call's prompt: its length, or less when the guard goes on with a reply (the engine's
    pen_from: the penalty's window counts the reply only)."""
    rf = (sampling or {}).get("_reply_from")
    return rf if isinstance(rf, int) and not isinstance(rf, bool) and 0 < rf < prompt_len else prompt_len


class LoopGuardService:
    """Mixed into serve.server.Service: self.tok, self.template, self.engine, self.stop_ids, self.think_end, self.status_lock."""

    #: "auto": the model's end-of-thinking text when it is one token (the guard closes the thinking with it), else None
    _think_end_id: object = "auto"

    def init_loop_guard(self) -> None:
        self.loop_guard = False
        # what it did since the start (/metrics)
        self.agent_loop = agent_loop.Settings()         # serve/agent_loop.py: all off
        self.agent_loop_counts = {"finish_nudges": 0, "oldstring_flagged": 0, "oldstring_notes": 0, "externalized": 0,
                                  "externalized_files": 0, "externalized_chars": 0}
        self.loop_guard_counts = {"detected": 0, "penalised": 0, "thinking_closed": 0, "stopped": 0, "tool_repeats": 0,
                                  "tool_blocked": 0, "collapsed": 0, "kept_going": 0}
        self.loop_behaviour = loop_behaviour.BehaviourSettings()     # STRATA_LOOP_BEHAVIOUR (serve/loop_behaviour.py): off
        self.loop_behaviour_counts = {"edits_without_check": 0, "reads_without_edit": 0, "notes": 0}

    def start_loop_guard(self, cfg: dict) -> None:
        """The server's start: read the setting, and one line on stderr when it is on."""
        self.loop_guard = loop_guard_setting(cfg)
        if self.loop_guard:
            limit = os.environ.get("STRATA_LOOP_GUARD_COLLAPSE_MAX") or loop_guard.COLLAPSE_MAX_CHARS
            print("[strata] STRATA_LOOP_GUARD=1: loop guard on (Project Maya; LOSSY: a reply that repeats a block is cut there and "
                  "goes on with a short repetition penalty, or ends; repeated tool calls get a note and are then blocked; repeated text "
                  f"is left out of prompts up to {limit} characters, STRATA_LOOP_GUARD_COLLAPSE_MAX"
                  + ("; STRATA_PROMPT_MEMO=0: no memo" if os.environ.get("STRATA_PROMPT_MEMO") == "0" else "") + ")",
                  file=sys.stderr, flush=True)
        try:
            b = self.loop_behaviour = loop_behaviour.behaviour_settings(cfg)
        except ValueError as e:
            raise SystemExit(f"[strata] {e}") from None
        if b.mode != "off":
            print(f"[strata] STRATA_LOOP_BEHAVIOUR={b.mode}: agent runs that go nowhere are counted ({b.edits} edits without a build, "
                  f"test or run, {b.reads} reads without an edit)"
                  + ("; LOSSY: a note after the tool result changes the prompt" if b.mode == "note" else ", the prompts stay as they are")
                  + ("" if self.loop_guard else "; only for requests with \"loop_guard\": true: STRATA_LOOP_GUARD is off"),
                  file=sys.stderr, flush=True)

    @property
    def think_end_id(self) -> int | None:
        if self._think_end_id == "auto":
            end = self.tok.encode(self.think_end, parse_special=True) if hasattr(self.tok, "encode") else []
            self._think_end_id = int(end[0]) if len(end) == 1 else None
        return self._think_end_id

    @think_end_id.setter
    def think_end_id(self, v) -> None:
        self._think_end_id = v

    def loop_guard_view(self) -> dict:
        """/metrics' "loop_guard" (the caller holds no lock): nothing while the guard is off and did nothing.  With one of
        the options of serve/agent_loop.py on, also its counts ("agent_loop")."""
        with self.status_lock:
            c, b = dict(self.loop_guard_counts), dict(self.loop_behaviour_counts)
            extra = {"agent_loop": dict(self.agent_loop_counts)} if self.agent_loop.active else {}
        if not (self.loop_guard or any(c.values()) or any(b.values())):
            return extra
        s = self.loop_behaviour
        return {**extra, "loop_guard": dict(c, on=bool(self.loop_guard), **(
            {} if s.mode == "off" else {"behaviour": {"mode": s.mode, "edits": s.edits, "reads": s.reads, **b}}))}

    def loop_guard_rows(self) -> list[tuple]:
        """The /metrics/prometheus rows: none while the guard is off and did nothing."""
        guard = self.loop_guard_view().get("loop_guard")
        if guard is None:
            return []
        rows = [
            ("strata:loop_guard_detected_total", "counter", "Loops the loop guard saw in answers", guard["detected"]),
            ("strata:loop_guard_penalised_total", "counter",
             "Loops broken by dropping the repeats and a short repetition penalty", guard["penalised"]),
            ("strata:loop_guard_thinking_closed_total", "counter", "Loops in the thinking that closed it",
             guard["thinking_closed"]),
            ("strata:loop_guard_stopped_total", "counter", "Answers the loop guard ended (a loop that came back)",
             guard["stopped"]),
            ("strata:loop_guard_tool_repeats_total", "counter",
             "Notes the loop guard added after a tool result the model kept getting", guard["tool_repeats"]),
            ("strata:loop_guard_tool_blocked_total", "counter",
             "Tool calls the loop guard blocked (made again after its notes)", guard["tool_blocked"]),
            ("strata:loop_guard_kept_going_total", "counter",
             "Answers the loop guard kept going in a looping conversation", guard["kept_going"]),
            ("strata:loop_guard_collapsed_total", "counter",
             "Prompts the loop guard left repeated text and tool rounds out of", guard["collapsed"]),
        ]
        b = guard.get("behaviour")
        return rows if b is None else rows + [
            ("strata:loop_guard_edits_without_check_total", "counter",
             "Edit streaks without a build, test or run that reached their threshold (loop guard behaviour counters)",
             b["edits_without_check"]),
            ("strata:loop_guard_reads_without_edit_total", "counter",
             "Read streaks without an edit that reached their threshold (loop guard behaviour counters)", b["reads_without_edit"]),
            ("strata:loop_guard_behaviour_notes_total", "counter",
             "Notes the behaviour counters wrote after a tool result (note mode)", b["notes"]),
        ]

    def _loop_guard_on(self, sampling) -> bool:
        """The loop guard for this request: its own "loop_guard" when it sends one, else the server's."""
        own = (sampling or {}).get("loop_guard")
        if isinstance(own, str):
            own = True if own.strip().lower() in _ON else False if own.strip().lower() in _OFF else None
        if isinstance(own, (bool, int)):
            return bool(own)
        return bool(self.loop_guard) and not any(getattr(self, k, False) for k in ("hy4", "inkling", "ling32", "nemochonk", "muse"))

    def _guard_piece(self):
        """The text of a token for the loop guard's tool-call markers: incremental (a character split across tokens
        whole), and a tokenizer without bytes decodes the token alone (no decode of the whole answer a token)."""
        d = Detokenizer(self.tok)
        return d.push if getattr(d, "inc", None) is not None else (lambda t: self.tok.decode([t]))

    def _loop_noted(self, act, written: int):
        """A loop the guard broke: a line in the server window, and the Monitor's count."""
        print(f"[strata] loop guard: {act.describe()}"
              f"{' (now ' + format(written, ',') + ' tokens)' if act.kind != loop_guard.STOP else ''}", flush=True)
        with self.status_lock:
            c = self.loop_guard_counts
            c["detected"] += 1
            c[{loop_guard.PENALTY: "penalised", loop_guard.CLOSE_THINKING: "thinking_closed",
               loop_guard.STOP: "stopped"}[act.kind]] += 1

    def _tool_repeat(self, messages):
        """The loop guard across turns (loop_guard.tool_repeat): the request's last tool call, made again and again
        with the same arguments and the same result - a user message with loop_guard.tool_note() follows its result
        (inside the result GLM-5.3 ran the call again; as a message of its own it moved on).  Only this prompt changes:
        the client's conversation stays as it sent it (its next request matches the kept one up to that result, so
        only the tail is read again)."""
        rep = loop_guard.tool_repeat(messages)
        if rep is None:
            return messages
        print(f"[strata] loop guard: `{rep.name}` {rep.times} times with the same arguments and result: a note after it",
              flush=True)
        with self.status_lock:
            self.loop_guard_counts["tool_repeats"] += 1
        return messages + [{"role": "user", "content": loop_guard.tool_note(rep)}]

    def _behaviour(self, asked, messages):
        """STRATA_LOOP_BEHAVIOUR (serve/loop_behaviour.py): the request's own messages (`asked`) counted for edits without a
        build/test/run and reads without an edit.  A streak that reached its threshold in the model's last turn is a
        line in the server window and a count in /metrics; in "note" mode also a note after the tool result (none
        when the tool-repeat note is already there: one note at a time).  -> (messages, done["loop_guard"] lines)."""
        cfg = self.loop_behaviour
        if cfg.mode == "off":
            return messages, []
        try:
            b = loop_behaviour.behaviour(asked, cfg.edits, cfg.reads, cfg.tools)
        except Exception as e:                      # (a message shape it does not know: nothing counted)
            print(f"[strata] loop guard: behaviour counters skipped ({type(e).__name__}: {e})", flush=True)
            return messages, []
        if b is None:
            return messages, []
        note = cfg.mode == "note" and bool(b.crossed) and bool(messages) and messages[-1].get("role") == "tool"
        if b.crossed:
            what = "; ".join(f"{b.edits} edits without a build, test or run" if k == loop_behaviour.EDITS_KIND
                             else f"{b.reads} reads and searches without an edit" for k in b.crossed)
            print(f"[strata] loop guard: {what}" + (": a note after it" if note else " (logged only)"), flush=True)
            with self.status_lock:
                c = self.loop_behaviour_counts
                for k in b.crossed:
                    c[k] += 1
                c["notes"] += int(note)
        lines = loop_behaviour.behaviour_lines(b, cfg.edits, cfg.reads, noted=note)
        if note:
            messages = messages + [{"role": "user", "content": loop_behaviour.behaviour_note(b)}]
        return messages, lines

    def _collapse(self, messages):
        """A conversation that carries a loop across turns (loop_guard.collapse): its prompt without what the model
        already wrote - only that prompt changes."""
        c = loop_guard.collapse(messages)
        if c is None:
            return messages
        print(f"[strata] loop guard: the conversation repeats itself - left out of the prompt: {c.paragraphs} pieces "
              f"of the model's own text it had written before, {c.rounds} tool rounds that repeat earlier ones",
              flush=True)
        with self.status_lock:
            self.loop_guard_counts["collapsed"] += 1
        return c.messages

    def _block_suffixes(self, blocked, tools, kwargs):
        """[[name, args, times, ids, thinks], ...]: for each blocked call (loop_guard.tool_blocked) the prompt that
        follows the model's completed tool-call block when the server answers it itself - its turn close, the tool
        result loop_guard.block_result, a user message loop_guard.block_note and the next assistant turn's opening
        (`thinks`: that opening is an open thinking block, which _run starts with loop_guard.block_steer).  None for
        a template with no `</tool_call>` boundary (notes only) or one that does not render a turn as a prefix of the
        next.  (Lists, not a dict: it rides in the request, which stays JSON.)"""
        if self.template is None:
            return None
        out = []
        for key, rep in blocked.items():
            try:
                args = json.loads(key[1])
            except ValueError:
                args = key[1]
            call = {"id": "call_loop_guard", "type": "function", "function": {"name": key[0], "arguments": args}}
            head = [{"role": "user", "content": "."}, {"role": "assistant", "content": "", "tool_calls": [call]}]
            tail = [{"role": "tool", "tool_call_id": "call_loop_guard", "content": loop_guard.block_result(rep)},
                    {"role": "user", "content": loop_guard.block_note(rep)}]
            try:
                p = self.template.render(head, tools=tools, **{**kwargs, "add_generation_prompt": False})
                f = self.template.render(head + tail, tools=tools, **{**kwargs, "add_generation_prompt": True})
            except Exception as e:                  # (a template that wants more than this: notes only)
                print(f"[strata] loop guard: cannot block `{rep.name}` with this template ({e})", flush=True)
                return None
            if kwargs.get("enable_thinking") is False and f.rstrip().endswith("<think>"):
                f = f.rstrip() + "\n\n</think>\n\n"
            if not f.startswith(p) or CALL_END not in p:
                return None
            out.append([key[0], key[1], rep.times,
                        self.tok.encode(p[p.rindex(CALL_END) + len(CALL_END):] + f[len(p):], parse_special=True),
                        f.rstrip().endswith("<think>")])
        return out

    def _keep_suffix(self, tools, kwargs, note=loop_guard.KEEP_NOTE):
        """[ids, thinks]: the prompt that follows the model's own last words when it would end its turn short in a
        conversation that repeats itself (loop_guard.stops_short) - the template's turn end, a user message `note`
        and the next assistant turn's opening (`thinks`: an open thinking block).  None for a template that does not
        render a turn as a prefix of the next."""
        if self.template is None:
            return None
        mark = "⁣keep⁣"                  # (the model's words, wherever the template puts them)
        head = [{"role": "user", "content": "."}, {"role": "assistant", "content": mark}]
        try:
            p = self.template.render(head, tools=tools, **{**kwargs, "add_generation_prompt": False})
            f = self.template.render(head + [{"role": "user", "content": note}], tools=tools,
                                     **{**kwargs, "add_generation_prompt": True})
        except Exception:
            return None
        if kwargs.get("enable_thinking") is False and f.rstrip().endswith("<think>"):
            f = f.rstrip() + "\n\n</think>\n\n"
        if mark not in p or mark not in f:          # (the template keeps the assistant's words in the next turn)
            return None
        tail = f[f.rindex(mark) + len(mark):]
        if not tail:
            return None
        return [self.tok.encode(tail, parse_special=True), f.rstrip().endswith("<think>")]

    def _guarded_messages(self, messages):
        """prepare()'s template messages with the loop guard's prompt-side steps (Maya's prepare): a note after a tool
        result the model keeps getting (_tool_repeat), after a user's bare "continue" the calls that are blocked
        (loop_guard.blocked_note), and a conversation that repeats itself without what the model already wrote
        (_collapse).  -> (messages, blocked, looping, asked): `blocked` the calls this answer may not make again
        (loop_guard.tool_blocked), `looping` the conversation carries a loop (keep going applies), `asked` the
        request's own messages (stops_short's `seen`)."""
        try:
            blocked = loop_guard.tool_blocked(messages)
            looping = bool(blocked) or loop_guard.echoes(messages)
            asked = messages
            noted = self._tool_repeat(messages)
            if blocked and len(noted) == len(messages) and messages and messages[-1].get("role") == "user" \
                    and loop_guard.go_on(messages[-1]):     # "continue": which calls stay blocked, said at once
                noted = messages + [{"role": "user", "content": loop_guard.blocked_note(blocked)}]
            return self._collapse(messages) + noted[len(messages):], blocked, looping, asked
        except Exception as e:                      # (a message shape the guard does not know: the prompt as sent)
            print(f"[strata] loop guard: the conversation could not be read ({type(e).__name__}: {e}); "
                  "the prompt is left as it was", flush=True)
            return messages, {}, False, messages

    def _agent_loop_before(self, messages):
        """serve/agent_loop.py, before the guard: the request's counters from the client's own messages, then the long tool results
        that go to files.  -> (messages, counters or None).  An error here never fails the request."""
        cfg, agent = self.agent_loop, None
        try:
            if cfg.needs_counters:
                agent = agent_loop.counters(messages, self.loop_behaviour.tools)
                if agent is not None and cfg.counters:
                    print("[strata] agent counters: " + json.dumps({k: v for k, v in agent.items() if v}), flush=True)
                if agent is not None and cfg.oldstring != "off" and agent["last_round_old_miss"]:
                    print("[strata] agent loop: the old text of the last edit is in nothing the model read of that file"
                          + (", and the edit failed" if agent["last_round_failed"] else ""), flush=True)
                    with self.status_lock:
                        self.agent_loop_counts["oldstring_flagged"] += agent["last_round_old_miss"]
            if cfg.externalize_tokens:
                ext = agent_loop.externalize(messages, cfg)
                if ext.count:
                    messages = ext.messages
                    with self.status_lock:
                        c = self.agent_loop_counts
                        c["externalized"] += ext.new_files
                        c["externalized_files"] += ext.count
                        c["externalized_chars"] += ext.chars_saved
                    if ext.new_files:
                        print(f"[strata] STRATA_EXTERNALIZE_TOKENS: {ext.new_files} long tool result(s) stored in "
                              f"{cfg.externalize_dir}, {ext.chars_saved:,} characters left out of this prompt", flush=True)
        except Exception as e:                      # noqa: BLE001  (a message shape it does not know: the prompt as sent)
            print(f"[strata] agent-loop helpers skipped ({type(e).__name__}: {e})", flush=True)
        return messages, agent

    def _agent_loop_after(self, messages, agent, tools, kwargs, force, req):
        """serve/agent_loop.py, after the guard's own notes: the note on a failed edit, and in `req` the words that follow an answer
        which would end with code edits nobody checked (GuardedRun.server_turn)."""
        if isinstance(req, dict):
            req.pop("_loop_finish", None)
        if agent is None:
            return messages
        if agent_loop.wants_oldstring_note(agent, self.agent_loop.oldstring) and messages[-1].get("role") in ("tool", "user"):
            with self.status_lock:
                self.agent_loop_counts["oldstring_notes"] += 1
            messages = messages + [{"role": "user", "content": agent_loop.oldstring_note(agent)}]
        if (self.agent_loop.finish_nudge and agent["ends_unchecked"] and isinstance(req, dict) and tools and not force
                and self._loop_guard_on(req)):
            fin = self._keep_suffix(tools, kwargs, note=agent_loop.FINISH_NOTE)
            if fin is not None:
                req["_loop_finish"] = fin
        return messages

    def _guard_prompt(self, messages, tools, kwargs, force, req):
        """_prepare()'s messages with the guard's steps across turns, and in `req` (also the sampling dict _run reads) what the
        reply needs of them: the prompts that answer a blocked call, and the one that keeps a looping conversation going."""
        messages, blocked, looping, asked = self._guarded_messages(messages)
        messages, lines = self._behaviour(asked, messages)
        if isinstance(req, dict):
            for key in ("_loop_blocked", "_loop_keep", "_loop_behaviour"):
                req.pop(key, None)
            if lines:
                req["_loop_behaviour"] = lines          # (the answer's done["loop_guard"])
            if tools and not force:
                if blocked:
                    req["_loop_blocked"] = self._block_suffixes(blocked, tools, kwargs)
                if looping:
                    keep = self._keep_suffix(tools, kwargs)
                    if keep is not None:
                        req["_loop_keep"] = keep + [sorted(loop_guard.said_before(asked))]
        return messages


def guarded_run(svc, sampling, reasoning, raw_ids: list[int], reply_from: int):
    """The reply's GuardedRun, or None: the guard is off for it, or a grammar or a token mask holds the reply (its state follows
    every id the engine writes, so none may be dropped; the mask of STRATA_TOOL_MASK_ARGS can go back: sync)."""
    mask = (sampling or {}).get(constrain.KEY)
    if not svc._loop_guard_on(sampling) or (sampling or {}).get(grammar_api.REQUEST_KEY) is not None or (
            mask is not None and not isinstance(mask, constrain.ToolConstraint)):
        return None
    return GuardedRun(svc, sampling, reasoning, raw_ids, reply_from)


class GuardedRun:
    """One reply's loop guard inside Service._run: stream() stands between the engine and _run (which reads tokens as ever, only
    later by the tail held back), hold_back() keeps a call that may be blocked, server_turn() is asked when the model ends its turn."""

    def __init__(self, svc, sampling, reasoning, raw_ids: list[int], reply_from: int):
        self.svc, self.reasoning = svc, reasoning       # reasoning(): _run's parser is in the thinking now
        self.raw_ids, self.reply_from = raw_ids, reply_from   # the ids _run has read; the prompt's length, where the reply begins
        self.guard = loop_guard.ToolSafeGuard(svc.think_end_id, reasoning(), piece=svc._guard_piece())
        self.checked = 0                                # the ids of raw_ids the detector has seen
        self.stopped = False                            # the guard ended the reply (a loop that came back in the answer)
        # across turns (_guard_prompt put them in the request): the calls this reply may not make again - while there are any, its
        # calls are held back until it ends, and one that ends it alone never goes out: the server answers it in the prompt and the
        # model goes on - and, in a conversation that repeats itself, a reply that would end the turn with nothing new goes on
        self.blocked = {(b[0], b[1]): b for b in ((sampling or {}).get("_loop_blocked") or [])}
        self.keep = (sampling or {}).get("_loop_keep")
        self.finish = (sampling or {}).get("_loop_finish")      # STRATA_TEST_BEFORE_DONE: once per answer
        self.seen_before = set(self.keep[2]) if self.keep else set()
        self.said, self.pending, self.tries = [], [], {}
        self.kept_n, self.called, self.server_words = 0, False, 0
        self.behaviour = (sampling or {}).get("_loop_behaviour") or []

    def lines(self) -> list[str]:
        """The answer's done["loop_guard"]: what the guard did in it, and the behaviour counters' lines."""
        return self.guard.summary() + list(self.behaviour)

    def _defers(self, act, ids: list[int]) -> bool:
        """One event is handled once: a run of one id is #606's while that is on, a loop in the thinking #728's while that is
        configured.  Then the guard forgets it (its counts and events as if unseen)."""
        svc, guard = self.svc, self.guard
        thinking_loop = act.where == "thinking" or (guard.think_end is None and act.where == "answer" and self.reasoning())
        mine = not (thinking_loop and svc.reasoning_loop_recovery)
        if mine and svc.repeat_stop_tokens:
            mine = len(set(ids[-act.period:])) > 1
        if mine:
            return False
        guard.events.pop()
        if act.where in guard.hits:
            guard.hits[act.where] -= 1
        return True

    def stream(self, prompt, left, sampling, cancel, embeddings, segments: list, pass_n: int):
        """engine.generate(prompt, left, ...) with the guard: every id the engine writes goes through it, _run gets what lies before
        the short tail that could still be a loop's repeats (at most loop_guard.HOLD_MAX ids).  At a loop the repeats not given yet are
        dropped (after a third one in the thinking its own end token closes it), and the engine goes on here from what is kept - each
        further engine call's figures go into `segments`, the last one's are _run's to read as for a plain pass."""
        svc, guard = self.svc, self.guard
        extra = {"embeddings": embeddings} if embeddings else {}
        if self.server_words:                           # the prompt holds the server's own words too: the context caps the reply
            left = max(1, min(left, svc.engine.max_context - CTX_SLACK - len(prompt)))
        if self.checked != len(self.raw_ids):           # _run wrote ids of its own (a wrap-up), or left some of the last pass unread
            guard.restart(self.raw_ids, self.reasoning())
        self.checked = -1                               # (until this pass ends here: _run may leave it at any id)
        out, held, start, added = [], [], len(self.raw_ids), None
        mask = (sampling or {}).get(constrain.KEY)
        follow = mask.sync if isinstance(mask, constrain.ToolConstraint) else lambda *_: None    # (the mask follows what is kept)
        mark = len(mask.fed) if isinstance(mask, constrain.ToolConstraint) else 0
        try:
            yield from self._stream(prompt, left, sampling, cancel, segments, pass_n, extra, out, held, start, added, lambda: follow(mark, out + held))
        finally:
            follow(mark, out)

    def _stream(self, prompt, left, sampling, cancel, segments, pass_n, extra, out, held, start, added, kept):
        svc, guard = self.svc, self.guard
        while True:
            smp, n_call = guard.sampling(sampling, start + len(out), left - len(out))
            if smp is not sampling:                     # the short penalty: its window counts from the reply's start
                smp = {**smp, "_reply_from": self.reply_from}
            if out and HOLD_KEY in (smp or {}):         # the thinking budget's hold counts from this call
                smp = {k: v for k, v in smp.items() if k != HOLD_KEY}
                if guard.in_think:
                    smp[HOLD_KEY] = (max(1, sampling[HOLD_KEY][0] - len(out)), sampling[HOLD_KEY][1])
            smp = tool_guard.carry(smp, out)            # (STRATA_TOOL_GUARD: where this call stands in the reply)
            before, act, wrote, last_out = getattr(svc.engine, "last", None), None, 0, time.perf_counter()
            gen = svc.engine.generate(prompt + out, n_call, smp, cancel, **extra)
            try:
                for t in gen:
                    if t is None:
                        last_out = time.perf_counter()
                        yield None
                        continue
                    wrote += 1
                    if t in svc.stop_ids:
                        yield from self._give(held, out)
                        self.checked = len(self.raw_ids) + 1
                        yield t
                        return
                    held.append(t)
                    act = guard.push(t, start + len(out) + len(held))
                    if act is not None and self._defers(act, self.raw_ids[-act.period:] + held):
                        act = None
                    if act is not None:
                        break                           # (gen.close(): STOP and drain)
                    if len(held) > guard.hold:
                        ready = held[:len(held) - guard.hold]
                        del held[:len(ready)]
                        yield from self._give(ready, out)
                        last_out = time.perf_counter()
                    elif time.perf_counter() - last_out >= KEEPALIVE_S:
                        last_out = time.perf_counter()
                        yield None
            except EngineNonFinite:
                yield from self._give(held, out)
                raise
            finally:
                gen.close()
                if added is not None and getattr(svc.engine, "last", None) is before:
                    segments.remove(added)              # (this call left no figures: _run appends the last call's itself)
            if cancel.is_set():
                return
            if act is not None:
                if act.drop and held:
                    del held[-min(act.drop, len(held)):]
                if act.kind == loop_guard.CLOSE_THINKING and guard.think_end is not None:
                    held.append(guard.think_end)
                guard.resume(self.raw_ids + held, act)
                kept()
                svc._loop_noted(act, start + len(out) + len(held))
            yield from self._give(held, out)
            self.checked = len(self.raw_ids)
            if act is not None and act.kind == loop_guard.STOP:
                self.stopped = True
                return
            if len(out) >= left or (act is None and (n_call >= left - (len(out) - wrote) or wrote < n_call)):
                return                                  # the reply's room, or the engine ended the call itself (a stop, a hold)
            last = getattr(svc.engine, "last", None)
            if last is not None and last is not before:
                added = dict(last, pass_n=pass_n)
                segments.append(added)
            else:
                added = None

    @staticmethod
    def _give(ids: list[int], out: list[int]):
        while ids:
            t = ids.pop(0)
            out.append(t)
            yield t

    def hold_back(self, evs: list) -> list:
        """The events that go out now: while a call is blocked, the first call and all after it wait for the reply's end."""
        out = []
        for ev in evs:
            if ev.kind == "content":
                self.said.append(ev.text or "")
            elif ev.kind == "tool_call":
                self.called = True
            if self.blocked and (self.pending or ev.kind.startswith("tool")):
                self.pending.append(ev)
            else:
                out.append(ev)
        return out

    def release(self) -> list:
        """The reply's end: what was held back goes out."""
        evs, self.pending, self.blocked = self.pending, [], {}
        return evs

    def server_turn(self, parser, answered: bool, hold, sampling, room: int):
        """At the model's end of turn: (ids, thinks, sampling, rest) of the server's own continuation, or None (the turn ends).  A blocked
        call alone in what was held back is answered by the server (block_result, block_note, the next thinking steered away from it);
        a reply with nothing new in a looping conversation is told to keep going.  `room`: the context left after the reply.  `rest`:
        what the parser still held of a reply that goes on."""
        svc = self.svc
        if self.stopped or not (self.blocked or self.keep or self.finish):
            return None
        try:                                            # what the parser still holds (a call waits for its turn's end)
            peek = copy.deepcopy(parser).finish("stop")
        except Exception:                               # noqa: BLE001
            peek = []
        whole, key = self.pending + peek, None
        calls = [e for e in whole if e.kind == "tool_call"]
        if self.blocked and len(calls) == 1 and calls[0].call is not None and not any(
                e.kind == "content" and (e.text or "").strip() for e in whole):
            key = (calls[0].call.name, loop_guard.args_key(calls[0].call.arguments))
            key = key if key in self.blocked else None
        text = "".join(self.said) + "".join(e.text or "" for e in peek if e.kind == "content")
        made_call = self.called or any(e.kind == "tool_call" for e in peek)
        if key is None:
            if not self.keep or made_call or self.kept_n >= loop_guard.KEEP_MAX or (
                    answered and not loop_guard.stops_short(text, self.seen_before)):
                return None if made_call or not self.finish else self._finish_turn(answered, sampling, room, peek)
            ids, thinks = list(self.keep[0]), bool(self.keep[1])
            if answered and thinks and svc.think_end_id is not None:
                ids, thinks = ids + [svc.think_end_id], False
            tries, steer = self.kept_n + 1, loop_guard.keep_steer(self.kept_n + 1)
        else:
            _, args, times, ids, thinks = self.blocked[key]
            rep = loop_guard.ToolRepeat(key[0], times)
            tries = self.tries.get(key, 0) + 1
            steer = loop_guard.block_steer(rep, args, tries)
        ids = list(ids) + (svc.tok.encode(steer) if thinks else [])
        if room - len(ids) <= 1:
            return None
        if key is None:
            self.kept_n = tries
            print(f"[strata] loop guard: the model would end its turn with nothing ({' '.join(text.split())[:80]!r}): "
                  f"kept going ({tries}. time in this answer)", flush=True)
        else:
            self.tries[key] = tries
            self.pending, self.called = [], False       # the call never goes out: the markup hold forgets it too
            gone = {e.call.id for e in whole if e.kind in ("tool_start", "tool_call") and e.call is not None}
            hold.started -= gone
            hold.finished -= gone
            hold.calls = bool(hold.started or hold.finished)
            print(f"[strata] loop guard: `{rep.name}` again after {loop_guard.TOOL_NUDGES} notes ({rep.times} runs, the same "
                  f"result): blocked ({tries}. time in this answer), not run - a note, the thinking steered away and on", flush=True)
        with svc.status_lock:
            svc.loop_guard_counts["kept_going" if key is None else "tool_blocked"] += 1
        self.server_words += len(ids)
        self.said.clear()
        self.checked = -1                               # (a new turn: the detector starts again)
        return ids, bool(thinks), loop_guard.block_sampling(sampling, tries), (peek if key is None else [])

    def _finish_turn(self, answered: bool, sampling, room: int, peek: list):
        """STRATA_TEST_BEFORE_DONE: the model would end its turn after code edits with no build, test or run since - once per
        answer it is told to check (agent_loop.FINISH_NOTE) and goes on.  Returns what server_turn returns."""
        svc, (ids, thinks) = self.svc, self.finish
        if answered and thinks and svc.think_end_id is not None:
            ids, thinks = list(ids) + [svc.think_end_id], False
        ids = list(ids) + (svc.tok.encode(agent_loop.FINISH_STEER + " ") if thinks else [])
        if room - len(ids) <= 1:
            return None
        self.finish = None
        print("[strata] agent loop: the model would end its turn after code edits with no build, test or run since: told once to "
              "check (STRATA_TEST_BEFORE_DONE)", flush=True)
        with svc.status_lock:
            svc.agent_loop_counts["finish_nudges"] += 1
        self.server_words += len(ids)
        self.said.clear()
        self.checked = -1                               # (a new turn: the detector starts again)
        return ids, bool(thinks), sampling, peek
