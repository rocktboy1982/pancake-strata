#!/usr/bin/env python3
"""accept_model.py - OFFLINE acceptance of a lower-bit pack as DRAFTER for a higher-quality pack, and the speedup model (branch dm-quant, 2026-12-03).

Stage idea (design (d)): no second model in memory.  Two engine runs, one after the other:
  1. the TARGET pack (IQ3_S) writes greedy continuations of the 48 set-v2 prompts (quality_gate.py --fill / force_check.py gen);
  2. the same text is teacher-forced through the TARGET (ref scoring) and through the DRAFT pack (Q2_0): force_check.py score -> TSV per arm
     (columns: pos, forced token, logp(forced), argmax, logp(argmax), hit, ..., top-2 as id:logp).
Why teacher forcing IS the greedy speculative-decoding acceptance process: a draft token at depth j is conditioned on the target's prefix PLUS the
draft's own earlier draft tokens; those equal the target's tokens exactly as long as every earlier draft token was accepted, and verification stops at
the first mismatch.  So for a round that starts at position i the accepted run length is L_i = number of consecutive positions i, i+1, ... where the DRAFT's
argmax equals the target's greedy token, truncated at k.  The TSV of the draft arm gives exactly that mismatch sequence (an arm's argmax at pos is its
prediction for token pos+1).  Two agreement definitions are computed: (A) draft argmax == forced token (the target's greedy text); (B) draft argmax ==
the TARGET's own argmax at the same position (reference TSV): B is what verification compares; A differs from B only where the target's scoring
disagrees with its own writing (1.27% for IQ3_S, T-qgiq3s: the noise of the harness).

Outputs per k = 1..8 (k = drafts per round):
  * run-length distribution P(L = j) and the mean accepted run E[min(L, k)] under REPLAY (the exact process on the real sequences: after a round that
    accepted a tokens the next round starts a+1 positions later, the +1 being the target's own token from the verify row) and under the i.i.d. model
    with the measured per-token agreement alpha: (1 - alpha^k)/(1 - alpha) ... (reported as a check, not as the number)
  * tokens emitted per round = E[min(L,k)] + 1.
Speedup model (parameters are INPUTS, never measured here):
  round time  T(k) = k * t_d + t_v(k + 1) + t_o           t_d  one draft step of the draft pack (serial, the draft pack is a full model pass)
                                                           t_v(M)  verify window of M rows on the target = t_t * (1 + g * (M - 1))   (t_t = single-row target step,
                                                           g = marginal cost of one more row as a fraction of t_t: MoE expert union + launch; UNMEASURED on IQ3_S)
                                                           t_o  fixed per-round overhead (plan/stage/commit; 0 by default)
  rate(k) = (E[min(L,k)] + 1) / T(k);   speedup vs plain target decoding = rate(k) * t_t;  vs the existing MTP drafting = rate(k) / rate_mtp.
  Defaults come from measured rates: Q2_0 decode 127-132 tok/s short (q20base, 2026-12-03, WITH MTP drafting on), IQ3_S 82-110.  Because both rates already include
  MTP windows (~2.65-2.8 tokens per window, T-2008 / T-1777) the single-row steps t_t and t_d are NOT known; --td / --tt sweeps say what they must be.
usage
  accept_model.py analyze --ref REF.tsv --cand CAND.tsv [--ref2 REF-b.tsv] [--kmax 8] [--json OUT] [--td 8,10,15] [--tt 10.5,12] [--g 0.05,0.15,0.3] [--mtp-rate 100]
  accept_model.py model --alpha 0.9 ...      (closed form only, no TSV)
"""
import argparse
import json
import math
import os
import sys


def load_tsv(path):
    """-> {request id: [(pos, forced, lp_forced, argmax), ...]} over the continuation positions (the rows force_check.load_arm keeps)."""
    meta = json.load(open(path + ".meta.json"))
    lines = open(path).read().splitlines()
    out = {}
    for it in meta["items"]:
        ids, P = it["ids"], it["prompt_len"]
        rows = []
        for ln in lines[it["first_line"]:it["end_line"]]:
            f = ln.split("\t")
            pos, tgt = int(f[0]), int(f[1])
            if pos < P - 1 or pos + 1 >= len(ids):
                continue
            rows.append((pos, tgt, float(f[2]), int(f[3])))
        out[it["id"]] = rows
    return out


def agreement(ref, cand, definition="A"):
    """-> {request id: [bool agree per position, in position order]} for the positions both arms scored.
    A: cand argmax == forced token.  B: cand argmax == ref argmax."""
    out = {}
    for rid, crow in cand.items():
        rrow = {p: (t, a) for p, t, _, a in ref.get(rid, [])}
        seq, last = [], None
        for pos, tgt, _, am in sorted(crow):
            if pos not in rrow:
                continue
            if last is not None and pos != last + 1:      # a gap: the sequence is cut there
                out.setdefault(rid, []).append(None)
            last = pos
            seq.append(am == (tgt if definition == "A" else rrow[pos][1]))
            out.setdefault(rid, []).append(seq[-1])
    return out


def runs_from(seq, k):
    """replay of the speculative process on one agreement sequence (None = a gap, restart).  -> list of accepted run lengths, one per round."""
    res, i, n = [], 0, len(seq)
    while i < n:
        if seq[i] is None:
            i += 1
            continue
        a = 0
        while a < k and i + a < n and seq[i + a] is True:
            a += 1
        res.append(a)
        i += a + 1          # the accepted tokens + the target's own token of the verify row
    return res


def run_length_dist(seqs, kmax=8):
    """P(L = j) for the UNTRUNCATED agreement run starting at every position (not the replay): j = 0 .. kmax, the last bin is >= kmax."""
    cnt = [0] * (kmax + 1)
    tot = 0
    for seq in seqs:
        n = len(seq)
        run = [0] * (n + 1)
        for i in range(n - 1, -1, -1):
            run[i] = 0 if seq[i] is not True else run[i + 1] + 1
        for i in range(n):
            if seq[i] is None:
                continue
            cnt[min(run[i], kmax)] += 1
            tot += 1
    return [c / tot for c in cnt] if tot else cnt


def replay_stats(seqs, k):
    rs = [a for s in seqs for a in runs_from(s, k)]
    return (sum(rs) / len(rs) if rs else 0.0), len(rs)


def iid_mean_accept(alpha, k):
    """E[min(L, k)] for i.i.d. agreement probability alpha: sum_{j=1..k} alpha^j."""
    return sum(alpha ** j for j in range(1, k + 1))


def round_time(k, td, tt, g, to=0.0):
    return k * td + tt * (1.0 + g * k) + to          # M = k + 1 rows: tt * (1 + g * (M - 1))


def speedup(e_acc, k, td, tt, g, to=0.0):
    """-> (tokens per ms, speedup over plain target decoding of 1 token per tt)"""
    t = round_time(k, td, tt, g, to)
    rate = (e_acc + 1.0) / t
    return rate, rate * tt


def break_even_alpha(k, td, tt, g, to=0.0):
    """smallest i.i.d. alpha at which the self-draft round is not slower than plain decoding (speedup 1), or None when even alpha = 1 does not reach it"""
    lo, hi = 0.0, 1.0
    if speedup(iid_mean_accept(1.0, k), k, td, tt, g, to)[1] < 1.0:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if speedup(iid_mean_accept(mid, k), k, td, tt, g, to)[1] >= 1.0:
            hi = mid
        else:
            lo = mid
    return hi


def floats(s):
    return [float(x) for x in s.split(",") if x]


def table(e_by_k, tds, tts, gs, mtp_rate, kmax, to=0.0):
    rows = []
    for tt in tts:
        for td in tds:
            for g in gs:
                best = None
                for k in range(1, kmax + 1):
                    rate, sp = speedup(e_by_k[k], k, td, tt, g, to)
                    if best is None or sp > best[2]:
                        best = (k, rate, sp)
                row = dict(tt_ms=tt, td_ms=td, g=g, best_k=best[0], tok_per_s=round(best[1] * 1000, 1), speedup_vs_plain=round(best[2], 3))
                if mtp_rate:
                    row["vs_mtp"] = round(best[1] * 1000 / mtp_rate, 3)
                rows.append(row)
    return rows


def cmd_analyze(a):
    ref, cand = load_tsv(a.ref), load_tsv(a.cand)
    res = {"ref": a.ref, "cand": a.cand}
    for d in ("A", "B"):
        seqs = [s for s in agreement(ref, cand, d).values() if s]
        flat = [x for s in seqs for x in s if x is not None]
        alpha = sum(flat) / len(flat) if flat else 0.0
        dist = run_length_dist(seqs, a.kmax)
        e_by_k = {k: replay_stats(seqs, k)[0] for k in range(1, a.kmax + 1)}
        res[d] = dict(positions=len(flat), alpha=round(alpha, 5), run_length_dist=[round(x, 5) for x in dist],
                      replay_mean_accept={k: round(v, 4) for k, v in e_by_k.items()},
                      iid_mean_accept={k: round(iid_mean_accept(alpha, k), 4) for k in range(1, a.kmax + 1)},
                      tokens_per_round={k: round(v + 1, 4) for k, v in e_by_k.items()})
        res[d]["speedup_table"] = table(e_by_k, floats(a.td), floats(a.tt), floats(a.g), a.mtp_rate, a.kmax, a.to)
    if a.ref2:
        r2 = load_tsv(a.ref2)
        seqs = [s for s in agreement(ref, r2, "B").values() if s]
        flat = [x for s in seqs for x in s if x is not None]
        res["noise_ref_vs_ref2_B"] = round(sum(flat) / len(flat), 5) if flat else None
    print(json.dumps({k: v for k, v in res.items() if k not in ("A", "B")}, indent=1))
    for d in ("A", "B"):
        r = res[d]
        print("definition %s: %d positions, per-token agreement alpha %.4f" % (d, r["positions"], r["alpha"]))
        print("  P(run=j), j=0..%d(>=): %s" % (a.kmax, " ".join("%.3f" % x for x in r["run_length_dist"])))
        print("  k : replay E[accepted] (tokens/round) | iid check")
        for k in range(1, a.kmax + 1):
            print("  %d : %.3f (%.3f) | %.3f" % (k, r["replay_mean_accept"][k], r["tokens_per_round"][k], r["iid_mean_accept"][k]))
        print("  speedup model (td = draft step ms, tt = target step ms, g = marginal row cost; best k per row; INPUTS UNMEASURED):")
        for row in r["speedup_table"]:
            print("   " + json.dumps(row))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    print("ACCEPT_MODEL_DONE")
    return 0


def cmd_model(a):
    e_by_k = {k: iid_mean_accept(a.alpha, k) for k in range(1, a.kmax + 1)}
    for row in table(e_by_k, floats(a.td), floats(a.tt), floats(a.g), a.mtp_rate, a.kmax, a.to):
        be = break_even_alpha(row["best_k"], row["td_ms"], row["tt_ms"], row["g"], a.to)
        print(json.dumps(dict(row, break_even_alpha=None if be is None else round(be, 3))))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("analyze", "model"):
        p = sub.add_parser(name)
        p.add_argument("--kmax", type=int, default=8)
        p.add_argument("--td", default="7.7,10,15")
        p.add_argument("--tt", default="10.5,12")
        p.add_argument("--g", default="0.05,0.15,0.3")
        p.add_argument("--to", type=float, default=0.0)
        p.add_argument("--mtp-rate", type=float, default=0.0, help="tok/s of the existing MTP drafting on the target pack, for the vs_mtp column")
        if name == "analyze":
            p.add_argument("--ref", required=True)
            p.add_argument("--cand", required=True)
            p.add_argument("--ref2")
            p.add_argument("--json")
        else:
            p.add_argument("--alpha", type=float, required=True)
    a = ap.parse_args(argv)
    return cmd_analyze(a) if a.cmd == "analyze" else cmd_model(a)


if __name__ == "__main__":
    sys.exit(main())
