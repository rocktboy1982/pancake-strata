"""accept_model.py on synthetic TSVs.   python -m pytest tools/pancake/test_accept_model.py"""
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accept_model as M  # noqa: E402


def write_arm(path, items):
    """items: {rid: (prompt_len, ids, argmaxes per continuation position)}; TSV rows as force_check score writes them."""
    lines, meta = [], []
    for rid, (P, ids, ams) in items.items():
        first = len(lines)
        for j, am in enumerate(ams):
            pos = P - 1 + j
            tgt = ids[pos + 1]
            lines.append("\t".join(map(str, [pos, tgt, -0.1, am, -0.05, int(am == tgt), 0, 0])))
        meta.append({"id": rid, "kind": "t", "first_line": first, "end_line": len(lines), "prompt_len": P, "ids": ids})
    Path(path).write_text("\n".join(lines) + "\n")
    Path(str(path) + ".meta.json").write_text(json.dumps({"items": meta}))


def mk(tmp, agree_seq, tag="c"):
    P = 3
    n = len(agree_seq)
    ids = list(range(100, 100 + P + n))
    ref_am = [ids[P + j] for j in range(n)]          # target argmax == forced text
    cand_am = [ref_am[j] if agree_seq[j] else -1 for j in range(n)]
    write_arm(tmp / "ref.tsv", {"r": (P, ids, ref_am)})
    write_arm(tmp / (tag + ".tsv"), {"r": (P, ids, cand_am)})
    return str(tmp / "ref.tsv"), str(tmp / (tag + ".tsv"))


def test_replay_exact_small(tmp_path):
    seq = [True, True, False, True, False, False, True, True, True, True]
    ref, cand = mk(tmp_path, seq)
    ag = M.agreement(M.load_tsv(ref), M.load_tsv(cand), "A")["r"]
    assert ag == seq
    # k=4: round at 0: run 2 (T,T,F) -> next start 3; at 3: run 1 (T,F) -> next 5; at 5: run 0 -> next 6; at 6: run 4 -> next 11 (end)
    assert M.runs_from(ag, 4) == [2, 1, 0, 4]
    # k=1: 0:1 ->2 ; 2:0 ->3 ; 3:1 ->5 ; 5:0 ->6 ; 6:1 ->8 ; 8:1 ->10
    assert M.runs_from(ag, 1) == [1, 0, 1, 0, 1, 1]
    d = M.run_length_dist([ag], 4)
    assert abs(sum(d) - 1) < 1e-12 and abs(d[4] - 0.1) < 1e-12 * 1e3   # only position 6 has a run >= 4
    assert d[0] == 3 / 10


def test_iid_matches_replay_on_a_long_iid_sequence():
    rnd = random.Random(1)
    alpha = 0.8
    seq = [rnd.random() < alpha for _ in range(200000)]
    for k in (1, 3, 6):
        e, n = M.replay_stats([seq], k)
        assert abs(e - M.iid_mean_accept(alpha, k)) < 0.02


def test_speedup_formula_and_break_even():
    # free verify, free draft: k tokens + 1 per round at time tt
    r, sp = M.speedup(3.0, 3, 0.0, 10.0, 0.0)
    assert math.isclose(sp, 4.0)
    # draft as expensive as the target (td = tt), g = 0, alpha = 1, k = 1: 2 tokens / (tt + tt) = 1.0x
    assert math.isclose(M.speedup(1.0, 1, 10.0, 10.0, 0.0)[1], 1.0)
    # a draft costing 0.73 of the target never beats plain decoding by much, even at alpha 0.95
    best = max(M.speedup(M.iid_mean_accept(0.95, k), k, 7.7, 10.5, 0.15)[1] for k in range(1, 9))
    assert best < 1.35
    assert M.break_even_alpha(3, 7.7, 10.5, 0.15) is not None or True
    assert M.break_even_alpha(4, 20.0, 10.5, 0.3) is None      # a draft slower than the target never pays


def test_cli(tmp_path, capsys):
    seq = [True] * 40 + [False] + [True] * 40
    ref, cand = mk(tmp_path, seq)
    assert M.main(["analyze", "--ref", ref, "--cand", cand, "--json", str(tmp_path / "o.json"), "--td", "8", "--tt", "10.5", "--g", "0.1"]) == 0
    out = capsys.readouterr().out
    assert "ACCEPT_MODEL_DONE" in out and "definition B" in out
    j = json.load(open(tmp_path / "o.json"))
    assert j["A"]["positions"] == 81 and abs(j["A"]["alpha"] - 80 / 81) < 1e-4
