"""Tests of tools/pancake/ppl_gate.py on a SYNTHETIC fixture: token-id corpora from a fixed generator and a fake scorer that writes the TSV format of
terminal/tools/force_check.py `score` (position, forced token, log p(forced token), argmax, log p(argmax), ...) with log-probabilities of known value, so the
expected perplexity is exact by construction (exp(-mean logp)).  No engine, no model, no real corpus.  Run: python -m pytest tools/pancake/test_ppl_gate.py"""
import json
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ppl_gate as pg  # noqa: E402

SIZE, BLOCKS = 64, 8      # small blocks for the host test; the defaults (8 x 4096) are asserted separately


def synth_ids(n, seed=1, vocab=1000):
    x, out = seed, []
    for _ in range(n):
        x = (x * 1103515245 + 12345) % 2 ** 31
        out.append(x % vocab)
    return out


def corpora(extra=0):
    return {"english": synth_ids(BLOCKS * SIZE + extra, 1), "french": synth_ids(BLOCKS * SIZE, 2), "code": synth_ids(BLOCKS * SIZE + 5, 3)}


def fake_score(set_obj, tsv, logp_of, drop=()):
    """Writes tsv and tsv.meta.json as force_check.py score --path prompt would: one line per position 0..len-2 of every item (the prompt's own position included),
    logp_of(kind, item index, position) -> log-probability of the forced token.  drop: (item id, count) lines removed from the end of that item."""
    lines, meta = [], []
    for it in set_obj["items"]:
        ids = it["prompt"] + it["cont"]
        n0 = len(lines)
        idx = int(it["id"].rsplit("-", 1)[1])
        keep = len(ids) - 1 - dict(drop).get(it["id"], 0)
        for pos in range(keep):
            lp = logp_of(it["kind"], idx, pos)
            lines.append("\t".join([str(pos), str(ids[pos + 1]), repr(lp), str((ids[pos + 1] + 1) % 1000), repr(lp + 0.5), "0", "0", "0", "1:%r" % lp, "2:%r" % (lp - 1)]))
        meta.append({"id": it["id"], "kind": it["kind"], "first_line": n0, "end_line": len(lines), "prompt_len": len(it["prompt"]), "ids": ids})
    Path(tsv).write_text("\n".join(lines) + "\n")
    Path(str(tsv) + ".meta.json").write_text(json.dumps({"items": meta}))


UNI = {"english": -math.log(7.0), "french": -math.log(13.0), "code": -math.log(2.0)}


def test_defaults_are_8_blocks_of_4096_and_three_corpora():
    assert (pg.BLOCKS, pg.SIZE) == (8, 4096) and pg.CORPORA == ("english", "french", "code")


def test_cut_blocks_consecutive_non_overlapping_and_errors():
    ids = list(range(100))
    b = pg.cut_blocks(ids, 3, 10, offset=5)
    assert b == [list(range(5, 15)), list(range(15, 25)), list(range(25, 35))]
    with pytest.raises(ValueError, match="need 35"):
        pg.cut_blocks(list(range(34)), 3, 10, offset=5)
    with pytest.raises(ValueError, match="outside"):
        pg.cut_blocks([5000] * 40, 3, 10, vocab=1000)


def test_load_ids_formats(tmp_path):
    (tmp_path / "a.json").write_text("[1, 2, 3]")
    (tmp_path / "b.json").write_text('{"ids": [4, 5]}')
    (tmp_path / "c.txt").write_text("6,7, 8\n9")
    assert pg.load_ids(tmp_path / "a.json") == [1, 2, 3] and pg.load_ids(tmp_path / "b.json") == [4, 5] and pg.load_ids(tmp_path / "c.txt") == [6, 7, 8, 9]
    (tmp_path / "d.json").write_text('["x"]')
    with pytest.raises(ValueError):
        pg.load_ids(tmp_path / "d.json")


def test_build_set_is_a_force_check_set_with_manifest_hashes():
    st = pg.build_set(corpora(), BLOCKS, SIZE, vocab=1000)
    assert len(st["items"]) == 24 and {it["kind"] for it in st["items"]} == {"english", "french", "code"}
    it = st["items"][0]
    assert it["id"] == "english-0" and len(it["prompt"]) == 1 and len(it["cont"]) == SIZE - 1
    assert it["prompt"] + it["cont"] == corpora()["english"][:SIZE]
    assert st["ppl"]["code"]["sha1"] == pg.build_set(corpora(), BLOCKS, SIZE, vocab=1000)["ppl"]["code"]["sha1"]          # fixed blocks: the same hashes every time
    assert len(set(st["ppl"]["english"]["sha1"])) == BLOCKS
    # the set is what quality_gate.set_problems accepts (ids below the vocabulary, non-empty prompt and continuation)
    import quality_gate
    assert quality_gate.set_problems(st, vocab=1000) == []


def test_report_exact_ppl_per_corpus_and_per_block(tmp_path):
    st = pg.build_set(corpora(), BLOCKS, SIZE, vocab=1000)
    tsv = tmp_path / "ref.tsv"
    fake_score(st, tsv, lambda kind, i, pos: UNI[kind])
    rows, kinds = pg.read_tsv(tsv)
    rep = pg.ppl_report(rows, kinds, SIZE)
    assert {k: v["ppl"] for k, v in rep.items()} == {"english": pytest.approx(7.0, abs=1e-4), "french": pytest.approx(13.0, abs=1e-4), "code": pytest.approx(2.0, abs=1e-4)}
    assert all(v["state"] == "OK" and v["tokens"] == BLOCKS * (SIZE - 1) and len(v["blocks"]) == BLOCKS for v in rep.values())


def test_report_token_weighted_mixture_and_blocks(tmp_path):
    """Block 0 of english at ln(4), the other 7 at ln(16): the corpus PPL is exp of the mean over ALL tokens = exp((ln4 + 7 ln16)/8) = 4^(1/8) * 16^(7/8)."""
    st = pg.build_set(corpora(), BLOCKS, SIZE, vocab=1000)
    tsv = tmp_path / "m.tsv"
    fake_score(st, tsv, lambda kind, i, pos: -math.log(4.0) if (kind == "english" and i == 0) else -math.log(16.0))
    rows, kinds = pg.read_tsv(tsv)
    rep = pg.ppl_report(rows, kinds, SIZE)
    assert rep["english"]["blocks"][0] == pytest.approx(4.0, abs=1e-3) and rep["english"]["blocks"][1] == pytest.approx(16.0, abs=1e-3)
    assert rep["english"]["ppl"] == pytest.approx(4 ** (1 / 8) * 16 ** (7 / 8), abs=1e-3)
    assert rep["french"]["ppl"] == pytest.approx(16.0, abs=1e-3)


def test_delta_against_reference_and_noise_floor(tmp_path):
    st = pg.build_set(corpora(), BLOCKS, SIZE, vocab=1000)
    ref, cand = tmp_path / "ref.tsv", tmp_path / "cand.tsv"
    fake_score(st, ref, lambda kind, i, pos: UNI[kind])
    fake_score(st, cand, lambda kind, i, pos: UNI[kind] - (math.log(1.02) if kind == "french" else 0.0))     # french 2% worse, the rest the same
    rr = pg.ppl_report(*pg.read_tsv(ref), SIZE)
    rj = tmp_path / "ref.json"
    rj.write_text(json.dumps({"corpora": rr}))
    ref2 = tmp_path / "ref2.json"
    ref2.write_text(json.dumps({"english": 7.0007, "french": 13.0, "code": 2.0}))                        # a second scoring of the reference: the floor
    rep = pg.add_deltas(pg.ppl_report(*pg.read_tsv(cand), SIZE), [pg.load_ref(rj), pg.load_ref(ref2)])
    assert rep["french"]["delta_pct"] == pytest.approx(2.0, abs=0.01) and rep["english"]["delta_pct"] == pytest.approx(0.0, abs=0.01)
    assert rep["english"]["floor_pct"] == pytest.approx(0.01, abs=0.001) and rep["french"]["ref_ppl"] == pytest.approx(13.0, abs=1e-3)
    text = pg.report_text(rep)
    assert "french" in text and "2.0" in text


def test_partial_scoring_is_void_not_a_ppl(tmp_path):
    st = pg.build_set(corpora(), BLOCKS, SIZE, vocab=1000)
    tsv = tmp_path / "p.tsv"
    fake_score(st, tsv, lambda kind, i, pos: UNI[kind], drop=[("code-3", 20)])            # 20 of 63 positions missing in one block
    rep = pg.ppl_report(*pg.read_tsv(tsv), SIZE)
    assert rep["code"]["state"] == "VOID" and rep["code"]["ppl"] is None and "partial scoring" in rep["code"]["problems"][0]
    assert rep["english"]["state"] == "OK"


def test_wrong_token_in_a_line_is_an_error(tmp_path):
    st = pg.build_set(corpora(), BLOCKS, SIZE, vocab=1000)
    tsv = tmp_path / "w.tsv"
    fake_score(st, tsv, lambda kind, i, pos: UNI[kind])
    lines = tsv.read_text().splitlines()
    f = lines[5].split("\t")
    f[1] = str((int(f[1]) + 1) % 1000)
    lines[5] = "\t".join(f)
    tsv.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="scores token"):
        pg.read_tsv(tsv)


def test_positive_or_nan_logprob_is_void(tmp_path):
    st = pg.build_set(corpora(), BLOCKS, SIZE, vocab=1000)
    tsv = tmp_path / "n.tsv"
    fake_score(st, tsv, lambda kind, i, pos: (0.7 if (kind == "french" and i == 2 and pos == 9) else UNI[kind]))
    rep = pg.ppl_report(*pg.read_tsv(tsv), SIZE)
    assert rep["french"]["state"] == "VOID" and "non-finite or positive" in rep["french"]["problems"][0]


def test_cli_set_report_and_plans(tmp_path, capsys):
    d = tmp_path / "corp"
    d.mkdir()
    for k, ids in corpora().items():
        (d / f"{k}.ids").write_text(",".join(map(str, ids)))
    out = tmp_path / "set"
    assert pg.main(["set", "--corpus", f"english={d / 'english.ids'}", "--corpus", f"french={d / 'french.ids'}", "--corpus", f"code={d / 'code.ids'}",
                    "--out", str(out), "--blocks", str(BLOCKS), "--size", str(SIZE), "--vocab", "1000"]) == 0
    st = json.loads((out / "ppl-set.json").read_text())
    assert len(st["items"]) == 24 and "english 8 x 64" in capsys.readouterr().out
    assert pg.main(["set", "--corpus", f"english={d / 'english.ids'}", "--out", str(out), "--size", "4096"]) == 1          # too short for 8 x 4096: an error, not a short set
    tsv = tmp_path / "x.tsv"
    fake_score(st, tsv, lambda kind, i, pos: UNI[kind])
    assert pg.main(["report", str(tsv), "--json", str(tmp_path / "r.json"), "--size", str(SIZE)]) == 0
    assert json.loads((tmp_path / "r.json").read_text())["corpora"]["english"]["ppl"] == pytest.approx(7.0, abs=1e-3)
    cfg = tmp_path / "cfg.json"
    cfg.write_text("{}")
    capsys.readouterr()
    assert pg.main(["score", str(cfg), str(out / "ppl-set.json"), str(tsv)]) == 0
    t = capsys.readouterr().out
    assert "force_check.py" in t and "--path prompt" in t and "plan only" in t


def test_run_plan_scores_the_reference_twice_and_never_starts_without_go(tmp_path, capsys):
    spec = tmp_path / "s.json"
    spec.write_text(json.dumps({"base": "configs/x.json", "arms": {"ref": {}, "hyb": {"env": {"STRATA_PACK_HYBRID": "1"}}}}))
    assert pg.main(["run", str(spec), "--out", str(tmp_path / "o"), "--set", "ppl-set.json"]) == 0
    t = capsys.readouterr().out
    assert t.count("ref (a)") == 1 and t.count("ref (b)") == 1 and "hyb:" in t and "STRATA_PACK_HYBRID=1" in t and "plan only" in t
    assert not (tmp_path / "o").exists()


def test_score_command_is_the_existing_force_check_path():
    c = pg.score_command("cfg.json", "set.json", "o.tsv", ["A=1"])
    assert c[2] == str(pg.FORCE_CHECK) and c[3] == "score" and c[-4:] == ["--path", "prompt", "--env", "A=1"] or "--path" in c
    assert pg.FORCE_CHECK.exists()
