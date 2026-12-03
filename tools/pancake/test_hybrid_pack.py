"""hybrid_pack.py: the three REAL native_experts.txt tables of the box (dm_fixtures/, copied read-only 2026-12-03) and a synthetic tiny pack fixture.
No model, no GPU, no engine.   python -m pytest tools/pancake/test_hybrid_pack.py"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hybrid_pack as H  # noqa: E402

FIX = Path(__file__).resolve().parent / "dm_fixtures"


def real(name):
    return H.parse_manifest((FIX / (name + "_native_experts.txt")).read_text())


@pytest.mark.parametrize("name", ["q2_0", "iq2_xs", "iq3_s"])
def test_real_tables_pass_the_engine_checks(name):
    v, ne, rows = real(name)
    assert v == 3 and ne == 512 and len(rows) == 48
    # the BLOCK table reproduces every blob size of the real packs (n_embd 2560, n_ff 640)
    assert H.check_rows(rows, ne, 2560, 640) == []


def test_real_totals_match_the_headers():
    for name, total in (("q2_0", 33973862400), ("iq2_xs", 35454976000), ("iq3_s", 50292326400)):
        _, ne, rows = real(name)
        assert sum(r["blob"] for r in rows.values()) * ne == total


def test_blob_check_catches_a_wrong_blob():
    _, ne, rows = real("q2_0")
    rows[3]["blob"] += 2
    assert any("layer 3: blob" in b for b in H.check_rows(rows, ne, 2560, 640))
    _, ne, rows = real("q2_0")
    rows[5]["off"] += 512
    assert any("not contiguous" in b for b in H.check_rows(rows, ne, 2560, 640))


def test_layer_specs():
    assert H.parse_layers("0-2,5,all", 8) == set(range(8))
    assert H.parse_layers("1-3,7", 8) == {1, 2, 3, 7}
    with pytest.raises(ValueError):
        H.parse_layers("9", 8)


# ---------------------------------------------------------------- synthetic tiny packs: 4 layers, 2 sources, dummy shards
def mk_source(root, name, types, shard_names=None, shard_col=None):
    """types: per layer (gu, d); offsets are fake but inside a 100,000 B dummy shard; blob sizes from the real geometry."""
    pack, models = root / "packs" / name, root / "models" / name
    pack.mkdir(parents=True)
    models.mkdir(parents=True)
    primary = "m-%s-00001-of-00002.gguf" % name
    (models / primary).write_bytes(b"\0" * 100000)
    (models / ("m-%s-00002-of-00002.gguf" % name)).write_bytes(b"\0" * 10)
    rows, off = [], 0
    for l, (gu, d) in enumerate(types):
        blob = sum(H.role_bytes(gu, d, 2560, 640))
        rows.append("%d %d %d %d %d %d %d %d%s" % (l, gu, d, off, blob, 1000 + l, 2000 + l, 3000 + l, (" " + shard_col(l)) if shard_col and shard_col(l) else ""))
        off += blob * 512
    (pack / "native_experts.txt").write_text("# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] (n_expert 512, total %d; absolute offsets in %s)\n" % (off, primary) + "\n".join(rows) + "\n")
    for f in ("dense.bin", "index.txt", "conversions.json"):
        (pack / f).write_text(name + f)
    (pack / "tokenizer").mkdir()
    (pack / "tokenizer" / "tok.json").write_text("{}")
    return pack, models / primary


@pytest.fixture
def two(tmp_path):
    q, qs = mk_source(tmp_path, "q20", [(42, 42)] * 4)
    i, is_ = mk_source(tmp_path, "iq3", [(18, 20), (22, 42), (22, 20), (18, 20)])
    return tmp_path, q, qs, i, is_




def run(tmp, q, qs, i, is_, *extra):
    argv = ["build", "--out-pack", str(tmp / "out" / "pack"), "--out-models", str(tmp / "out" / "models"), "--source", "q20", str(q), str(qs),
            "--source", "iq3", str(i), str(is_)] + list(extra)
    if "--link" not in argv:
        argv += ["--link", "hardlink"]       # symlinks need a privilege on Windows; the box uses the default symlink mode
    return H.main(argv)


def test_build_hybrid_manifest_and_links(two, capsys):
    tmp, q, qs, i, is_ = two
    assert run(tmp, q, qs, i, is_, "--default", "q20", "--take", "iq3", "1,3") == 0
    out = tmp / "out"
    text = (out / "pack" / "native_experts.txt").read_text()
    v, ne, rows = H.parse_manifest(text)
    assert v == 3 and ne == 512
    assert [(r["gu"], r["d"]) for _, r in sorted(rows.items())] == [(42, 42), (22, 42), (42, 42), (18, 20)]
    assert H.check_rows(rows, 512, 2560, 640) == []
    # taken layers keep the donor's GGUF offsets and name the donor shard; untaken layers use the --native shard (no column)
    assert rows[1]["go"] == 1001 and rows[1]["parts"] == ["m-iq3-00001-of-00002.gguf"] * 3
    assert rows[0]["go"] == 1000 and rows[0]["parts"] == ["", "", ""]
    # contiguous arena offsets of the mixed blob sizes
    assert rows[2]["off"] == 512 * (rows[0]["blob"] + rows[1]["blob"])
    assert "layers per source" in text and '"iq3": 2' in text
    # dense files come from the default source; both shards are linked beside the native shard; nothing was copied
    assert (out / "pack" / "dense.bin").read_text() == "q20dense.bin"
    assert (out / "models" / "m-q20-00001-of-00002.gguf").stat().st_size == 100000
    assert (out / "models" / "m-iq3-00001-of-00002.gguf").exists()
    assert (out / "models" / "m-q20-00002-of-00002.gguf").exists()      # the ple shard of the native source
    assert os.path.samefile(out / "pack" / "dense.bin", q / "dense.bin") and os.path.samefile(out / "pack" / "tokenizer" / "tok.json", q / "tokenizer" / "tok.json")
    assert H.main(["verify", str(out / "pack"), "--models-dir", str(out / "models")]) == 0
    o = capsys.readouterr().out
    assert "ENGINE ARGS: --pack" in o and "0 bytes of data" in o and "VERIFY OK" in o


def test_dense_from_and_native_source(two):
    tmp, q, qs, i, is_ = two
    assert run(tmp, q, qs, i, is_, "--default", "iq3", "--take", "q20", "0,2", "--dense-from", "iq3", "--native-source", "iq3") == 0
    rows = H.parse_manifest((tmp / "out" / "pack" / "native_experts.txt").read_text())[2]
    assert rows[0]["parts"] == ["m-q20-00001-of-00002.gguf"] * 3 and rows[1]["parts"] == ["", "", ""]
    assert (tmp / "out" / "pack" / "dense.bin").read_text() == "iq3dense.bin"
    assert (tmp / "out" / "models" / "m-iq3-00001-of-00002.gguf").exists()


def test_idempotent_and_never_overwrites(two, capsys):
    tmp, q, qs, i, is_ = two
    a = ["--default", "q20", "--take", "iq3", "1"]
    assert run(tmp, q, qs, i, is_, *a) == 0
    assert run(tmp, q, qs, i, is_, *a) == 0                       # identical rebuild: untouched
    assert "identical" in capsys.readouterr().out
    assert run(tmp, q, qs, i, is_, "--default", "q20", "--take", "iq3", "2") == 2    # a different plan into the same dirs: refused
    assert "refusing" in capsys.readouterr().out


def test_dry_run_writes_nothing_and_copy_needs_a_yes(two, capsys):
    tmp, q, qs, i, is_ = two
    assert run(tmp, q, qs, i, is_, "--default", "q20", "--dry-run") == 0
    assert not (tmp / "out").exists()
    assert run(tmp, q, qs, i, is_, "--default", "q20", "--link", "copy") == 2
    assert not (tmp / "out").exists() and "allow-copy" in capsys.readouterr().out
    assert run(tmp, q, qs, i, is_, "--default", "q20", "--link", "copy", "--allow-copy") == 0
    assert not os.path.samefile(tmp / "out" / "pack" / "dense.bin", q / "dense.bin")


def test_per_role_shards_make_v4(tmp_path):
    q, qs = mk_source(tmp_path, "q20", [(42, 42)] * 2)
    # a source whose layer 1 has its down tensor in the second shard (UD-Q4_K_XL style): ',,m-x-00002...' = gate,up in the native shard
    i, is_ = mk_source(tmp_path, "x", [(22, 42), (22, 42)], shard_col=lambda l: ",,m-x-00002-of-00002.gguf" if l == 1 else "")
    out = tmp_path / "o"
    assert H.main(["build", "--out-pack", str(out / "p"), "--out-models", str(out / "m"), "--source", "q20", str(q), str(qs), "--source", "x", str(i), str(is_),
                   "--default", "q20", "--take", "x", "all", "--link", "hardlink"]) == 0
    text = (out / "p" / "native_experts.txt").read_text()
    assert text.startswith("# strata native experts v3:") is False and text.startswith("# strata native experts v4:")
    rows = H.parse_manifest(text)[2]
    assert rows[1]["parts"] == ["m-x-00001-of-00002.gguf", "m-x-00001-of-00002.gguf", "m-x-00002-of-00002.gguf"] or rows[1]["parts"][2] == "m-x-00002-of-00002.gguf"


def test_refusals(two, tmp_path):
    tmp, q, qs, i, is_ = two
    assert run(tmp, q, qs, i, is_, "--default", "nope") == 2
    assert run(tmp, q, qs, i, is_, "--default", "q20", "--take", "iq3", "9") == 2
    (i / "hadamard.txt").write_text("x")
    assert run(tmp, q, qs, i, is_, "--default", "q20") == 2        # a Hadamard-folded source is refused


def test_verify_flags_a_shard_missing_beside_native(two):
    tmp, q, qs, i, is_ = two
    assert run(tmp, q, qs, i, is_, "--default", "q20", "--take", "iq3", "1") == 0
    os.remove(tmp / "out" / "models" / "m-iq3-00001-of-00002.gguf")
    assert H.main(["verify", str(tmp / "out" / "pack"), "--models-dir", str(tmp / "out" / "models")]) == 1


def test_real_manifest_hybrid_in_memory():
    """Q2_0 base + IQ3_S donor layers from the REAL tables: a table the engine's checks accept, bytes as the planner says."""
    qv, qne, qrows = real("q2_0")
    iv, ine, irows = real("iq3_s")
    srcs = {"q20": dict(name="q20", pack="p", shard1="/m/Q2_0/a-Q2_0-00001-of-00002.gguf", primary="a-Q2_0-00001-of-00002.gguf", mdir="/m/Q2_0", version=3, n_expert=512, rows=qrows),
            "iq3": dict(name="iq3", pack="p", shard1="/m/IQ3_S/a-IQ3_S-00001-of-00002.gguf", primary="a-IQ3_S-00001-of-00002.gguf", mdir="/m/IQ3_S", version=3, n_expert=512, rows=irows)}
    amap = H.assign(srcs, "q20", [("iq3", "0-5,40")], 48)
    text, total, files, nsplit = H.build_table(srcs, amap, "q20", 48)
    rows = H.parse_manifest(text)[2]
    assert H.check_rows(rows, 512, 2560, 640) == []
    want = sum(qrows[l]["blob"] for l in range(48) if l not in (0, 1, 2, 3, 4, 5, 40)) + sum(irows[l]["blob"] for l in (0, 1, 2, 3, 4, 5, 40))
    assert total == want * 512
    assert sorted(files) == ["a-IQ3_S-00001-of-00002.gguf", "a-Q2_0-00001-of-00002.gguf"] and nsplit == 0
    assert rows[0]["parts"][0] == "a-IQ3_S-00001-of-00002.gguf" and rows[10]["parts"][0] == ""
