import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import box_index as bi


def test_stage_of():
    assert bi.stage_of("sc1.stdout") == "sc1"
    assert bi.stage_of("mrgmake2-head.txt") == "mrgmake2"
    assert bi.stage_of("posmake-failed-targets.txt") == "posmake"
    assert bi.stage_of("bench-mrg-run.log") == "benchmrg"
    assert bi.stage_of("s500-proof.txt") == "s500proof"


def test_copy_and_index(tmp_path):
    src, dest = tmp_path / "src", tmp_path / "dest"
    (src / "sc1").mkdir(parents=True)
    (src / "sc1" / "base.json").write_text("{}")
    (src / "sc1.stdout").write_text("abc")
    (src / "x16-fixed-test.txt").write_text("ok")
    assert bi.copy_tree(src, dest) == 3
    assert bi.write_index(dest) == 3
    rows = (dest / "index.tsv").read_text().splitlines()
    assert rows[0] == "stage\tfile\tbytes\tsha256"
    assert f"sc1\tsc1.stdout\t3\t{hashlib.sha256(b'abc').hexdigest()}" in rows
    assert "x16test\tx16-fixed-test.txt\t2\t" + hashlib.sha256(b"ok").hexdigest() in rows
    assert any(r.startswith("sc1\tbase.json\t") for r in rows)
