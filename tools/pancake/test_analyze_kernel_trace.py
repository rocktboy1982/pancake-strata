"""analyze_kernel_trace.py (tools/pancake/box_chains): per-phase top kernels, busy time and gaps from a rocprofv3 kernel-trace CSV.  No GPU.

Run: python3 -m pytest -q tools/pancake/test_analyze_kernel_trace.py"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "box_chains"))
import analyze_kernel_trace as A  # noqa: E402


def write_trace(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Kind", "Queue_Id", "Kernel_Name", "Start_Timestamp", "End_Timestamp"])
        for q, n, s, e in rows:
            w.writerow(["KERNEL_DISPATCH", q, n, s, e])


def test_short_name_groups_template_arguments():
    assert A.short_name("void kernels::prompt_attn_wmma_kernel<128, 64>(float*, int)") == "kernels::prompt_attn_wmma_kernel"
    assert A.short_name("gemm_wmma_64x64_4w(float*)") == "gemm_wmma_64x64_4w"
    assert A.short_name("k<1>(x)", "full") == "k<1>(x)"


def test_short_name_synthetic_namespaced_and_anonymous():
    f = A.short_name
    assert f("void strata::kernels::foo_kernel<float, 4>(int*, int)") == "strata::kernels::foo_kernel"
    assert f("void strata::kernels::(anonymous namespace)::native_gu_fused_kernel<(Q)3, 8>(int*)") == "strata::kernels::native_gu_fused_kernel"
    assert f("strata::kernels::{anonymous}::copy_rows_from_mapped(char*, int)") == "strata::kernels::copy_rows_from_mapped"
    assert f("__global__ void strata::kernels::<unnamed>::doorbell_publish_res(int*)") == "strata::kernels::doorbell_publish_res"
    assert f('"void (anonymous namespace)::k<1>(x)"') == "k"
    assert f("native_down_lds_kernel") == "native_down_lds_kernel"
    assert f("void strata::kernels::foo_kernel<float, 4>(int*, int)", "full") == "void strata::kernels::foo_kernel<float, 4>(int*, int)"


def test_union_and_gap(tmp_path):
    assert A.union_ns([(0, 10), (5, 20), (30, 40)]) == 30
    tr = tmp_path / "t.csv"
    # phase A [0, 1000): queue 1 runs kernel a (0-300) and (400-500), queue 2 overlaps (100-200); phase B [1000, 2000): one kernel b (1100-1300)
    write_trace(tr, [("1", "a<1>(x)", 0, 300), ("1", "a<2>(x)", 400, 500), ("2", "c(x)", 100, 200), ("1", "b(x)", 1100, 1300)])
    ph = [{"name": "A", "start_ns": 0, "end_ns": 1000}, {"name": "B", "start_ns": 1000, "end_ns": 2000}]
    res = A.analyze(A.load_trace(str(tr)), ph, top=5)
    a, b = res
    assert a["launches"] == 3 and abs(a["kernel_ms"] - 0.0005) < 1e-9          # 300 + 100 + 100 ns
    assert abs(a["busy_ms"] - 0.0004) < 1e-9                                      # union 0-300 + 400-500
    assert abs(a["gap_ms"] - 0.0006) < 1e-9 and a["main_queue"] == "1" and abs(a["main_queue_gap_ms"] - 0.0001) < 1e-9
    assert a["top"][0]["kernel"] == "a" and a["top"][0]["launches"] == 2 and abs(a["top"][0]["share_pct"] - 100 * 400 / 500) < 1e-6
    assert b["launches"] == 1 and b["top"][0]["kernel"] == "b"


def test_main_prints_a_table(tmp_path, capsys):
    tr, ph = tmp_path / "t.csv", tmp_path / "p.json"
    write_trace(tr, [("0", "k(x)", 0, 1000)])
    ph.write_text(json.dumps({"phases": [{"name": "decode", "start_ns": 0, "end_ns": 2000}]}))
    assert A.main([str(tr), str(ph), "--top", "3"]) == 0
    out = capsys.readouterr().out
    assert "phase decode" in out and "k " in out
