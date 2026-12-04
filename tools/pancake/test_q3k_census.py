"""Tests of q3k_census.py on synthetic rocprofv3 kernel traces (no GPU)."""
import csv
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import q3k_census as qc  # noqa: E402

HDR = ["Kernel_Name", "Start_Timestamp", "End_Timestamp", "Workgroup_Size_X", "Workgroup_Size_Y", "Workgroup_Size_Z", "Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z"]


def write(path, kernels):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HDR)
        for n, s, e in kernels:
            w.writerow([n, s, e, 256, 1, 1, 256 * 100, 1, 1])


def trace():
    t, ks = 1_000_000, []
    ks.append(("pf_gemm_kernel", t, t + 500_000))   # a prefill kernel: the window starts after it
    t += 600_000
    for tok in range(10):
        ks.append(("combine_cpu_kernel", t, t + 5_000)); t += 6_000
        ks.append(("void strata::kernels::(anonymous namespace)::rdna_kq_kernel<11, 1, 5>(unsigned char const*, ...)", t, t + 20_000)); t += 22_000
        ks.append(("native_q3_k_mmvq_kernel<false>(...)", t, t + 30_000)); t += 31_000
        ks.append(("void strata::kernels::(anonymous namespace)::rdna_q3k_kernel<1, true, true, false>(...)", t, t + 25_000)); t += 26_000
        ks.append(("native_mmvq_multi_kernel<strata::kernels::(anonymous namespace)::Q3KTraits, 2, 4, 1, false, false>(...)", t, t + 10_000)); t += 11_000
        ks.append(("rdna_kq_kernel<12, 1, 5>(...)", t, t + 40_000)); t += 41_000   # Q4_K: not Q3_K
        ks.append(("wait_flag_kernel", t, t + 1_000)); t += 2_000
    return ks


def test_classify():
    assert qc.classify("rdna_kq_kernel<11, 4, 3>") == "q3k_wave_fast"
    assert qc.classify("rdna_kq_kernel<12, 4, 3>") == "other"
    assert qc.classify("rdna_kq_kernel<111, 4, 3>") == "other"
    assert qc.classify("rdna_q3k_kernel<8, true, true, true>") == "q3k_wave_variant"
    assert qc.classify("native_q3_k_mmvq_kernel<true>") == "q3k_generic"
    assert qc.classify("native_mmvq_wave_exact_kernel<Q3KTraits, 1>") == "q3k_generic"
    assert qc.classify("native_q4_k_mmvq_kernel") == "other"


def test_census_shares(tmp_path, capsys):
    p = tmp_path / "run_kernel_trace.csv"
    write(p, trace())
    assert qc.main([str(p), "--tokens", "10", "--arm", "t"]) == 0
    out = capsys.readouterr().out
    # per token: 20 + 30 + 25 + 10 = 85 us of Q3_K, 40 us of Q4_K, 5 + 1 of markers
    line = [l for l in out.splitlines() if l.startswith("Q3K_CENSUS")][0]
    kv = dict(x.split("=", 1) for x in line.split()[1:])
    assert float(kv["q3k_ms"]) == 0.85
    assert int(kv["calls"]) == 40 and kv["calls_per_token"] == "4.00"
    assert abs(float(kv["share_busy"]) - 100 * 85 / (85 + 40 + 6)) < 0.01
    assert "q3k_wave_fast" in out and "q3k_generic" in out and "q3k_wave_variant" in out


def test_no_window(tmp_path):
    p = tmp_path / "t.csv"
    write(p, [])
    r = subprocess.run([sys.executable, str(HERE / "q3k_census.py"), str(p), "--whole"], capture_output=True, text=True)
    assert r.returncode == 1
