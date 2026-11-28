"""Tests of LEADS.md Part U U2b (STRATA_SAMPLER_F32 / STRATA_ROUTER_F32): host emulation, wiring of the launch sites, the ISA tools' parsers.
  python -m pytest -q tools/pancake/test_sampler_f32_model.py
The two toolchain tests (gfx1100 with the ROCm 6.2 SDK clang, sm_75 with nvcc) run only with STRATA_ISA_CHECK=1 and STRATA_ISA_REV=<parent commit> (about 3 minutes).
Nothing here is a GPU result; the device probe is tools/pancake/probes/sampler_f32_parity.cu."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import f32_clone_isa as FI  # noqa: E402
import sampler_f32_model as M  # noqa: E402
import sass_default_check as SC  # noqa: E402

SAMPLER = (ROOT / "engine/src/kernels/cuda/sampler.cu").read_text(encoding="utf-8")
ROUTER = (ROOT / "engine/src/kernels/cuda/router_top10.cu").read_text(encoding="utf-8")
CLONABLE = ("sampler_kernel", "sampler_one_block_kernel", "sampler_split_merge_kernel", "coupled_merge_kernel", "spec_draft_merge_kernel",
            "spec_verify_merge_kernel")


# ------------------------------------------------------------------ host emulation of the tail
def test_philox_uniform_is_a_uniform_in_unit_interval():
    u = M.philox_uniform(5, np.arange(200000, dtype=np.uint64))
    assert u.dtype == np.float32 and float(u.min()) >= 0.0 and float(u.max()) < 1.0
    assert abs(float(u.mean()) - 0.5) < 0.004


@pytest.mark.parametrize("kw", [dict(k=20, top_p=0.95, temperature=0.7), dict(k=40, top_p=0.9, min_p=0.05, temperature=1.3), dict(k=64, top_p=1.0, temperature=1.0),
                                dict(k=20, top_p=0.95, temperature=0.7, ties=True), dict(k=20, top_p=0.95, temperature=0.7, ulp=2)])
def test_f32_tail_differs_only_at_a_boundary(kw):
    r = M.compare_tail(rows=200000, **kw)
    assert r["unexplained"] == 0, r        # every mismatching row has u within the f32 cumulative error of a boundary (or a different cut)
    assert r["rate"] < 1e-4, r
    assert r["max_cum_err"] < 2.0 ** -18, r   # measured 2^-21 .. 2^-19.7 on these inputs; rows with a different cut are counted separately
    assert r["cut_differs"] <= 5, r


def test_boundary_events_exist_and_are_explained_at_a_million_rows():
    r = M.compare_tail(rows=1_000_000, k=64, top_p=1.0, temperature=1.0, rng_seed=3)
    assert r["unexplained"] == 0 and r["rate"] < 1e-4, r   # bit equality of the pick is NOT claimed: mismatch == 0 only when no draw hits a boundary


def test_law_of_both_arms_passes_chi_square():
    for kw in (dict(f32=False), dict(f32=True), dict(f32=True, ulp=2), dict(f32=True, gumbel=True), dict(f32=False, gumbel=True), dict(f32=True, top_p=1.0, temperature=0.8)):
        r = M.law_test(n_draws=200000, **kw)
        assert r["chi2"] < r["crit"], (kw, r)
        assert r["outside_support"] == 0, (kw, r)


def test_tv_between_arms_is_far_below_the_sampling_error():
    r = M.tv_f32_vs_f64(n_draws=200000)
    assert r["tv_f32_f64_same_stream"] <= 1e-4 and r["tv_f32_f64_same_stream"] < r["tv_f64_f64_independent"] / 5, r


def test_gumbel_f32_noise_is_the_truncated_f64_noise():
    ids = np.arange(5000, dtype=np.uint64)
    a = M.gumbel_exp_f64(9, ids, ids * 3)
    b = M.gumbel_exp_f32(9, ids, ids * 3).astype(np.float64)
    big = a < 12.0   # E large means u tiny: the 2^-23 quantisation is coarse there (law distortion ~2^-23, stated in sampler_f32.hpp)
    assert np.all(np.abs(a[big] - b[big]) <= 2.0 ** -22 / np.exp(-a[big]) * 1.01 + 1e-6)
    assert float(b.min()) > 0.0


def test_gumbel_pick_agrees_on_a_large_sample():
    assert M.compare_gumbel(rows=60000)["same_token_fraction"] > 0.9999


# ------------------------------------------------------------------ host emulation of the router
@pytest.mark.parametrize("kind", ["normal", "peaky", "ties", "neartie"])
@pytest.mark.parametrize("tree", [False, True])
def test_router_f32_ids_equal_and_weights_close(kind, tree):
    r = M.compare_router(rows=6000, kind=kind, tree=tree)
    assert r["order_mismatch"] == 0 and r["set_mismatch"] == 0, r
    assert r["max_weight_rel_err"] < 2e-6, r
    assert r["rows_weights_bit_equal"] < 0.5, r   # bit equality of the weights is NOT claimed (it does not hold)


def test_router_f32_with_a_2_ulp_expf():
    r = M.compare_router(rows=6000, kind="normal", tree=True, ulp=2)
    assert r["order_mismatch"] <= 3 and r["max_weight_rel_err"] < 2e-6, r


# ------------------------------------------------------------------ the wiring of the launch sites (source scan: default path untouched)
def test_every_clone_launch_is_behind_the_switch_and_counted():
    lines = SAMPLER.splitlines()
    n_clone = 0
    for i, ln in enumerate(lines):
        m = re.match(r"\s*(\w+)<([^<>]*)><<<", ln)
        if not m or m.group(1) not in CLONABLE:
            continue
        args = [a.strip() for a in m.group(2).split(",")]
        assert args[-1] in ("true", "false"), f"line {i + 1}: {m.group(1)} launched without an explicit F32 argument"
        if args[-1] == "true":
            n_clone += 1
            window = "\n".join(lines[max(0, i - 3):i])
            assert "sampler_f32_on()" in window and "g_f32_launches.fetch_add(1)" in window, f"line {i + 1}: clone launch not behind the switch"
    assert n_clone == 6   # v0.2.23: sampler_kernel, split merge, one-block, coupled, spec verify (Augmented shares the line), spec draft (no X8 / staged forms in v0.2.23)
    # every clone launch has its default twin
    for name in CLONABLE:
        launches = re.findall(rf"\b{name}<([^<>]*)><<<", SAMPLER)
        assert any(a.split(",")[-1].strip() == "false" for a in launches), name


def test_clone_templates_default_to_the_f64_instantiation():
    assert "template <bool kProb = false, bool F32 = false>" in SAMPLER
    assert "template <bool F32 = false>\n__global__ void __launch_bounds__(1024)\nsampler_one_block_kernel" in SAMPLER.replace("\r\n", "\n")   # (v0.2.23 has no X8 form)
    assert "template<bool Augmented, bool F32 = false>" in SAMPLER
    assert "template <bool F32 = false>\n__device__ int sampled_probs_warp" in SAMPLER.replace("\r\n", "\n")


def test_greedy_branch_never_reaches_a_clone():
    s = SAMPLER.replace("\r\n", "\n")
    a = s.index("    if (p.greedy || sampler_temperature_greedy(p.temperature)) {   // (a NaN or tiny temperature too: kSamplerMinTemperature)")
    b = s.index("} else if (sampled_path() == SampledPath::Old) {")
    assert "sampler_f32_on" not in s[a:b] and "g_f32_launches" not in s[a:b]


def test_sampler_f32_sources_keep_the_f64_tails_textually():
    # the F32 = false path must still read the f64 expression the original had: soft_exp<false> is exp((double) a - (double) b), the helper says so
    hdr = (ROOT / "engine/include/strata/kernels/sampler_f32.hpp").read_text(encoding="utf-8")
    assert "else return exp((double) a - (double) b);" in hdr
    assert "STRATA_SAMPLER_F32" in hdr and "STRATA_ROUTER_F32" in hdr


def test_router_clone_is_a_new_kernel_behind_its_switch():
    s = ROUTER.replace("\r\n", "\n")
    assert s.count("router_f32_on()") == 2   # the definition and the one test at the top of router_top10
    top = s.index("void router_top10(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,\n                  void* stream) {")
    assert s.index("if (router_f32_on())", top) - top < 200
    assert "router_top10_kernel<<<" in s and s.count("router_top10_f32_kernel<<<") == 1 and s.count("router_top10_fast_f32_kernel<<<") == 1


def test_switches_are_in_the_settings_register():
    # (v0.2.23 has no conversation_disk_env.def: the settings register is the list every STRATA_* name must be in)
    reg = (ROOT / "terminal/data/settings-register.json").read_text(encoding="utf-8")
    for name in ("STRATA_SAMPLER_F32", "STRATA_ROUTER_F32"):
        assert f'"name": "{name}"' in reg, name


def test_spec_file_uses_a_free_number_and_the_switches():
    import json
    files = list((ROOT / "bench/specs").glob("352-*.json"))
    assert len(files) == 1
    spec = json.loads(files[0].read_text(encoding="utf-8"))
    assert spec["lossy"] is True
    for env in ("STRATA_SAMPLER_F32", "STRATA_ROUTER_F32"):
        assert any(a.get("env", {}).get(env) == "1" for a in spec["arms"].values()), env
    assert "quality_gate" in spec["note"] and "not run" in spec["note"]


# ------------------------------------------------------------------ the ISA tools' parsers (no toolchain)
ASM = """\
_ZN6strata7kernels12_GLOBAL__N_126sampler_split_merge_kernelILb0EEEvPKfiiiPiPf:
\tv_add_f64 v[0:1], v[0:1], v[2:3]
\ts_endpgm
; NumSgprs: 10
; NumVgprs: 12
; ScratchSize: 0
_ZN6strata7kernels12_GLOBAL__N_126sampler_split_merge_kernelILb1EEEvPKfiiiPiPf:
\tv_add_f32 v0, v0, v1
\ts_endpgm
; NumSgprs: 8
; NumVgprs: 9
; ScratchSize: 16
    .name:           _ZN6strata7kernels12_GLOBAL__N_126sampler_split_merge_kernelILb1EEEvPKfiiiPiPf
    .vgpr_spill_count: 3
"""


def test_f32_clone_isa_parser():
    f = FI.functions(ASM)
    a, b = sorted(f)
    assert f[a]["f64"] == 1 and f[a]["instr"] == 2 and f[a]["vgpr"] == 12
    assert f[b]["f64"] == 0 and f[b]["scratch"] == 16 and f[b]["spill"] == 3
    assert FI.label(a) == "sampler_split_merge_kernel<0>" and FI.is_clone(b) and not FI.is_clone(a)
    assert FI.is_clone("_ZN6strata7kernels12_GLOBAL__N_128router_top10_fast_f32_kernelEPKfiiiPiPf")
    assert not FI.is_clone("_ZN6strata7kernels12_GLOBAL__N_124router_top10_fast_kernelILb1EEEvPKfiiiPiPf")   # FORCE_SERIAL = true, not a clone


SASS = """\
\t\tFunction : _ZN6strata7kernels48_GLOBAL__N__62d74991_15_router_top10_cu_731ba72319router_top10_kernelEPKfiiiPiPf
\t.headerflags\t@"EF_CUDA_SM75"
        /*0000*/                   IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28] ;                            /* 0x00000a00ff017
                                                                                                      /* 0x000fe400078e0
        /*0010*/                   DADD R2, R2, R4 ;                                                  /* 0x0000000000007
        /*10000*/                  EXIT ;                                                             /* 0x0000000000007
"""


def test_sass_check_parser():
    f = SC.parse_sass(SASS)
    (sym, ins), = f.items()
    assert SC.parse_name(sym) == ("router_top10_kernel", [])
    assert len(ins) == 3 and ins[1].startswith("DADD")   # a 5-digit address is still an instruction
    assert sum(1 for i in ins if SC.F64_OP.match(i)) == 1
    assert SC.parse_name("_ZN6strata7kernels48_GLOBAL__N__62d74991_15_sampler_cu_731ba72326sampler_split_merge_kernelILb0EEEvPKf") == ("sampler_split_merge_kernel", ["0"])


# ------------------------------------------------------------------ toolchain (opt in)
@pytest.mark.skipif(os.environ.get("STRATA_ISA_CHECK") != "1" or not os.environ.get("STRATA_ISA_REV"), reason="STRATA_ISA_CHECK=1 and STRATA_ISA_REV=<parent commit>")
@pytest.mark.parametrize("tool", ["f32_clone_isa.py", "sass_default_check.py"])
def test_default_kernels_identical_and_clones_have_no_f64(tool):
    r = subprocess.run([sys.executable, str(HERE / tool), "--rev", os.environ["STRATA_ISA_REV"]], capture_output=True, text=True)
    assert r.returncode in (0, 2), r.stdout + r.stderr   # 2: toolchain missing here
    if r.returncode == 0:
        assert "DIFFER" not in r.stdout
