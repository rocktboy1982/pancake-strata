"""tune_hipblaslt T4 (opt-in extended tuner): the pure logic header, the legacy line formats and the new report lines.

No GPU and no HIP is used.  The C++ unit test of terminal/tools/hip/tune_logic.hpp needs a host C++ compiler (CXX, or the clang++ of a ROCm SDK found
by tools/pancake/hipc_check.py); without one that test is skipped (a skip is not a pass).  The rest is plain text parsing."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HIP = REPO / "terminal" / "tools" / "hip"
SRC = (HIP / "tune_hipblaslt.cpp").read_text(encoding="utf-8")
sys.path.insert(0, str(REPO / "tools" / "pancake"))


def host_compiler() -> str | None:
    cxx = os.environ.get("CXX")
    if cxx and shutil.which(cxx):
        return cxx
    for name in ("clang++", "g++"):
        if shutil.which(name):
            return name
    try:
        import hipc_check
        sdks = hipc_check.find_sdks()
        if sdks:
            return str(sdks[0].clang)
    except (SystemExit, Exception):
        pass
    return None


# Lines as run_case_ex prints them (formats copied from tune_hipblaslt.cpp; values are made up for the parser test, they are NOT measurements).
SAMPLE = """meta device_arch=gfx1100 hipblaslt_version=100500 hipblaslt_header_version=1.5.0 hip_runtime_version=1
prev_table file=t.txt rows=73
ext measure=amd all_algos=1 workspace_mib=128 engine_ws_mib=32 warm_ms=1500 rot_mib=256 iters=20 reps=5 halve_keep=8 seed=12345 min_margin_pct=0.200
baseline dtype=bf16 T=8192 N=10240 K=320 ldy=10240 padding_writes=0
lt_census dtype=bf16 T=8192 N=10240 K=320 ldy=10240 heuristic=9 all=400 supported=57
lt_halved dtype=bf16 T=8192 N=10240 K=320 ldy=10240 heuristic_index=-1 solution_id=1234 pass1_ms=9.9000
case dtype=bf16 T=8192 N=10240 K=320 ldy=10240 workspace_limit_bytes=134217728 engine_workspace_bytes=33554432 baseline=hipblasGemmEx measure=amd nrot=3 iters=20 reps=5 mean_ms=7.0000
lt dtype=bf16 T=8192 N=10240 K=320 ldy=10240 heuristic_index=4 solution_id=971 solution=Cijk_MT96x96x32_X kernel=k algo_config_hex=00 required_workspace_bytes=0 algo_max_workspace_bytes=134217728 finite=true relative_l2=1e-06 max_abs=0.0005 padding_writes=0 mean_ms=2.0000 measure=amd
lt dtype=bf16 T=8192 N=10240 K=320 ldy=10240 heuristic_index=-1 solution_id=5000 solution=Cijk_MT128x128x32_GSU4 kernel=k algo_config_hex=01 required_workspace_bytes=100000000 algo_max_workspace_bytes=134217728 finite=true relative_l2=1e-06 max_abs=0.0005 padding_writes=0 mean_ms=1.9000 measure=amd
rank_json={"dtype":"bf16","T":8192,"N":10240,"K":320,"ldy":10240,"winner_heuristic_index":-1,"in_heuristic_top16":false,"winner_rank_by_time":2,"heuristic0_rank_by_time":3,"candidates":57}
lt_needs_more_workspace dtype=bf16 T=8192 N=10240 K=320 ldy=10240 solution_id=5000 required_workspace_bytes=100000000 engine_workspace_bytes=33554432 mean_ms=1.9000 best_within_engine_solution_id=971 best_within_engine_mean_ms=2.0000
lt_margin dtype=bf16 T=8192 N=10240 K=320 ldy=10240 incumbent_id=981 incumbent_missing=0 winner_id=971 winner_mean_ms=2.0000 min_margin_pct=0.200 kept_incumbent=0
lt_best dtype=bf16 T=8192 N=10240 K=320 ldy=10240 heuristic_index=4 solution_id=971 solution=Cijk_MT96x96x32_X kernel=k algo_config_hex=00 required_workspace_bytes=0 algo_max_workspace_bytes=134217728 mean_ms=2.0000 speedup_vs_blas=3.5000x finite=true relative_l2=1e-06 max_abs=0.0005 padding_writes=0
summary non_top16_wins=1 of 1 cases kept_incumbent=0 needs_more_workspace=1
phase_times warm_s=8.0 check_s=1.0 candidates_s=20.0 wall_s=30.0
"""

# The regexes of the analysis script (scratchpad an.py) for the legacy lines: new lines must keep matching them.
AN_RE = re.compile(r"(lt|lt_best|case|lt_skip|lt_reject|lt_unsupported) dtype=(\w+) T=(\d+) N=(\d+) K=(\d+) ldy=(\d+)")


class TuneLogicHost(unittest.TestCase):
    def test_cpp_unit_test(self):
        cxx = host_compiler()
        if not cxx:
            self.skipTest("no host C++ compiler (CXX, clang++, g++ or a ROCm SDK clang++)")
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / ("test_tune_logic.exe" if os.name == "nt" else "test_tune_logic")
            b = subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", str(HIP / "test_tune_logic.cpp"), "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(b.returncode, 0, b.stdout + b.stderr)
            r = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("all checks passed", r.stdout)


class ReportLines(unittest.TestCase):
    def test_new_lines_match_the_analysis_regex_and_fields(self):
        for line in SAMPLE.splitlines():
            if line.split(" ")[0] in ("lt", "lt_best", "case", "lt_skip", "lt_reject", "lt_unsupported"):
                m = AN_RE.match(line)
                self.assertIsNotNone(m, line)
                self.assertEqual(m.groups()[1:], ("bf16", "8192", "10240", "320", "10240"))
        lt = [l for l in SAMPLE.splitlines() if l.startswith("lt ")]
        self.assertEqual(len(lt), 2)
        for l in lt:
            self.assertRegex(l, r"heuristic_index=-?\d+ solution_id=\d+")
            self.assertRegex(l, r" mean_ms=[\d.]+")

    def test_census_summary_and_json(self):
        census = [l for l in SAMPLE.splitlines() if l.startswith("lt_census ")][0]
        self.assertRegex(census, r"^lt_census dtype=\w+ T=\d+ N=\d+ K=\d+ ldy=\d+ heuristic=\d+ all=\d+ supported=\d+$")
        rj = [l for l in SAMPLE.splitlines() if l.startswith("rank_json=")][0]
        j = json.loads(rj[len("rank_json="):])
        for key in ("winner_heuristic_index", "in_heuristic_top16", "winner_rank_by_time", "heuristic0_rank_by_time", "candidates", "dtype", "T", "N", "K", "ldy"):
            self.assertIn(key, j)
        self.assertIs(j["in_heuristic_top16"], False)
        summ = [l for l in SAMPLE.splitlines() if l.startswith("summary ")][0]
        self.assertRegex(summ, r"^summary non_top16_wins=(\d+) of (\d+) cases")

    def test_sample_lines_are_the_ones_the_source_prints(self):
        # every new line kind in SAMPLE is printed by tune_hipblaslt.cpp with that leading token
        for token in ("lt_census dtype=", "lt_halved dtype=", "lt_needs_more_workspace dtype=", "lt_margin dtype=", "kept_incumbent dtype=",
                      "summary non_top16_wins=", "phase_times warm_s=", "ext measure=", "prev_table file="):
            self.assertIn(token, SRC, token)
        self.assertIn("rank_json(", SRC)

    def test_rank_json_format_matches_header(self):
        hdr = (HIP / "tune_logic.hpp").read_text(encoding="utf-8")
        for key in ("winner_heuristic_index", "in_heuristic_top16", "winner_rank_by_time", "heuristic0_rank_by_time"):
            self.assertIn(key, hdr)


class LegacyPathUnchanged(unittest.TestCase):
    """Code-review guards (a GPU run is not possible on the PC): the legacy format strings and the dispatch."""

    def test_legacy_output_formats_still_present(self):
        for fmt in (
            'std::printf("baseline dtype=%s T=%d N=%d K=%d ldy=%d padding_writes=%zu\\n"',
            'std::printf("case dtype=%s T=%d N=%d K=%d ldy=%d workspace_limit_bytes=%zu baseline=hipblasGemmEx rep1_ms=%.4f rep2_ms=%.4f rep3_ms=%.4f mean_ms=%.4f\\n"',
            '"lt dtype=%s T=%d N=%d K=%d ldy=%d heuristic_index=%d solution_id=%d solution=%s kernel=%s algo_config_hex=%s required_workspace_bytes=%zu algo_max_workspace_bytes=%zu finite=%s relative_l2=%.12g max_abs=%.12g padding_writes=%zu rep1_ms=%.4f rep2_ms=%.4f rep3_ms=%.4f mean_ms=%.4f\\n"',
            '"lt_best dtype=%s T=%d N=%d K=%d ldy=%d heuristic_index=%d solution_id=%d solution=%s kernel=%s algo_config_hex=%s required_workspace_bytes=%zu algo_max_workspace_bytes=%zu mean_ms=%.4f speedup_vs_blas=%.4fx finite=%s relative_l2=%.9g max_abs=%.9g padding_writes=%zu\\n"',
            "f<<\"STRATA_HIPBLASLT_TUNING_V1 \"<<arch<<\" \"<<version<<\"\\n\";",
            'f<<dtype(b.s.bf16)<<" "<<b.s.n<<" "<<b.s.k<<" "<<b.s.ldy<<" "<<b.s.t<<" "<<b.solution_id<<"\\n";',
        ):
            self.assertIn(fmt, SRC, fmt)

    def test_extended_path_only_behind_an_option(self):
        # every new option sets `extended`; main calls run_case (legacy) otherwise
        self.assertIn("if(o.extended){", SRC)
        self.assertRegex(SRC, r"\} else\s+for\(size_t i=0;i<o\.shapes\.size\(\);\+\+i\)run_case\(blas,lt,o\.shapes\[i\],\(int\)i,o\.workspace,stream,arch,version,hipver,bests,o\.alt_pct\);")   # + T2 alt_pct argument
        for opt in ("--all-algos", "--census", "--measure", "--engine-ws-mib", "--warm-ms", "--rot-mib", "--iters", "--reps", "--halve-keep", "--seed", "--min-margin-pct", "--prev-table"):
            m = re.search(r'a=="' + re.escape(opt) + r'"[^\n]*\n?[^\n]*', SRC)
            self.assertIsNotNone(m, opt)
        # defaults of the new options are the legacy ones
        self.assertIn("bool extended = false, all_algos = false, amd = false;", SRC)
        self.assertIn("double min_margin_pct = 0.0;", SRC)
        self.assertIn("size_t engine_ws = 32U * 1024U * 1024U;", SRC)

    def test_split_k_not_excluded_is_documented(self):
        self.assertIn("Split-K (GSU > 1) solutions are NOT excluded", SRC)


if __name__ == "__main__":
    unittest.main()



class FormatV3InExtendedPath(unittest.TestCase):
    """hipb-all integration (T2 + T4): --format v3 must also work in the extended path.  Source-text guards (no GPU on the PC)."""

    def test_extended_branch_writes_through_the_format_aware_tuning_file(self):
        self.assertIn("tuning_file(o.tuning_out,arch,version,bests,o.format,cat_bf16,cat_f16);", SRC)
        self.assertEqual(SRC.count("tuning_file(o.tuning_out"), 1)   # one call after the if/else: both paths share it
        # the catalog fingerprint lines are printed before either path runs
        self.assertLess(SRC.index("cat_bf16=catalog_fingerprint"), SRC.index("if(o.extended){"))
        self.assertLess(SRC.index("g_hash_fields=(o.format==\"v3\")"), SRC.index("if(o.extended){"))

    def test_extended_rows_carry_hashes_and_alternates(self):
        i = SRC.index("void run_case_ex(")
        body = SRC[i:]
        self.assertIn("if (g_hash_fields)", body)
        self.assertIn("rank_alternates(b.sol_hash, (float)c.ms, ac, o.alt_pct, o.engine_ws, b.alt);", body)
        self.assertIn("b.kern_hash = strata::prefill::hipblaslt::fnv1a64(c.kernel)", body)

