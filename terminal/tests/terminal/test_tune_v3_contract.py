"""hipb-all integration contract (T2 + T4): a V3 table written by tune_hipblaslt.cpp's own tuning_file() is parsed by the engine's hipblaslt_tuning.hpp.

The writer source is cut out of terminal/tools/hip/tune_hipblaslt.cpp (mt_tag + tuning_file, shared by the legacy and the extended tuner path) and
compiled into a small host program with stub Best/dtype; no GPU, no HIP.  Needs a host C++ compiler (CXX, clang++, g++ or the SDK clang++ of
tools/pancake/hipc_check.py); without one the test is skipped (a skip is not a pass)."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_tune_hipblaslt_logic import host_compiler  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
SRC = (REPO / "terminal" / "tools" / "hip" / "tune_hipblaslt.cpp").read_text(encoding="utf-8")

HARNESS = r'''
#include "hipblaslt_names.hpp"
#include "hipblaslt_tuning.hpp"
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <regex>
#include <string>
#include <vector>
struct Shape { int t, n, k, ldy; bool bf16; };
struct Best { Shape s; int heuristic_index, solution_id; size_t required_workspace, algo_workspace; float mean_ms; std::string solution, kernel, config;
              uint64_t sol_hash = 0, kern_hash = 0; uint64_t alt[2] = {0, 0}; };
static const char *dtype(bool bf16) { return bf16 ? "bf16" : "f16"; }
namespace strata_unused {}
%(WRITER)s
static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %%d: %%s\n", __LINE__, #c); ++failures; } } while (0)
int main(int, char **argv) {
    using namespace strata::prefill::hipblaslt;
    auto mk = [](bool bf16, int n, int k, int ldy, int t, int id, size_t ws, const char *sol, const char *ker, const char *a0, const char *a1) {
        Best b{Shape{t, n, k, ldy, bf16}, 0, id, ws, ws, 1.f, std::string(sol), std::string(ker), ""};
        b.sol_hash = fnv1a64(sol); b.kern_hash = fnv1a64(ker);
        b.alt[0] = a0 ? fnv1a64(a0) : 0; b.alt[1] = a1 ? fnv1a64(a1) : 0;
        return b;
    };
    std::vector<Best> rows{mk(true, 10240, 2560, 10240, 8192, 771, 0, "Cijk_Alik_Bljk_BBS_BH_MT96x96x32_SK", "kern_a", "alt_one", "alt_two"),
                           mk(false, 320, 10240, 320, 8192, 12, 4096, "Cijk_MT128x64x64", "kern_b", "alt_x", nullptr),
                           mk(false, 2560, 320, 2560, 32768, 5, 0, "Cijk_MT64x64x32", "kern_c", nullptr, nullptr)};
    const uint64_t cb = 0x1122334455667788ULL, cf = 0x99aabbccddeeff00ULL;
    const std::string path = argv[1];
    tuning_file(path, "gfx1100", 100500, rows, "v3", cb, cf);
    TuningTable t; std::string err;
    CHECK(t.load(path, "gfx1100", 100500, err, true));
    CHECK(t.catalog_fingerprint(InputType::bf16) == cb);
    CHECK(t.catalog_fingerprint(InputType::f16) == cf);
    const TuningRow *r0 = t.closest(InputType::bf16, 10240, 2560, 10240, 8192);
    CHECK(r0 && r0->has_names && r0->solution_id == 771 && r0->sol_hash == rows[0].sol_hash && r0->kern_hash == rows[0].kern_hash);
    CHECK(r0 && r0->alt[0] == rows[0].alt[0] && r0->alt[1] == rows[0].alt[1]);
    const TuningRow *r1 = t.closest(InputType::f16, 320, 10240, 320, 8192);
    CHECK(r1 && r1->has_names && r1->solution_id == 12 && r1->ws_bytes == 4096 && r1->alt[0] == rows[1].alt[0] && r1->alt[1] == 0);
    const TuningRow *r2 = t.closest(InputType::f16, 2560, 320, 2560, 32768);
    CHECK(r2 && r2->has_names && r2->alt[0] == 0 && r2->alt[1] == 0 && r2->sol_hash == rows[2].sol_hash);
    // without the switch a V3 table of the same version still loads (its plain index rows); another version does not
    TuningTable t2; CHECK(t2.load(path, "gfx1100", 100500, err, false));
    TuningTable t3; CHECK(!t3.load(path, "gfx1100", 100200, err, false));
    // the v1 / v2 writers of the same function still produce tables the engine accepts
    tuning_file(path, "gfx1100", 100500, rows, "v1", 0, 0);
    TuningTable t4; CHECK(t4.load(path, "gfx1100", 100500, err, false));
    const TuningRow *q = t4.closest(InputType::bf16, 10240, 2560, 10240, 8192);
    CHECK(q && !q->has_names && q->solution_id == 771);
    tuning_file(path, "gfx1100", 100500, rows, "v2", 0, 0);
    TuningTable t5; CHECK(t5.load(path, "gfx1100", 100500, err, false));
    std::printf(failures ? "v3 writer contract: FAILED\n" : "v3 writer contract: ok\n");
    return failures ? 1 : 0;
}
'''


def writer_source() -> str:
    a = SRC.index("std::string mt_tag(")
    b = SRC.index("// T2 (v3): FNV-1a 64 over the sorted solution-name hashes")
    return SRC[a:b]


class V3WriterContract(unittest.TestCase):
    def test_writer_slice_is_the_shared_function(self):
        w = writer_source()
        self.assertIn("void tuning_file(", w)
        self.assertEqual(SRC.count("tuning_file(o.tuning_out"), 1)   # both tuner paths write through it

    def test_v3_table_written_by_the_tuner_is_parsed_by_the_engine(self):
        cxx = host_compiler()
        if not cxx:
            self.skipTest("no host C++ compiler")
        with tempfile.TemporaryDirectory() as d:
            cpp = Path(d) / "contract.cpp"
            cpp.write_text(HARNESS % {"WRITER": writer_source()}, encoding="utf-8")
            exe = Path(d) / "contract.exe"
            cmd = [cxx, "-std=c++20", "-w", "-D_CRT_SECURE_NO_WARNINGS", f"-I{REPO / 'engine' / 'src' / 'prefill'}", f"-I{REPO / 'engine' / 'include'}", str(cpp), "-o", str(exe)]
            b = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(b.returncode, 0, b.stderr[-2000:])
            r = subprocess.run([str(exe), str(Path(d) / "t.txt")], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("v3 writer contract: ok", r.stdout)


if __name__ == "__main__":
    unittest.main()
