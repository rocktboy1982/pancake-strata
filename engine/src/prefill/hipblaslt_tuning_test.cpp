// src/prefill/hipblaslt_tuning_test.cpp - pure CPU unit tests for hipblaslt_tuning.hpp (#6574).
#include "hipblaslt_tuning.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

static int g_fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fails; } } while (0)

int main() {
    using namespace strata::prefill::hipblaslt;

    // parse_cwsr_enable_value
    CHECK(parse_cwsr_enable_value("0\n") == 0);
    CHECK(parse_cwsr_enable_value("  0  ") == 0);
    CHECK(parse_cwsr_enable_value("1\n") == 1);
    CHECK(parse_cwsr_enable_value("-1\n") == 1);
    CHECK(parse_cwsr_enable_value("") == -1);
    CHECK(parse_cwsr_enable_value("abc") == -1);
    CHECK(parse_cwsr_enable_value("0 extra") == -1);

    // cmdline_has_cwsr_disabled
    CHECK(cmdline_has_cwsr_disabled("BOOT_IMAGE=/vmlinuz ro quiet amdgpu.cwsr_enable=0 splash"));
    CHECK(cmdline_has_cwsr_disabled("amdgpu.cwsr_enable=0"));
    CHECK(!cmdline_has_cwsr_disabled("ro quiet amdgpu.cwsr_enable=1"));
    CHECK(!cmdline_has_cwsr_disabled("ro quiet amdgpu.cwsr_enable=01"));
    CHECK(!cmdline_has_cwsr_disabled(""));

    // gfx1103_hipblaslt_cwsr_safe
    CHECK(!gfx1103_hipblaslt_cwsr_safe("gfx1103", true, 1, false));    // Linux gfx1103 with CWSR active -> unsafe
    CHECK(gfx1103_hipblaslt_cwsr_safe("gfx1103", true, 0, false));     // Linux gfx1103 with sysfs cwsr_enable=0 -> safe
    CHECK(gfx1103_hipblaslt_cwsr_safe("gfx1103", true, 1, true));      // Linux gfx1103 with cmdline disable -> safe
    CHECK(gfx1103_hipblaslt_cwsr_safe("gfx1103", true, -1, false));    // unreadable sysfs -> do not falsely block
    CHECK(gfx1103_hipblaslt_cwsr_safe("gfx1103", false, 1, false));    // Windows -> safe (no KFD CWSR)
    CHECK(gfx1103_hipblaslt_cwsr_safe("gfx1151", true, 1, false));     // Strix Halo -> untouched
    CHECK(gfx1103_hipblaslt_cwsr_safe("gfx1100", true, 1, false));     // discrete RDNA3 -> untouched

    // hipblaslt_prelaunch_error
    CHECK(hipblaslt_prelaunch_error(1));   // NOT_INITIALIZED
    CHECK(hipblaslt_prelaunch_error(2));   // ALLOC_FAILED
    CHECK(hipblaslt_prelaunch_error(3));   // INVALID_VALUE
    CHECK(hipblaslt_prelaunch_error(8));   // ARCH_MISMATCH
    CHECK(hipblaslt_prelaunch_error(10));  // NOT_SUPPORTED
    CHECK(!hipblaslt_prelaunch_error(0));  // SUCCESS
    CHECK(!hipblaslt_prelaunch_error(5));  // EXECUTION_FAILED (may have written Y)
    CHECK(!hipblaslt_prelaunch_error(6));  // INTERNAL_ERROR (may have written Y)

    // TuningTable load & closest lookup
    {
        const auto tmp = std::filesystem::temp_directory_path() / "strata_hipblaslt_tuning_test.txt";
        {
            std::ofstream out(tmp);
            out << "# test table\n"
                << "STRATA_HIPBLASLT_TUNING_V1 gfx1103 100200\n"
                << "f16 2560 2560 2560 1024 42\n"
                << "f16 2560 2560 2560 4096 99\n";
        }
        TuningTable tbl;
        std::string err;
        CHECK(tbl.load(tmp.string(), "gfx1103", 100200, err));
        CHECK(tbl.rows().size() == 2);
        const TuningRow* r1 = tbl.closest(InputType::f16, 2560, 2560, 2560, 2000);
        CHECK(r1 != nullptr && r1->solution_id == 42);
        const TuningRow* r2 = tbl.closest(InputType::f16, 2560, 2560, 2560, 3500);
        CHECK(r2 != nullptr && r2->solution_id == 99);
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
    }

    // V3 (hipBLASLt program T2): header with the catalog fingerprints, rows keyed by solution-name hash
    {
        const auto tmp = std::filesystem::temp_directory_path() / "strata_hipblaslt_tuning_test_v3.txt";
        const std::string H = "STRATA_HIPBLASLT_TUNING_V3 gfx1100 100500 cat_bf16=00000000000000aa cat_f16=00000000000000bb\n";
        const std::string S1 = "1111111111111111", K1 = "2222222222222222", A1 = "3333333333333333", A2 = "4444444444444444";
        const auto load = [&](const std::string& body, int version, bool namekey, std::string& err, TuningTable& t) {
            {
                std::ofstream out(tmp, std::ios::binary);
                out << body;
            }
            return t.load(tmp.string(), "gfx1100", version, err, namekey);
        };
        const auto fails = [&](const std::string& body, const char* needle) {
            TuningTable t;
            std::string err;
            return !load(body, 100500, false, err, t) && err.find(needle) != std::string::npos;
        };
        {   // good: 9, 10 and 11 columns, a trailing comment, a leading comment
            TuningTable t;
            std::string err;
            const std::string body = "# a V3 table\n" + H +
                "bf16 10240 2560 10240 8192 971 0 " + S1 + " " + K1 + "   # MT96x96x32\n" +
                "bf16 320 10240 320 8192 969 1024 " + S1 + " " + K1 + " " + A1 + "\n" +
                "f16 1280 2560 1280 4096 970 4096 " + S1 + " " + K1 + " " + A1 + " " + A2 + "  # two alternates\n";
            CHECK(load(body, 100500, false, err, t));
            CHECK(t.format_version() == 3);
            CHECK(t.rows().size() == 3);
            CHECK(t.catalog_fingerprint(InputType::bf16) == 0xaaull && t.catalog_fingerprint(InputType::f16) == 0xbbull);
            const TuningRow* r = t.closest(InputType::bf16, 10240, 2560, 10240, 8000);
            CHECK(r != nullptr && r->solution_id == 971 && r->has_names && r->ws_bytes == 0 && r->sol_hash == 0x1111111111111111ull &&
                  r->kern_hash == 0x2222222222222222ull && r->alt[0] == 0 && r->alt[1] == 0);
            r = t.closest(InputType::bf16, 320, 10240, 320, 4096);
            CHECK(r != nullptr && r->solution_id == 969 && r->ws_bytes == 1024 && r->alt[0] == 0x3333333333333333ull && r->alt[1] == 0);
            r = t.closest(InputType::f16, 1280, 2560, 1280, 4096);
            CHECK(r != nullptr && r->solution_id == 970 && r->ws_bytes == 4096 && r->alt[1] == 0x4444444444444444ull);
            CHECK(t.closest(InputType::bf16, 1, 2, 3, 4) == nullptr);   // closest() unchanged: an exact (type, n, k, ldy) match is still required
        }
        // header: 4 tokens, 6 tokens, a cat_ missing, wrong order, bad hash width, V1/V2 headers still exactly 3 tokens
        CHECK(fails("STRATA_HIPBLASLT_TUNING_V3 gfx1100 100500 cat_bf16=00000000000000aa\n", "invalid tuning header"));
        CHECK(fails("STRATA_HIPBLASLT_TUNING_V3 gfx1100 100500 cat_bf16=00000000000000aa cat_f16=00000000000000bb extra\n", "invalid tuning header"));
        CHECK(fails("STRATA_HIPBLASLT_TUNING_V3 gfx1100 100500\n", "invalid tuning header"));
        CHECK(fails("STRATA_HIPBLASLT_TUNING_V3 gfx1100 100500 cat_f16=00000000000000bb cat_bf16=00000000000000aa\n", "invalid tuning header"));
        CHECK(fails("STRATA_HIPBLASLT_TUNING_V3 gfx1100 100500 cat_bf16=00000000000000a cat_f16=00000000000000bb\n", "invalid tuning header"));
        CHECK(fails("STRATA_HIPBLASLT_TUNING_V3 gfx1100 100500 cat_bf16=00000000000000aa cat_f16=zz00000000000000\n", "invalid tuning header"));
        CHECK(fails("STRATA_HIPBLASLT_TUNING_V2 gfx1100 100500 cat_bf16=00000000000000aa cat_f16=00000000000000bb\n", "invalid tuning header"));
        CHECK(fails("STRATA_HIPBLASLT_TUNING_V1 gfx1100 100500 extra\n", "invalid tuning header"));
        // rows: 8 columns, 12 columns, bad hash width, non-hex hash, negative workspace, a V1-style row in a V3 table, duplicate key
        CHECK(fails(H + "bf16 320 10240 320 8192 969 0 " + S1 + "\n", "invalid tuning row"));
        CHECK(fails(H + "bf16 320 10240 320 8192 969 0 " + S1 + " " + K1 + " " + A1 + " " + A2 + " " + A2 + "\n", "invalid tuning row"));
        CHECK(fails(H + "bf16 320 10240 320 8192 969 0 111111111111111 " + K1 + "\n", "invalid tuning row"));
        CHECK(fails(H + "bf16 320 10240 320 8192 969 0 " + S1 + " 22222222222222222\n", "invalid tuning row"));
        CHECK(fails(H + "bf16 320 10240 320 8192 969 0 " + S1 + " " + K1 + " 33333333333333g3\n", "invalid tuning row"));
        CHECK(fails(H + "bf16 320 10240 320 8192 969 -1 " + S1 + " " + K1 + "\n", "invalid tuning row"));
        CHECK(fails(H + "bf16 320 10240 320 8192 969\n", "invalid tuning row"));
        CHECK(fails(H + "bf16 320 10240 320 8192 969 0 " + S1 + " " + K1 + "\nbf16 320 10240 320 8192 970 0 " + S1 + " " + K1 + "\n", "duplicate tuning key"));
        // the version rule: a V3 table of another version needs STRATA_HIPBLASLT_NAMEKEY=1 and both versions >= 100500
        {
            const std::string body = H + "bf16 320 10240 320 8192 969 0 " + S1 + " " + K1 + "\n";
            TuningTable t1, t2, t3, t4;
            std::string e1, e2, e3, e4;
            CHECK(!load(body, 100501, false, e1, t1) && e1.find("version mismatch") != std::string::npos);   // like V1 without the switch
            CHECK(load(body, 100501, true, e2, t2) && t2.version() == 100500);
            CHECK(!load(body, 100401, true, e3, t3) && e3.find("version mismatch") != std::string::npos);    // below 100500: never
            CHECK(load(body, 100500, false, e4, t4));                                                         // same version: always
            // the V2 rule is unchanged: V2 crosses versions >= 100500 without the switch, V1 never
            const std::string v2 = "STRATA_HIPBLASLT_TUNING_V2 gfx1100 100500\nbf16 320 10240 320 8192 969 kernelname\n";
            const std::string v1 = "STRATA_HIPBLASLT_TUNING_V1 gfx1100 100500\nbf16 320 10240 320 8192 969\n";
            TuningTable t5, t6, t7;
            std::string e5, e6, e7;
            CHECK(load(v2, 100501, false, e5, t5) && t5.format_version() == 2 && !t5.rows()[0].has_names && t5.rows()[0].sol_hash == 0);
            CHECK(!load(v1, 100501, true, e6, t6) && e6.find("version mismatch") != std::string::npos);
            CHECK(load(v1, 100500, false, e7, t7) && t7.format_version() == 1 && t7.catalog_fingerprint(InputType::bf16) == 0);
        }
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
    }

    if (g_fails == 0) std::printf("hipblaslt_tuning_test: ok\n");
    return g_fails == 0 ? 0 : 1;
}
