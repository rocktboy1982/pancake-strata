// tests/core/token_mask_test.cpp - core/token_mask.hpp: the server's answers to MV (GEN mask=2) and to MQ (no GPU).
#include "strata/core/token_mask.hpp"

#include <cstdio>

using namespace strata::core;

static int failed = 0;
static void check(bool ok, const char* what) {
    if (!ok) { ++failed; std::fprintf(stderr, "FAILED: %s\n", what); }
}

int main() {
    std::vector<uint32_t> words;
    std::string err;
    int row = 7;
    check(mask_parse_check("MO", 3, row, words, err) && row == -1 && words.empty(), "all tokens stand");
    // bits 0 and 33: the words 1 and 2, little-endian
    check(mask_parse_check("MR 2 AQAAAAIAAAA=", 3, row, words, err) && row == 2 && words == std::vector<uint32_t>({1u, 2u}), "a row and its mask");
    check(mask_allows(words.data(), 2, 0) && mask_allows(words.data(), 2, 33) && !mask_allows(words.data(), 2, 1) && !mask_allows(words.data(), 2, 64),
          "the mask's tokens");
    for (const char* bad : {"", "MF", "MR", "MR 1", "MR 1 ", "MR x AQAAAA==", "MR -1 AQAAAA==", "MR 3 AQAAAA==", "MR 1 AQA", "MR 1 %%%%", "MK AQAAAA=="})
        check(!mask_parse_check(bad, 3, row, words, err) && row == -1 && !err.empty(), bad);
    bool masked = false;
    int rows = 0;
    std::vector<int32_t> cut;
    check(mask_parse_reply_rows("MKN 2 AQAAAA== AgAAAA==", masked, rows, words, cut, err) && masked && rows == 2 && words == std::vector<uint32_t>({1u, 2u}),
          "the answer to MQ is read as before");
    if (failed == 0) std::printf("token_mask_test: ok\n");
    return failed != 0;
}
