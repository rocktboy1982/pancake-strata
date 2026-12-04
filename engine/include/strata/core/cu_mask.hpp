// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/cu_mask.hpp - STRATA_AUX_CU_MASK (opt-in, default off; LEADS.md Part T T17): a compute-unit mask for the side streams of the decode window
// (the streams that run the wait-flag, shared-expert and cs kernels beside the main stream), HIP only.  The value is a hexadecimal number, bit i = CU i
// (hipExtStreamCreateWithCUMask takes 32-bit words, word 0 = CUs 0-31); "0x" and underscores are allowed, at most 96 bits (the RX 7900 XT has 84 CUs).
// Unset, empty, zero or malformed: the streams are made exactly as before.  Pure parsing (no HIP): tests/core/cu_mask_test.cpp.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

/// The words of the mask in `text` (least significant word first), trimmed of leading zero words; empty when `text` is null, empty, all zero
/// or not a hexadecimal number of at most 96 bits.
inline std::vector<uint32_t> parse_cu_mask(const char* text) {
    std::vector<uint32_t> words;
    if (text == nullptr) return words;
    std::string s(text);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) s.pop_back();
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t')) ++b;
    s = s.substr(b);
    if (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s = s.substr(2);
    std::string digits;
    for (char c : s) {
        if (c == '_') continue;
        const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!hex) return {};
        digits.push_back(c);
    }
    if (digits.empty() || digits.size() > 24) return {};   // 24 hex digits = 96 bits
    words.assign(3, 0u);
    for (size_t i = 0; i < digits.size(); ++i) {
        const char c = digits[digits.size() - 1 - i];
        const uint32_t v = (c >= '0' && c <= '9') ? (uint32_t) (c - '0') : (uint32_t) ((c | 0x20) - 'a' + 10);
        words[i / 8] |= v << (4 * (i % 8));
    }
    while (!words.empty() && words.back() == 0u) words.pop_back();
    return words;
}

/// The number of CUs the mask allows (set bits).
inline int cu_mask_count(const std::vector<uint32_t>& words) {
    int n = 0;
    for (uint32_t w : words) for (; w != 0u; w &= w - 1u) ++n;
    return n;
}

}  // namespace strata::core
