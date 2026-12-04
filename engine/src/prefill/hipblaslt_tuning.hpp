#pragma once

#include "hipblaslt_names.hpp"

#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace strata::prefill::hipblaslt {

enum class InputType : uint8_t { f16, bf16 };

struct TuningRow {
    InputType type = InputType::bf16;
    int n = 0;
    int k = 0;
    int ldy = 0;
    int t_bucket = 0;
    int solution_id = -1;
    std::string kernel_name;   ///< V2 (ROCm 10.2+ hipBLASLt >= 100500): stable getAlgoName() kernel identifier
    // V3 (STRATA_HIPBLASLT_NAMEKEY, hipblaslt_names.hpp): the row is keyed by the SOLUTION name hash; 0 in a hash = absent.
    size_t ws_bytes = 0;       ///< workspace the solution needed at tuning time
    uint64_t sol_hash = 0;     ///< FNV-1a 64 of getSolutionNameFromAlgo
    uint64_t kern_hash = 0;    ///< FNV-1a 64 of getKernelNameFromAlgo (report only)
    uint64_t alt[2] = {0, 0};  ///< solution-name hashes of the ranked fallbacks
    bool has_names = false;    ///< true for a V3 row
};

class TuningTable {
public:
    /// `namekey` (STRATA_HIPBLASLT_NAMEKEY): a V3 table of another hipBLASLt version >= 100500 is accepted (rows are keyed by name, not index);
    /// without it a V3 table is checked exactly like V1 (same version only).
    bool load(const std::string& path, const std::string& expected_arch, int expected_version, std::string& err, bool namekey = false) {
        std::ifstream input(path);
        if (!input) {
            err = "cannot open tuning file";
            return false;
        }

        bool saw_header = false;
        int format_v = 1;
        std::string line;
        size_t line_number = 0;
        while (std::getline(input, line)) {
            ++line_number;
            const auto first = line.find_first_not_of(" \t\r\n");
            if (first == std::string::npos || line[first] == '#') continue;

            std::istringstream row(line.substr(first));
            if (!saw_header) {
                std::string magic;
                std::string arch;
                int version = 0;
                std::string extra;
                std::string cat_a, cat_b;
                if (!(row >> magic >> arch >> version) ||
                    (magic != "STRATA_HIPBLASLT_TUNING_V1" && magic != "STRATA_HIPBLASLT_TUNING_V2" &&
                     magic != "STRATA_HIPBLASLT_TUNING_V3")) {
                    err = "invalid tuning header at line " + std::to_string(line_number);
                    return false;
                }
                if (magic == "STRATA_HIPBLASLT_TUNING_V3") {
                    // V3: exactly 5 tokens: magic arch version cat_bf16=<hex16> cat_f16=<hex16>
                    uint64_t cb = 0, cf = 0;
                    if (!(row >> cat_a >> cat_b) || (row >> extra) || cat_a.rfind("cat_bf16=", 0) != 0 ||
                        cat_b.rfind("cat_f16=", 0) != 0 || !parse_hash16(cat_a.substr(9), cb) || !parse_hash16(cat_b.substr(8), cf)) {
                        err = "invalid tuning header at line " + std::to_string(line_number) +
                              " (V3 needs cat_bf16=<16 hex> cat_f16=<16 hex>)";
                        return false;
                    }
                    cat_bf16_ = cb;
                    cat_f16_ = cf;
                } else if (row >> extra) {
                    err = "invalid tuning header at line " + std::to_string(line_number);
                    return false;
                }
                format_v = (magic == "STRATA_HIPBLASLT_TUNING_V3") ? 3 : (magic == "STRATA_HIPBLASLT_TUNING_V2") ? 2 : 1;
                // A table's solution IDs are scoped to its architecture FAMILY:
                // gfx1200/gfx1201 (RDNA4), gfx1100/gfx1101/gfx1102 (RDNA3), and gfx1150..gfx1153 (RDNA3.5).
                // V1 numeric solution IDs require an exact hipBLASLt version match; V2 carries getAlgoName()
                // kernel names, which ROCm 10.2.0 (hipBLASLt 1.5.0 = 100500) guarantees stable across >= 100500.
                const auto is_rdna4 = [](const std::string& a) { return a == "gfx1200" || a == "gfx1201"; };
                const auto is_rdna3 = [](const std::string& a) {
                    return a == "gfx1100" || a == "gfx1101" || a == "gfx1102";
                };
                const auto is_rdna35 = [](const std::string& a) {
                    return a == "gfx1150" || a == "gfx1151" || a == "gfx1152" || a == "gfx1153";
                };
                if (arch != expected_arch &&
                    !(is_rdna4(arch) && is_rdna4(expected_arch)) &&
                    !(is_rdna3(arch) && is_rdna3(expected_arch)) &&
                    !(is_rdna35(arch) && is_rdna35(expected_arch))) {
                    err = "tuning architecture mismatch: file=" + arch + " runtime=" + expected_arch;
                    return false;
                }
                const bool v2_cross_ok = (format_v == 2 && version >= 100500 && expected_version >= 100500) ||
                                         (format_v == 3 && namekey && version >= 100500 && expected_version >= 100500);
                if (version != expected_version && !v2_cross_ok) {
                    err = "hipBLASLt version mismatch: file=" + std::to_string(version) +
                          " runtime=" + std::to_string(expected_version);
                    return false;
                }
                arch_ = std::move(arch);
                version_ = version;
                format_version_ = format_v;
                saw_header = true;
                continue;
            }

            std::string type_name;
            int n = 0, k = 0, ldy = 0, t_bucket = 0, solution_id = -1;
            std::string kname, extra;
            TuningRow v3;
            bool have_cols = false;
            if (format_v == 3) {
                // <dtype> N K ldy T solution_id ws_bytes sol_hash16 kern_hash16 [alt1_hash16 [alt2_hash16]]   # comment
                std::string body = line.substr(first);
                const auto hash_pos = body.find('#');
                if (hash_pos != std::string::npos) body.resize(hash_pos);
                std::istringstream cols(body);
                long long ws = -1;
                std::string sh, kh, a1, a2, more;
                have_cols = static_cast<bool>(cols >> type_name >> n >> k >> ldy >> t_bucket >> solution_id >> ws >> sh >> kh) && ws >= 0 &&
                            parse_hash16(sh, v3.sol_hash) && parse_hash16(kh, v3.kern_hash);
                if (have_cols && (cols >> a1)) {
                    have_cols = parse_hash16(a1, v3.alt[0]);
                    if (have_cols && (cols >> a2)) have_cols = parse_hash16(a2, v3.alt[1]);
                    if (have_cols && (cols >> more)) have_cols = false;
                }
                v3.ws_bytes = (size_t) (ws < 0 ? 0 : ws);
                v3.has_names = true;
            } else {
                have_cols = (format_v == 2)
                                ? (static_cast<bool>(row >> type_name >> n >> k >> ldy >> t_bucket >> solution_id >> kname) &&
                                   !(row >> extra) && !kname.empty())
                                : (static_cast<bool>(row >> type_name >> n >> k >> ldy >> t_bucket >> solution_id) &&
                                   !(row >> extra));
            }
            if (!have_cols ||
                (type_name != "f16" && type_name != "bf16") || n <= 0 || k <= 0 || ldy < n || t_bucket <= 0 ||
                solution_id < 0) {
                err = "invalid tuning row at line " + std::to_string(line_number);
                return false;
            }
            TuningRow parsed = v3;
            parsed.type = type_name == "f16" ? InputType::f16 : InputType::bf16;
            parsed.n = n;
            parsed.k = k;
            parsed.ldy = ldy;
            parsed.t_bucket = t_bucket;
            parsed.solution_id = solution_id;
            parsed.kernel_name = std::move(kname);
            for (const auto& existing : rows_) {
                if (existing.type == parsed.type && existing.n == parsed.n && existing.k == parsed.k &&
                    existing.ldy == parsed.ldy && existing.t_bucket == parsed.t_bucket) {
                    err = "duplicate tuning key at line " + std::to_string(line_number);
                    return false;
                }
            }
            rows_.push_back(parsed);
        }
        if (!saw_header) {
            err = "tuning file has no header";
            return false;
        }
        return true;
    }

    const TuningRow* closest(InputType type, int n, int k, int ldy, int t) const {
        const TuningRow* best = nullptr;
        int64_t best_distance = std::numeric_limits<int64_t>::max();
        for (const auto& row : rows_) {
            if (row.type != type || row.n != n || row.k != k || row.ldy != ldy) continue;
            const int64_t distance = row.t_bucket >= t ? int64_t(row.t_bucket) - t : int64_t(t) - row.t_bucket;
            if (distance < best_distance ||
                (distance == best_distance && (!best || row.t_bucket < best->t_bucket))) {
                best = &row;
                best_distance = distance;
            }
        }
        return best;
    }

    const std::vector<TuningRow>& rows() const { return rows_; }
    const std::string& arch() const { return arch_; }
    int version() const { return version_; }
    int format_version() const { return format_version_; }
    /// V3 header fingerprint of the solution catalog (hipblaslt_names.hpp catalog_hash) for the dtype; 0 for a V1 / V2 table.
    uint64_t catalog_fingerprint(InputType type) const { return type == InputType::bf16 ? cat_bf16_ : cat_f16_; }

private:
    uint64_t cat_bf16_ = 0;
    uint64_t cat_f16_ = 0;
    std::string arch_;
    int version_ = 0;
    int format_version_ = 1;
    std::vector<TuningRow> rows_;
};

/// Parse `/sys/module/amdgpu/parameters/cwsr_enable`: returns 0 when explicitly disabled ("0"), 1 when enabled
/// (non-zero integer such as "1" or "-1"), or -1 when empty/unparseable.
inline int parse_cwsr_enable_value(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return -1;
    const auto last = text.find_last_not_of(" \t\r\n");
    const std::string tok = text.substr(first, last - first + 1);
    std::istringstream is(tok);
    int v = 0;
    char extra = 0;
    if (!(is >> v) || (is >> extra)) return -1;
    return v == 0 ? 0 : 1;
}

/// True when kernel cmdline contains the exact parameter token `amdgpu.cwsr_enable=0`.
inline bool cmdline_has_cwsr_disabled(const std::string& cmdline) {
    std::istringstream is(cmdline);
    std::string tok;
    while (is >> tok) {
        if (tok == "amdgpu.cwsr_enable=0") return true;
    }
    return false;
}

/// #6574 / #6132: On Linux gfx1103 (Radeon 780M), enabling hipBLASLt tuning tables while amdgpu CWSR is active
/// (`cwsr_enable != 0`) can trigger KFD/MES `REMOVE_QUEUE` warm-up crashes. Returns false only on Linux gfx1103
/// when `cwsr_enable` is known non-zero and `amdgpu.cwsr_enable=0` is absent from `/proc/cmdline`.
inline bool gfx1103_hipblaslt_cwsr_safe(const std::string& arch, bool linux_os, int cwsr_enable,
                                        bool cmdline_disabled) {
    if (!linux_os || arch != "gfx1103") return true;
    if (cmdline_disabled || cwsr_enable == 0) return true;
    return cwsr_enable < 0;   // unreadable sysfs: do not falsely block
}

/// hipBLAS status codes that fail before launching a kernel on the device (safe to fall back to plain hipBLAS even
/// when `beta != 0`, since the output buffer `Y` has not been modified).
/// Values match `hipblasStatus_t`: 1=NOT_INITIALIZED, 2=ALLOC_FAILED, 3=INVALID_VALUE, 4=MAPPING_ERROR,
/// 8=ARCH_MISMATCH, 10=NOT_SUPPORTED.
inline bool hipblaslt_prelaunch_error(int status) {
    return status == 1 || status == 2 || status == 3 || status == 4 || status == 8 || status == 10;
}

}  // namespace strata::prefill::hipblaslt
