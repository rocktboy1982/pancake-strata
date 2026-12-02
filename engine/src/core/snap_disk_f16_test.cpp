// LEADS.md S6, STRATA_SNAP_STATE_F16_DISK: the disk image stores a checkpoint's GDN state as the compact FP16 blob and reads it back
// widened.  CPU only, no model.  `snap_disk_f16_test on`: the file is smaller by about half of the GDN bytes, the state read back is
// exactly the FP16-rounded original (the numbers STRATA_SNAP_STATE_F16's restore rounding gives), everything else is equal, a
// state of a size that is not a multiple of 4 is written raw.  `snap_disk_f16_test off`: byte-identical raw write, exact round trip.
#include "strata/core/conversation_file.hpp"
#include "strata/core/gdn_state_f16.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

using namespace strata::core;
namespace fs = std::filesystem;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
void set_env(const char* n, const char* v) {
#ifdef _WIN32
    _putenv_s(n, v);
#else
    setenv(n, v, 1);
#endif
}
std::vector<uint8_t> floats(size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, scale);
    std::vector<uint8_t> v(n * 4);
    for (size_t i = 0; i < n; ++i) {
        float f = nd(rng);
        if (i % 97 == 0) f = 0.f;
        if (i % 1013 == 5) f *= 1e-6f;   // subnormal / tiny range of the half
        std::memcpy(v.data() + 4 * i, &f, 4);
    }
    return v;
}
ConversationCheckpoint ckpt(size_t tokens, size_t gdn_floats, uint32_t seed) {
    ConversationCheckpoint c;
    for (size_t i = 0; i < tokens; ++i) c.ids.push_back(int32_t(1000 + i));
    c.imgs = {{3, 0x1234567890abcdefull ^ seed}};
    c.gdn = floats(gdn_floats, seed, 2.0f);
    c.ple = std::vector<uint8_t>(77, uint8_t(seed));
    c.tails = std::vector<uint8_t>(301, uint8_t(seed + 1));
    c.dead = std::vector<uint8_t>(64, uint8_t(seed + 2));
    c.block_pos = std::vector<uint8_t>(8, uint8_t(seed + 3));
    c.used = 42 + seed;
    return c;
}
}  // namespace

int main(int argc, char** argv) {
    const bool on = argc > 1 && std::strcmp(argv[1], "on") == 0;
    set_env("STRATA_SNAP_STATE_F16_DISK", on ? "1" : "0");
    const fs::path dir = fs::temp_directory_path() / ("strata-snapf16-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    const SessionFileIdentity id{0x1111222233334444ull, 0x5555666677778888ull};
    SavedConversation s;
    for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = int64_t(100 + i);
    s.layer_lo = 0; s.layer_hi = 48; s.cvec = false;
    s.live = ckpt(1000, 100000, 1);
    s.checkpoints.push_back(ckpt(10, 100000, 2));
    s.checkpoints.push_back(ckpt(500, 4099 / 4, 3));
    s.checkpoints.push_back(ckpt(7, 1, 4));
    s.checkpoints.back().gdn.push_back(0x5a);   // 5 bytes: not a multiple of 4, must be written raw
    SessionFileIdentity id2 = id;
    size_t raw_total = 0;
    raw_total += s.live.gdn.size();
    for (const auto& c : s.checkpoints) raw_total += c.gdn.size();
    size_t written = 0;
    std::string error;
    const fs::path p = dir / "a.bin";
    check(session_file_write(p.string(), s, id2, written, error), "write succeeds");
    SavedConversation back;
    size_t read = 0;
    check(session_file_read(p.string(), id2, back, read, error), "read succeeds");
    check(back.checkpoints.size() == s.checkpoints.size(), "same checkpoint count");
    auto expect_gdn = [&](const ConversationCheckpoint& c) {
        std::vector<uint8_t> e = c.gdn;
        if (on && e.size() % 4 == 0) gdn_f16::round_bytes_inplace(e.data(), e.size());
        return e;
    };
    auto same_rest = [&](const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
        return a.ids == b.ids && a.imgs == b.imgs && a.ple == b.ple && a.tails == b.tails && a.dead == b.dead &&
               a.block_pos == b.block_pos && a.used == b.used;
    };
    check(back.live.gdn == expect_gdn(s.live) && same_rest(back.live, s.live), on ? "live: GDN = FP16 rounded original" : "live: exact");
    for (size_t i = 0; i < s.checkpoints.size(); ++i)
        check(back.checkpoints[i].gdn == expect_gdn(s.checkpoints[i]) && same_rest(back.checkpoints[i], s.checkpoints[i]), "checkpoint round trip");
    if (on) {
        check(written < raw_total * 6 / 10 + 20000, "file size about half the GDN bytes");
        // the widened state is within the stored bound per value
        for (size_t i = 0; i < s.live.gdn.size() / 4; ++i) {
            float a, b;
            std::memcpy(&a, s.live.gdn.data() + 4 * i, 4);
            std::memcpy(&b, back.live.gdn.data() + 4 * i, 4);
            check(std::fabs((double) a - (double) b) <= gdn_f16::roundtrip_bound(a), "per-value bound 2^-11");
        }
    } else {
        check(written > raw_total, "off: raw FP32 state stored");
    }
    fs::remove_all(dir);
    std::printf("snap_disk_f16_test %s: %d checks passed (file %zu bytes)\n", on ? "on" : "off", checks, written);
    return 0;
}
