// include/strata/platform/mem_pressure.hpp - the conversation cache under memory pressure (Linux PSI), two switches, both off by
// default.
//
// The kernel publishes how long tasks waited for memory (PSI), system wide in /proc/pressure/memory and per cgroup in
// <group>/memory.pressure:
//     some avg10=1.23 avg60=0.40 avg300=0.10 total=123456
// `some avg10` is the percent of the last ten seconds in which at least one task waited.  The RAM gate of a park asks how much
// memory is available; a machine can have enough of that by count and still stall on reclaim, which is what systemd-oomd ends a
// session for.  The larger figure of the two files (the system's and this process's cgroup) decides:
//
//   STRATA_PSI_PARK_PCT=<pct>   while `some avg10` is at or above it, a finished conversation is not parked in RAM (its next turn
//                               reads the prompt again; the answer is the same)
//   STRATA_PSI_SHED=<pct>       at the start of each request, while `some avg10` is at or above it, the parked conversation used
//                               longest ago is dropped - one per request, because avg10 lags behind what the drop gave back
//
// Unset, empty, not a number, 0, negative or over 100: off.  Not Linux, or no PSI file: nothing happens (the start line says so).
// The idea of the shed rule and the name STRATA_PSI_SHED are from Speedy C4 (DevDock-AI/Speedy 0.3.0, commit 0ccf981153 of 2026-11-01, MIT then,
// include/strata/core/memory_pressure.hpp), after the idea of Basalt PR #113.  The code is our own: compared on 2027-01-03, no line of
// substance is the same.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace strata::platform {

/// `some avg10` of one PSI file's text, percent.  nullopt when there is no well-formed `some` line.
inline std::optional<double> psi_some_avg10(const std::string& text) {
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream words(line);
        std::string word;
        if (!(words >> word) || word != "some") continue;
        while (words >> word) {
            if (word.rfind("avg10=", 0) != 0) continue;
            const std::string figure = word.substr(6);
            char* end = nullptr;
            const double v = std::strtod(figure.c_str(), &end);
            if (end == figure.c_str() || *end != '\0' || !(v >= 0.0)) return std::nullopt;
            return v;
        }
        return std::nullopt;
    }
    return std::nullopt;
}

/// The memory.pressure file of this process's cgroup (v2), from the text of /proc/self/cgroup ("0::/path").  Empty when the
/// process has no v2 group.
inline std::string cgroup_memory_pressure_path(const std::string& self_cgroup_text, const std::string& cgroup_root) {
    std::istringstream in(self_cgroup_text);
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("0::", 0) != 0) continue;
        std::string path = line.substr(3);
        while (!path.empty() && (path.back() == '\r' || path.back() == ' ')) path.pop_back();
        if (path.empty() || path[0] != '/') return std::string();
        return cgroup_root + (path == "/" ? std::string() : path) + "/memory.pressure";
    }
    return std::string();
}

/// A switch's percentage: in (0, 100], else 0 (off).
inline double pressure_percent(const char* v) {
    if (v == nullptr || v[0] == '\0') return 0.0;
    char* end = nullptr;
    const double pct = std::strtod(v, &end);
    return end != v && *end == '\0' && pct > 0.0 && pct <= 100.0 ? pct : 0.0;
}

/// The rule of both switches: on, and the pressure at or above the figure.
inline bool pressure_trips(double avg10, double pct) { return pct > 0.0 && avg10 >= pct; }

/// The two switches and the files they look at.  Used by the serve loop's one thread.
class ConversationPressure {
public:
    struct Paths {
        std::string system = "/proc/pressure/memory";
        std::string self_cgroup = "/proc/self/cgroup";
        std::string cgroup_root = "/sys/fs/cgroup";
    };

    ConversationPressure() : ConversationPressure(std::getenv("STRATA_PSI_PARK_PCT"), std::getenv("STRATA_PSI_SHED"), Paths{}) {}
    ConversationPressure(const char* park_pct, const char* shed_pct, const Paths& paths)
        : park_(pressure_percent(park_pct)), shed_(pressure_percent(shed_pct)) {
        if (park_ <= 0.0 && shed_ <= 0.0) return;   // both off: no file is opened, nothing is said
        std::string text;
        if (read(paths.system, text) && psi_some_avg10(text)) sources_.push_back({"system", paths.system});
        if (read(paths.self_cgroup, text)) {
            const std::string at = cgroup_memory_pressure_path(text, paths.cgroup_root);
            if (!at.empty() && read(at, text) && psi_some_avg10(text)) sources_.push_back({"cgroup", at});
        }
        const char* const where = usable() ? "" : " - no PSI file can be read here, so it does nothing";
        if (park_ > 0.0)
            std::fprintf(stderr, "strata serve: STRATA_PSI_PARK_PCT=%g: no conversation is parked in RAM while memory pressure "
                                 "(some avg10) is at or above it%s\n", park_, where);
        if (shed_ > 0.0)
            std::fprintf(stderr, "strata serve: STRATA_PSI_SHED=%g: a request that starts while memory pressure (some avg10) is at or "
                                 "above it drops the oldest parked conversation%s\n", shed_, where);
    }

    bool usable() const { return !sources_.empty(); }
    /// True while a park must be skipped / a parked conversation must go; `why` then says the figures.
    bool blocks_parking(std::string& why) const { return trips(park_, why); }
    bool sheds(std::string& why) const { return trips(shed_, why); }

private:
    static bool read(const std::string& path, std::string& out) {
#if defined(__linux__)
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        std::ostringstream all;
        all << f.rdbuf();
        out = all.str();
        return true;
#else
        (void) path; (void) out;
        return false;
#endif
    }
    bool trips(double pct, std::string& why) const {
        if (pct <= 0.0) return false;
        double top = -1.0;
        std::string figures;
        for (const auto& [label, path] : sources_) {
            std::string text;
            if (!read(path, text)) continue;
            const auto v = psi_some_avg10(text);
            if (!v) continue;
            char one[64];
            std::snprintf(one, sizeof one, "%s%s %.1f%%", figures.empty() ? "" : " / ", label.c_str(), *v);
            figures += one;
            if (*v > top) top = *v;
        }
        if (!pressure_trips(top, pct)) return false;
        char limit[48];
        std::snprintf(limit, sizeof limit, ", limit %g%%", pct);
        why = "memory pressure, some avg10: " + figures + limit;
        return true;
    }

    double park_ = 0.0, shed_ = 0.0;
    std::vector<std::pair<std::string, std::string>> sources_;   // label, file
};

}  // namespace strata::platform
