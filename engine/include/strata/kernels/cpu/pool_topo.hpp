// pool_topo.hpp: STRATA_CPU_PIN_TOPO=1 (default off), the worker order of the CPU expert pool by physical core and L3 (CCD).
//
// One worker per physical core (the SMT siblings are skipped, as the pool already does), the cores sorted by (L3 id, package,
// core id) so a pool smaller than the CPU fills one CCD before it starts the next, whatever the BIOS's logical numbering is
// (on a 5950X the L3 of cpu 0-7 is 0 and of 8-15 is 1 in the usual numbering, but an interleaved numbering exists).
// Linux sysfs only (/sys/devices/system/cpu/cpu<N>/topology/{physical_package_id,core_id} and cache/index3/id).  Anything
// that is not readable gives an EMPTY plan and a reason: the pool then keeps its own placement, nothing is pinned differently.
//
// Idea from RandoTeam/4gbVramStrata be70f13314 (Workers::pin_to_topology) and MAHDI-AQ/Strata-AGX 167a4b159c
// (STRATA_HOST_CCD0_AFFINITY).  Pure functions: the root path is a parameter, so the unit test reads synthetic trees.
#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels::cpu {

struct TopoCpu {
    int cpu = -1;
    long pkg = -1;
    long core = -1;
    long l3 = -1;   // -1: cache/index3/id is not readable
};

struct TopoPlan {
    std::vector<int> cpus;       // one logical CPU per physical core, sorted by (l3, package, core); empty: no plan
    std::vector<long> l3_of;     // l3_of[i]: the L3 id of cpus[i] (-1 when unknown)
    int physical_cores = 0;
    int smt_skipped = 0;         // allowed logical CPUs that share a core with an earlier one
    int l3_groups = 0;           // distinct L3 ids (1 when the L3 ids are unknown)
    bool l3_known = false;
    std::string why;             // set when `cpus` is empty
};

// the first line of a sysfs file as a number; false when the file is missing or not a number
inline bool topo_read_long(const std::string& path, long& out) {
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return false;
    long v = 0;
    const bool ok = std::fscanf(f, "%ld", &v) == 1;
    std::fclose(f);
    if (ok) out = v;
    return ok;
}

// root is "/sys/devices/system/cpu" (or a synthetic tree); allowed: the logical CPUs the process may use, any order
inline std::vector<TopoCpu> topo_read_sysfs(const std::string& root, const std::vector<int>& allowed, bool* complete = nullptr) {
    std::vector<TopoCpu> out;
    bool all = true;
    for (int c : allowed) {
        TopoCpu t;
        t.cpu = c;
        const std::string base = root + "/cpu" + std::to_string(c);
        long v = 0;
        if (topo_read_long(base + "/topology/physical_package_id", v)) t.pkg = v;
        if (topo_read_long(base + "/topology/core_id", v)) t.core = v;
        if (topo_read_long(base + "/cache/index3/id", v)) t.l3 = v;
        if (t.pkg < 0 || t.core < 0) all = false;
        out.push_back(t);
    }
    if (complete) *complete = all;
    return out;
}

// the plan from the records: the lowest allowed CPU of every (package, core) is its worker CPU
inline TopoPlan topo_plan(std::vector<TopoCpu> recs) {
    TopoPlan plan;
    if (recs.empty()) {
        plan.why = "no allowed CPU";
        return plan;
    }
    for (const TopoCpu& r : recs)
        if (r.pkg < 0 || r.core < 0) {
            plan.why = "cpu" + std::to_string(r.cpu) + " has no readable topology/physical_package_id or core_id";
            return plan;
        }
    std::sort(recs.begin(), recs.end(), [](const TopoCpu& a, const TopoCpu& b) { return a.cpu < b.cpu; });
    std::vector<TopoCpu> phys;
    std::map<std::pair<long, long>, size_t> seen;
    for (const TopoCpu& r : recs) {
        const auto key = std::make_pair(r.pkg, r.core);
        const auto it = seen.find(key);
        if (it == seen.end()) {
            seen[key] = phys.size();
            phys.push_back(r);
        } else {
            ++plan.smt_skipped;
            // a core whose first sibling has no L3 id but a later one has: take the id
            if (phys[it->second].l3 < 0 && r.l3 >= 0) phys[it->second].l3 = r.l3;
        }
    }
    // L3 ids known for every physical core, else for none (a half-known tree would sort the unknown ones first)
    plan.l3_known = std::all_of(phys.begin(), phys.end(), [](const TopoCpu& t) { return t.l3 >= 0; });
    if (!plan.l3_known)
        for (TopoCpu& t : phys) t.l3 = -1;
    std::stable_sort(phys.begin(), phys.end(), [](const TopoCpu& a, const TopoCpu& b) {
        if (a.l3 != b.l3) return a.l3 < b.l3;
        if (a.pkg != b.pkg) return a.pkg < b.pkg;
        return a.core < b.core;
    });
    long last = -2;
    for (const TopoCpu& t : phys) {
        plan.cpus.push_back(t.cpu);
        plan.l3_of.push_back(t.l3);
        if (t.l3 != last) ++plan.l3_groups;
        last = t.l3;
    }
    plan.physical_cores = (int) phys.size();
    if (plan.l3_groups < 1) plan.l3_groups = 1;
    return plan;
}

inline TopoPlan topo_plan_sysfs(const std::string& root, const std::vector<int>& allowed) {
    bool complete = true;
    std::vector<TopoCpu> recs = topo_read_sysfs(root, allowed, &complete);
    return topo_plan(std::move(recs));
}

// STRATA_CPU_PIN_TOPO: "1" only (as the other pool switches)
inline bool topo_pin_switch(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

// the startup proof line
inline std::string topo_proof_line(const TopoPlan& p) {
    if (p.cpus.empty()) return "strata cpu pool: STRATA_CPU_PIN_TOPO=1: no topology plan (" + p.why + "), the pool keeps its own placement";
    std::string s = "strata cpu pool: STRATA_CPU_PIN_TOPO=1: " + std::to_string(p.physical_cores) + " physical cores, " +
                    std::to_string(p.smt_skipped) + " SMT siblings skipped, " + std::to_string(p.l3_groups) + " L3 group" +
                    (p.l3_groups == 1 ? "" : "s") + (p.l3_known ? "" : " (L3 ids unreadable)") + ", worker order by (L3, package, core):";
    for (size_t i = 0; i < p.cpus.size(); ++i) {
        if (i > 0 && i < p.cpus.size() && p.l3_of[i] != p.l3_of[i - 1]) s += " |";
        s += " " + std::to_string(p.cpus[i]);
    }
    return s;
}

// the counter line: the first n_workers entries of the worker list (host core already taken off) per L3 id
inline std::string topo_counter_line(const TopoPlan& p, const std::vector<int>& worker_cores, int n_workers) {
    if (p.cpus.empty()) return "  expert pool topo pin: off (" + p.why + ")";
    std::map<long, int> per;
    int unknown = 0;
    for (int i = 0; i < n_workers && i < (int) worker_cores.size(); ++i) {
        const auto it = std::find(p.cpus.begin(), p.cpus.end(), worker_cores[(size_t) i]);
        if (it == p.cpus.end()) { ++unknown; continue; }
        ++per[p.l3_of[(size_t) (it - p.cpus.begin())]];
    }
    std::string s = "  expert pool topo pin: on, workers per L3:";
    for (const auto& kv : per) s += " l3_" + std::to_string(kv.first) + "=" + std::to_string(kv.second);
    if (unknown > 0) s += " unplanned=" + std::to_string(unknown);
    return s;
}

}  // namespace strata::kernels::cpu
