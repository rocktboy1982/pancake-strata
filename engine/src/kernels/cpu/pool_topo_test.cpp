// pool_topo_test: STRATA_CPU_PIN_TOPO's worker order (include/strata/kernels/cpu/pool_topo.hpp) on synthetic sysfs trees.
// No threads, no OS topology: a fake /sys/devices/system/cpu in a temp directory.  It runs anywhere.
// Idea from RandoTeam/4gbVramStrata be70f13314 (pin_to_topology) and MAHDI-AQ/Strata-AGX 167a4b159c.
#include "strata/kernels/cpu/pool_topo.hpp"

#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;
namespace fs = std::filesystem;

static int g_fail = 0;

static void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

struct Spec {
    int cpu, pkg, core, l3;   // l3 < 0: no cache/index3/id file; pkg or core < 0: that file is missing
};

static void make_tree(const fs::path& root, const std::vector<Spec>& cpus) {
    fs::remove_all(root);
    fs::create_directories(root);
    for (const Spec& s : cpus) {
        const fs::path c = root / ("cpu" + std::to_string(s.cpu));
        fs::create_directories(c / "topology");
        fs::create_directories(c / "cache" / "index3");
        if (s.pkg >= 0) std::ofstream(c / "topology" / "physical_package_id") << s.pkg << "\n";
        if (s.core >= 0) std::ofstream(c / "topology" / "core_id") << s.core << "\n";
        if (s.l3 >= 0) std::ofstream(c / "cache" / "index3" / "id") << s.l3 << "\n";
    }
}

static std::vector<int> iota_cpus(int n) {
    std::vector<int> v;
    for (int i = 0; i < n; ++i) v.push_back(i);
    return v;
}

// a Zen 3 5950X, Linux numbering: cpu 0-15 the first thread of cores 0-15, cpu 16-31 their siblings; CCD0 = cores 0-7 (L3 0)
static std::vector<Spec> zen3_2ccd(bool smt) {
    std::vector<Spec> v;
    for (int c = 0; c < 16; ++c) v.push_back({c, 0, c, c < 8 ? 0 : 1});
    if (smt)
        for (int c = 0; c < 16; ++c) v.push_back({16 + c, 0, c, c < 8 ? 0 : 1});
    return v;
}

int main() {
    const fs::path tmp = fs::temp_directory_path() / ("strata_pool_topo_test_" + std::to_string((long long) std::time(nullptr)));

    // ---- Zen3 2 CCD, SMT on: 16 physical cores, 16 siblings skipped, 2 L3 groups, cpu 0-7 then 8-15
    make_tree(tmp, zen3_2ccd(true));
    cpu::TopoPlan p = cpu::topo_plan_sysfs(tmp.string(), iota_cpus(32));
    expect(p.cpus.size() == 16, "Zen3 SMT on: 16 workers");
    expect(p.physical_cores == 16 && p.smt_skipped == 16, "Zen3 SMT on: 16 cores, 16 siblings skipped");
    expect(p.l3_groups == 2 && p.l3_known, "Zen3 SMT on: 2 L3 groups");
    bool in_order = p.cpus.size() == 16;
    for (int i = 0; in_order && i < 16; ++i) in_order = p.cpus[(size_t) i] == i;
    expect(in_order, "Zen3 SMT on: cpu 0..15 in that order");
    expect(cpu::topo_proof_line(p).find("16 physical cores, 16 SMT siblings skipped, 2 L3 groups") != std::string::npos, "proof line");
    expect(cpu::topo_proof_line(p).find(" 7 | 8") != std::string::npos, "proof line marks the CCD boundary");
    std::vector<int> workers(p.cpus.begin() + 1, p.cpus.end());   // the host took cpu 0
    const std::string cl = cpu::topo_counter_line(p, workers, 15);
    expect(cl.find("l3_0=7") != std::string::npos && cl.find("l3_1=8") != std::string::npos, "counter line: 7 + 8 workers per L3, got " + cl);
    expect(cpu::topo_counter_line(p, workers, 4).find("l3_0=4") != std::string::npos &&
               cpu::topo_counter_line(p, workers, 4).find("l3_1") == std::string::npos, "counter line: 4 workers stay in CCD0");

    // ---- SMT off: no sibling to skip
    make_tree(tmp, zen3_2ccd(false));
    p = cpu::topo_plan_sysfs(tmp.string(), iota_cpus(16));
    expect(p.cpus.size() == 16 && p.smt_skipped == 0 && p.l3_groups == 2, "Zen3 SMT off: 16 workers, none skipped");

    // ---- an interleaved numbering (cpu 0,2,4.. on CCD0, 1,3,5.. on CCD1): the order is by L3, not by cpu number
    {
        std::vector<Spec> v;
        for (int c = 0; c < 8; ++c) v.push_back({c, 0, c, c % 2});
        make_tree(tmp, v);
        p = cpu::topo_plan_sysfs(tmp.string(), iota_cpus(8));
        const std::vector<int> want = {0, 2, 4, 6, 1, 3, 5, 7};
        expect(p.cpus == want, "interleaved numbering: CCD0's cpus first");
        expect(p.l3_groups == 2, "interleaved numbering: 2 groups");
    }

    // ---- single CCD (Zen3 5800X: 8 cores, 16 threads)
    {
        std::vector<Spec> v;
        for (int c = 0; c < 8; ++c) v.push_back({c, 0, c, 0});
        for (int c = 0; c < 8; ++c) v.push_back({8 + c, 0, c, 0});
        make_tree(tmp, v);
        p = cpu::topo_plan_sysfs(tmp.string(), iota_cpus(16));
        expect(p.cpus.size() == 8 && p.l3_groups == 1 && p.smt_skipped == 8, "single CCD: 8 workers, 1 group");
    }

    // ---- the lowest allowed sibling is the worker's CPU; a taskset that leaves out the first thread still gets the core
    {
        make_tree(tmp, zen3_2ccd(true));
        std::vector<int> allowed;
        for (int c = 16; c < 32; ++c) allowed.push_back(c);   // only the second threads
        p = cpu::topo_plan_sysfs(tmp.string(), allowed);
        expect(p.cpus.size() == 16 && p.cpus.front() == 16 && p.smt_skipped == 0, "taskset on the second threads: 16 cores, cpu 16 first");
        allowed.clear();
        for (int c = 0; c < 4; ++c) allowed.push_back(c);
        for (int c = 16; c < 20; ++c) allowed.push_back(c);
        p = cpu::topo_plan_sysfs(tmp.string(), allowed);
        expect(p.cpus.size() == 4 && p.smt_skipped == 4, "taskset 0-3,16-19: 4 cores");
    }

    // ---- two sockets: the package comes after the L3 id; the L3 ids are per socket in sysfs, so (l3, pkg) groups them
    {
        std::vector<Spec> v;
        for (int c = 0; c < 4; ++c) v.push_back({c, 0, c, 0});
        for (int c = 0; c < 4; ++c) v.push_back({4 + c, 1, c, 0});
        make_tree(tmp, v);
        p = cpu::topo_plan_sysfs(tmp.string(), iota_cpus(8));
        const std::vector<int> want = {0, 1, 2, 3, 4, 5, 6, 7};
        expect(p.cpus == want, "two sockets with the same L3 id: package order");
    }

    // ---- missing files: no plan, with a reason
    {
        make_tree(tmp, {{0, 0, 0, 0}, {1, 0, 1, 0}, {2, 0, -1, 0}});   // cpu2 has no core_id
        p = cpu::topo_plan_sysfs(tmp.string(), iota_cpus(3));
        expect(p.cpus.empty() && !p.why.empty(), "a missing core_id: no plan");
        expect(cpu::topo_proof_line(p).find("keeps its own placement") != std::string::npos, "proof line of no plan says so");
        expect(cpu::topo_counter_line(p, {}, 0).find("off") != std::string::npos, "counter line of no plan says off");
        make_tree(tmp, {{0, -1, 0, 0}});   // no physical_package_id
        expect(cpu::topo_plan_sysfs(tmp.string(), iota_cpus(1)).cpus.empty(), "a missing package id: no plan");
        expect(cpu::topo_plan_sysfs((tmp / "nope").string(), iota_cpus(4)).cpus.empty(), "no sysfs root at all: no plan");
        expect(cpu::topo_plan_sysfs(tmp.string(), {}).cpus.empty(), "no allowed CPU: no plan");
    }

    // ---- L3 ids missing (a VM): still a plan, by (package, core), flagged; a half-known tree counts as unknown
    {
        make_tree(tmp, {{0, 0, 0, -1}, {1, 0, 1, -1}, {2, 0, 2, -1}, {3, 0, 3, -1}});
        p = cpu::topo_plan_sysfs(tmp.string(), iota_cpus(4));
        expect(p.cpus.size() == 4 && !p.l3_known && p.l3_groups == 1, "no L3 ids: plan by core, 1 group");
        expect(cpu::topo_proof_line(p).find("L3 ids unreadable") != std::string::npos, "proof line flags unreadable L3 ids");
        make_tree(tmp, {{0, 0, 0, 1}, {1, 0, 1, -1}, {2, 0, 2, 0}});
        p = cpu::topo_plan_sysfs(tmp.string(), iota_cpus(3));
        const std::vector<int> want = {0, 1, 2};
        expect(p.cpus == want && !p.l3_known, "a half-known L3 tree: ordered by core, not by a partial L3");
    }

    // ---- the switch: "1" only
    expect(cpu::topo_pin_switch("1") && !cpu::topo_pin_switch("0") && !cpu::topo_pin_switch(nullptr) && !cpu::topo_pin_switch("") &&
               !cpu::topo_pin_switch("11") && !cpu::topo_pin_switch("true"), "STRATA_CPU_PIN_TOPO is 1 or nothing");

    fs::remove_all(tmp);
    if (g_fail) {
        std::fprintf(stderr, "pool_topo_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::puts("pool_topo_test: ok");
    return 0;
}
