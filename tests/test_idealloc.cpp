// Unit tests for idealloc. No external framework: a tiny assert harness keeps
// the dependency footprint at zero. The cornerstone check is validate_placement
// -- it independently verifies that a solution is *feasible* (no two overlapping
// buffers share address space) and reports its makespan, which every test uses
// as ground truth.

#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "idealloc/idealloc.h"

using namespace idealloc;

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "  FAIL: %s\n", msg.c_str());
    }
}

// Independently verify a placement: (1) every job has an offset, (2) alignment
// respected, (3) no two time-overlapping jobs have overlapping address ranges.
// Returns the observed makespan (peak address - start).
Size validate_placement(const std::vector<Job>& jobs, const Placement& p,
                        Offset start, bool& ok) {
    ok = true;
    Size makespan = 0;
    for (const auto& j : jobs) {
        auto it = p.offsets.find(j.id);
        if (it == p.offsets.end()) { ok = false; continue; }
        const Offset off = it->second;
        if (off < start) ok = false;
        if (j.alignment > 1 && (off % j.alignment) != 0) ok = false;
        makespan = std::max(makespan, (off - start) + j.size);
    }
    // Pairwise conflict check (fine for small test instances).
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        for (std::size_t k = i + 1; k < jobs.size(); ++k) {
            const Job& a = jobs[i];
            const Job& b = jobs[k];
            if (!a.overlaps(b)) continue;
            const Offset ao = p.offsets.at(a.id), bo = p.offsets.at(b.id);
            const bool addr_overlap = ao < bo + b.size && bo < ao + a.size;
            if (addr_overlap) ok = false;
        }
    }
    return makespan;
}

// Scalable feasibility check via a sweep line: at each allocation event, verify
// the incoming job's address range is disjoint from all currently-live jobs'
// ranges. O((N + overlaps) log N) rather than the O(N^2) pairwise check, so it
// stays usable at tens of thousands of jobs.
Size validate_placement_scalable(const std::vector<Job>& jobs,
                                 const Placement& p, Offset start, bool& ok) {
    ok = true;
    Size makespan = 0;
    std::unordered_map<Id, Offset> off;
    std::unordered_map<Id, Size> sz;
    off.reserve(jobs.size());
    sz.reserve(jobs.size());
    for (const auto& j : jobs) {
        auto it = p.offsets.find(j.id);
        if (it == p.offsets.end()) { ok = false; continue; }
        off[j.id] = it->second;
        sz[j.id] = j.size;
        if (j.alignment > 1 && (it->second % j.alignment) != 0) ok = false;
        makespan = std::max(makespan, (it->second - start) + j.size);
    }
    // Sweep events; keep live address ranges sorted by offset for a quick
    // neighbor-overlap check on each insertion.
    std::vector<Event> events = make_events(jobs);
    std::map<Offset, Size> live; // offset -> size of a live job at that offset
    for (const auto& e : events) {
        if (e.is_dealloc) {
            live.erase(off[e.job]);
        } else {
            const Offset o = off[e.job];
            const Size s = sz[e.job];
            auto next = live.lower_bound(o);
            if (next != live.end() && next->first < o + s) ok = false;
            if (next != live.begin()) {
                auto prev = std::prev(next);
                if (prev->first + prev->second > o) ok = false;
            }
            live[o] = s;
        }
    }
    return makespan;
}

Job mk(Id id, Size size, Time start, Time end, Size align = 1) {
    Job j;
    j.id = id; j.size = size; j.start = start; j.end = end; j.alignment = align;
    j.requested_size = size;
    return j;
}

// --- Individual tests ------------------------------------------------------

void test_empty() {
    auto r = solve({}, {});
    check(r.placement.empty(), "empty input -> empty placement");
    check(r.placement.makespan == 0, "empty input -> zero makespan");
}

void test_single() {
    auto r = solve({mk(1, 100, 0, 10)}, {});
    check(r.placement.offsets.at(1) == 0, "single job at offset 0");
    check(r.placement.makespan == 100, "single job makespan == its size");
    check(r.load == 100, "single job load == its size");
}

void test_non_overlapping() {
    // Three sequential buffers: none overlap, all can share offset 0.
    std::vector<Job> jobs = {mk(1, 100, 0, 10), mk(2, 200, 10, 20),
                             mk(3, 50, 20, 30)};
    auto r = solve(jobs, {});
    bool ok; Size m = validate_placement(jobs, r.placement, 0, ok);
    check(ok, "non-overlapping: feasible");
    check(m == 200, "non-overlapping: makespan == largest buffer");
    check(r.placement.makespan == m, "non-overlapping: reported makespan matches");
    check(r.elementary, "non-overlapping: recognized as elementary");
}

void test_all_same_size() {
    // Equal sizes -> interval graph coloring is optimal (makespan == load).
    std::vector<Job> jobs = {mk(1, 100, 0, 10), mk(2, 100, 5, 15),
                             mk(3, 100, 12, 20), mk(4, 100, 0, 3)};
    auto r = solve(jobs, {});
    bool ok; Size m = validate_placement(jobs, r.placement, 0, ok);
    check(ok, "same-size: feasible");
    check(m == r.load, "same-size: zero fragmentation (makespan == load)");
    check(r.elementary, "same-size: recognized as elementary");
}

void test_staircase() {
    // Classic overlapping staircase; check feasibility and the lower bound.
    std::vector<Job> jobs = {
        mk(1, 10, 0, 40), mk(2, 20, 10, 50), mk(3, 30, 20, 60),
        mk(4, 40, 30, 70), mk(5, 50, 40, 80),
    };
    Options o; o.max_iterations = 20;
    auto r = solve(jobs, o);
    bool ok; Size m = validate_placement(jobs, r.placement, 0, ok);
    check(ok, "staircase: feasible");
    check(r.placement.makespan == m, "staircase: reported makespan matches");
    check(m >= r.load, "staircase: makespan >= load (lower bound holds)");
}

void test_alignment() {
    std::vector<Job> jobs = {mk(1, 10, 0, 10, 64), mk(2, 30, 5, 15, 64),
                             mk(3, 8, 3, 20, 64)};
    auto r = solve(jobs, {});
    bool ok; validate_placement(jobs, r.placement, 0, ok);
    check(ok, "alignment: feasible and all offsets aligned");
    for (auto& [id, off] : r.placement.offsets)
        check(off % 64 == 0, "alignment: offset multiple of 64");
}

void test_start_address() {
    std::vector<Job> jobs = {mk(1, 100, 0, 10), mk(2, 50, 5, 15)};
    Options o; o.start = 4096;
    auto r = solve(jobs, o);
    bool ok; validate_placement(jobs, r.placement, 4096, ok);
    check(ok, "start address: feasible relative to base");
    for (auto& [id, off] : r.placement.offsets)
        check(off >= 4096, "start address: offsets >= base");
}

void test_invalid_inputs() {
    bool threw = false;
    try { solve({mk(1, 0, 0, 10)}, {}); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "reject zero-sized job");

    threw = false;
    try { solve({mk(1, 10, 10, 10)}, {}); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "reject start >= end");

    threw = false;
    try { solve({mk(1, 10, 0, 5), mk(1, 10, 5, 9)}, {}); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "reject duplicate id");
}

void test_wide_size_spread() {
    // Forces the dummy-job prelude fix (h_max/h_min small at first? no -- here
    // the spread is large, exercising the boxing core with real size classes).
    std::mt19937_64 rng(12345);
    std::uniform_int_distribution<Size> size_d(1, 4000);
    std::uniform_int_distribution<Time> start_d(0, 500);
    std::uniform_int_distribution<Time> len_d(1, 100);
    std::vector<Job> jobs;
    for (Id i = 1; i <= 300; ++i) {
        Time s = start_d(rng);
        jobs.push_back(mk(i, size_d(rng), s, s + len_d(rng)));
    }
    Options o; o.max_iterations = 30;
    auto r = solve(jobs, o);
    bool ok; Size m = validate_placement(jobs, r.placement, 0, ok);
    check(ok, "wide spread: feasible");
    check(m >= r.load, "wide spread: makespan >= load");
    check(r.placement.makespan == m, "wide spread: reported makespan matches");
    // Boxing should do no worse than a valid placement; sanity on frag.
    std::fprintf(stderr, "  [info] wide spread: load=%llu makespan=%llu frag=%llu iters=%u\n",
                 (unsigned long long)r.load, (unsigned long long)m,
                 (unsigned long long)r.fragmentation(), r.iterations_run);
}

void test_iterations_improve_or_hold() {
    // More iterations must never produce a worse result than the bootstrap.
    std::mt19937_64 rng(999);
    std::uniform_int_distribution<Size> size_d(1, 1000);
    std::uniform_int_distribution<Time> start_d(0, 200);
    std::uniform_int_distribution<Time> len_d(1, 60);
    std::vector<Job> jobs;
    for (Id i = 1; i <= 150; ++i) {
        Time s = start_d(rng);
        jobs.push_back(mk(i, size_d(rng), s, s + len_d(rng)));
    }
    Options o1; o1.max_iterations = 1;
    Options o50; o50.max_iterations = 50;
    auto r1 = solve(jobs, o1);
    auto r50 = solve(jobs, o50);
    bool ok1, ok50;
    validate_placement(jobs, r1.placement, 0, ok1);
    validate_placement(jobs, r50.placement, 0, ok50);
    check(ok1 && ok50, "iterations: both feasible");
    check(r50.placement.makespan <= r1.placement.makespan,
          "iterations: more iters never worse than bootstrap");
}

void test_thread_determinism() {
    // The result must not depend on how many threads run the iteration search.
    std::mt19937_64 rng(2024);
    std::uniform_int_distribution<Size> size_d(1, 2000);
    std::uniform_int_distribution<Time> start_d(0, 400);
    std::uniform_int_distribution<Time> len_d(1, 80);
    std::vector<Job> jobs;
    for (Id i = 1; i <= 400; ++i) {
        Time s = start_d(rng);
        jobs.push_back(mk(i, size_d(rng), s, s + len_d(rng)));
    }
    Options o1; o1.max_iterations = 16; o1.max_threads = 1;
    Options o8; o8.max_iterations = 16; o8.max_threads = 8;
    auto r1 = solve(jobs, o1);
    auto r8 = solve(jobs, o8);
    check(r1.placement.makespan == r8.placement.makespan,
          "thread count does not change the result");
}

void test_large_scale() {
    // Guards the interval-tree first-fit against the old O(N*concurrency) memory
    // blowup: a high-concurrency instance must solve quickly and feasibly.
    std::mt19937_64 rng(4321);
    std::uniform_int_distribution<Size> size_d(8, 4096);
    std::uniform_int_distribution<Time> start_d(0, 20000);
    std::uniform_int_distribution<Time> len_d(1000, 8000); // long -> dense overlap
    std::vector<Job> jobs;
    for (Id i = 1; i <= 40000; ++i) {
        Time s = start_d(rng);
        jobs.push_back(mk(i, size_d(rng), s, s + len_d(rng)));
    }
    Options o; o.max_iterations = 1;
    auto r = solve(jobs, o);
    bool ok; Size m = validate_placement_scalable(jobs, r.placement, 0, ok);
    check(ok, "large scale: feasible");
    check(m >= r.load, "large scale: makespan >= load");
    check(r.placement.makespan == m, "large scale: reported makespan matches");
}

void test_semantics_conversion() {
    // The same overlap relationship must survive semantics conversion.
    Time s = 5, e = 10;
    to_exclusive(Semantics::StartInclusive, s, e);
    check(s == 4 && e == 10, "start-inclusive -> exclusive shifts start");
    s = 5; e = 10;
    to_exclusive(Semantics::Inclusive, s, e);
    check(s == 4 && e == 11, "inclusive -> exclusive widens both ends");
}

} // namespace

int main() {
    std::fprintf(stderr, "running idealloc tests...\n");
    test_empty();
    test_single();
    test_non_overlapping();
    test_all_same_size();
    test_staircase();
    test_alignment();
    test_start_address();
    test_invalid_inputs();
    test_wide_size_spread();
    test_iterations_improve_or_hold();
    test_thread_determinism();
    test_large_scale();
    test_semantics_conversion();

    std::fprintf(stderr, "%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures == 0) std::fprintf(stderr, "ALL TESTS PASSED\n");
    return g_failures == 0 ? 0 : 1;
}
