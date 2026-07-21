// Tests for trace ingestion and the achieved/achievable gap machinery.

#include <cstdio>
#include <sstream>
#include <string>

#include "idealloc/idealloc.h"
#include "idealloc/trace.h"

using namespace idealloc;

namespace {

int g_failures = 0, g_checks = 0;
void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) { ++g_failures; std::fprintf(stderr, "  FAIL: %s\n", msg.c_str()); }
}

Trace parse(const std::string& s) {
    std::istringstream in(s);
    return parse_jsonl_trace(in);
}

void test_basic_pairing() {
    auto t = parse(
        R"({"ts":0,"op":"alloc","id":1,"size":64})" "\n"
        R"({"ts":1,"op":"alloc","id":2,"size":128})" "\n"
        R"({"ts":2,"op":"free","id":1})" "\n"
        R"({"ts":3,"op":"free","id":2})" "\n");
    check(t.episodes.size() == 2, "two alloc/free pairs -> two episodes");
    check(t.episodes[0].size == 64 && t.episodes[1].size == 128, "sizes recovered");
    check(t.episodes[0].alloc_ts == 0 && t.episodes[0].free_ts == 2,
          "episode 0 lifetime recovered");
    check(!t.any_addresses, "no addresses present");
}

void test_id_reuse() {
    // id 1 is reused after it is freed: two distinct episodes.
    auto t = parse(
        R"({"ts":0,"op":"alloc","id":1,"size":10})" "\n"
        R"({"ts":1,"op":"free","id":1})" "\n"
        R"({"ts":2,"op":"alloc","id":1,"size":20})" "\n"
        R"({"ts":3,"op":"free","id":1})" "\n");
    check(t.episodes.size() == 2, "reused id -> two episodes");
    check(t.episodes[0].size == 10 && t.episodes[1].size == 20,
          "reused-id episodes keep distinct sizes");
    check(t.episodes[0].job_id != t.episodes[1].job_id,
          "reused id gets fresh job ids");
}

void test_never_freed() {
    auto t = parse(
        R"({"ts":0,"op":"alloc","id":1,"size":10})" "\n"
        R"({"ts":5,"op":"alloc","id":2,"size":10})" "\n");
    check(t.episodes.size() == 2, "unfreed allocs still recorded");
    check(t.episodes[0].never_freed && t.episodes[1].never_freed,
          "unfreed episodes flagged");
    check(t.episodes[0].free_ts == t.last_ts + 1,
          "unfreed lifetime extends past last event");
}

void test_unmatched_free() {
    // A free with no matching alloc (object born before tracing) is skipped.
    auto t = parse(
        R"({"ts":0,"op":"free","id":99})" "\n"
        R"({"ts":1,"op":"alloc","id":1,"size":10})" "\n"
        R"({"ts":2,"op":"free","id":1})" "\n");
    check(t.episodes.size() == 1, "unmatched free skipped");
}

void test_achieved_footprint() {
    auto t = parse(
        R"({"ts":0,"op":"alloc","id":1,"size":100,"addr":0})" "\n"
        R"({"ts":1,"op":"alloc","id":2,"size":100,"addr":100})" "\n"
        R"({"ts":2,"op":"free","id":1})" "\n"
        R"({"ts":3,"op":"free","id":2})" "\n"
        R"({"ts":4,"op":"alloc","id":3,"size":100,"addr":200})" "\n"
        R"({"ts":5,"op":"free","id":3})" "\n");
    check(t.any_addresses, "addresses detected");
    auto ach = achieved_footprint(t);
    check(ach.has_value() && *ach == 300, "achieved footprint = peak(addr+size) = 300");
}

void test_gap_end_to_end() {
    // Same trace as above: achieved 300, but achievable is 200 (object 3 can
    // reuse the space freed by objects 1 and 2).
    auto t = parse(
        R"({"ts":0,"op":"alloc","id":1,"size":100,"addr":0})" "\n"
        R"({"ts":1,"op":"alloc","id":2,"size":100,"addr":100})" "\n"
        R"({"ts":2,"op":"free","id":1})" "\n"
        R"({"ts":3,"op":"free","id":2})" "\n"
        R"({"ts":4,"op":"alloc","id":3,"size":100,"addr":200})" "\n"
        R"({"ts":5,"op":"free","id":3})" "\n");
    auto jobs = episodes_to_jobs(t);
    Options o; o.max_iterations = 20;
    auto r = solve(jobs, o);
    check(r.load == 200, "max load = 200 (two objects live at once)");
    check(r.placement.makespan == 200, "achievable = 200 (space reuse)");
    auto ach = achieved_footprint(t);
    check(ach && *ach == 300, "achieved = 300");
    const Size avoidable = *ach - r.placement.makespan;
    check(avoidable == 100, "avoidable gap = 100 bytes");
}

void test_malformed() {
    bool threw = false;
    try { parse(R"({"ts":0,"op":"alloc","id":1})" "\n"); } // no size
    catch (const std::exception&) { threw = true; }
    check(threw, "alloc without size rejected");

    threw = false;
    try { parse(R"({"ts":0,"op":"frobnicate","id":1})" "\n"); }
    catch (const std::exception&) { threw = true; }
    check(threw, "unknown op rejected");
}

} // namespace

int main() {
    std::fprintf(stderr, "running idealloc trace tests...\n");
    test_basic_pairing();
    test_id_reuse();
    test_never_freed();
    test_unmatched_free();
    test_achieved_footprint();
    test_gap_end_to_end();
    test_malformed();
    std::fprintf(stderr, "%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures == 0) std::fprintf(stderr, "ALL TRACE TESTS PASSED\n");
    return g_failures == 0 ? 0 : 1;
}
