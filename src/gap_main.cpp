// idealloc-gap -- measure the gap between ACHIEVED and ACHIEVABLE fragmentation
// for an allocation trace.
//
// Given a trace (fragmetrics JSONL schema) it reports, in bytes:
//
//   L (max load)          theoretical floor -- peak of concurrently-live bytes.
//                         No placement can beat this; F = M - L (Eq. 2).
//   achievable (idealloc) smallest footprint reachable WITHOUT moving any
//                         buffer -- the honest target for a non-moving allocator.
//   achieved (trace)      what the real allocator reserved, if the trace carried
//                         addresses.
//
// and the two gaps that matter:
//
//   unavoidable = achievable - L    (fragmentation intrinsic to the workload)
//   avoidable   = achieved - achievable   (what a better static plan would save)
//
// With --emit-resolved it writes an address-resolved copy of the trace (each
// alloc annotated with idealloc's offset) that the fragmetrics Python pipeline
// can replay as a new "policy" for its F(S) curves and heap-layout figures.
//
// Usage:
//   idealloc-gap TRACE.jsonl [-l ITERS] [-f MAXFRAG] [--start ADDR]
//                            [--emit-resolved OUT.jsonl]

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "idealloc/idealloc.h"
#include "idealloc/trace.h"

using namespace idealloc;

namespace {

void usage(const char* prog) {
    std::fprintf(stderr,
        "usage: %s TRACE.jsonl [-l ITERS] [-f MAXFRAG] [--start ADDR]\n"
        "                      [--threads N] [--emit-resolved OUT.jsonl]\n"
        "  reads '-' as stdin. Reports achieved vs achievable fragmentation.\n"
        "  -l ITERS      box-unbox-place iterations (default 1; more rarely helps)\n"
        "  -f MAXFRAG    early-stop makespan/load ratio (default 1.0)\n"
        "  --threads N   worker threads for the iteration search (0 = all cores)\n"
        "  --emit-resolved OUT   write an address-resolved trace for fragmetrics\n",
        prog);
}

std::string human(Size bytes) {
    char buf[64];
    const char* unit = "B";
    double v = static_cast<double>(bytes);
    if (v >= 1024.0 * 1024 * 1024) { v /= 1024.0 * 1024 * 1024; unit = "GiB"; }
    else if (v >= 1024.0 * 1024)   { v /= 1024.0 * 1024;        unit = "MiB"; }
    else if (v >= 1024.0)          { v /= 1024.0;               unit = "KiB"; }
    if (std::strcmp(unit, "B") == 0)
        std::snprintf(buf, sizeof buf, "%llu B", (unsigned long long)bytes);
    else
        std::snprintf(buf, sizeof buf, "%.2f %s", v, unit);
    return buf;
}

double pct(Size num, Size den) {
    return den == 0 ? 0.0 : 100.0 * static_cast<double>(num) / static_cast<double>(den);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { usage(argv[0]); return 2; }

    std::string trace_path;
    std::string resolved_out;
    Options opts;
    // One iteration is the default: extra iterations improve the result on only
    // a few percent of hard instances and by a fraction of a percent when they
    // do, so a single pass is the right cost/quality point for gap measurement.
    opts.max_iterations = 1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", what); std::exit(2); }
            return argv[++i];
        };
        if (a == "-l") opts.max_iterations = std::stoul(next("-l"));
        else if (a == "-f") opts.max_fragmentation = std::stod(next("-f"));
        else if (a == "--start") opts.start = std::stoull(next("--start"));
        else if (a == "--threads") opts.max_threads = std::stoul(next("--threads"));
        else if (a == "--emit-resolved") resolved_out = next("--emit-resolved");
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else if (!a.empty() && a[0] == '-' && a != "-") {
            std::fprintf(stderr, "unknown flag %s\n", a.c_str()); return 2;
        } else {
            trace_path = a;
        }
    }
    if (trace_path.empty()) { usage(argv[0]); return 2; }

    // --- Ingest ---
    Trace trace;
    try {
        if (trace_path == "-") {
            trace = parse_jsonl_trace(std::cin);
        } else {
            std::ifstream in(trace_path);
            if (!in) { std::fprintf(stderr, "cannot open %s\n", trace_path.c_str()); return 1; }
            trace = parse_jsonl_trace(in);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "parse error: %s\n", e.what());
        return 1;
    }

    if (trace.episodes.empty()) {
        std::fprintf(stderr, "trace has no allocation episodes\n");
        return 1;
    }

    auto jobs = episodes_to_jobs(trace);

    // --- Solve ---
    const auto t_start = std::chrono::steady_clock::now();
    Result r = solve(jobs, opts);
    const auto t_end = std::chrono::steady_clock::now();
    const double solve_ms =
        std::chrono::duration<double, std::milli>(t_end - t_start).count();
    const Size load = r.load;
    const Size achievable = r.placement.makespan;
    const auto achieved = achieved_footprint(trace);

    // --- Report ---
    std::printf("idealloc gap report\n");
    std::printf("  trace:            %s\n",
                trace_path == "-" ? "<stdin>" : trace_path.c_str());
    std::printf("  episodes:         %zu\n", trace.episodes.size());
    std::printf("  iterations run:   %u%s\n", r.iterations_run,
                r.elementary ? " (elementary case, solved exactly)" : "");
    std::printf("  solve time:       %.0f ms\n", solve_ms);
    std::printf("\n");
    std::printf("  L (max load):     %-14s  theoretical floor\n", human(load).c_str());
    std::printf("  achievable:       %-14s  idealloc, non-moving   (frag %.2f%% over L)\n",
                human(achievable).c_str(), pct(fragmentation(achievable, load), load));
    if (achieved) {
        std::printf("  achieved:         %-14s  real allocator         (frag %.2f%% over L)\n",
                    human(*achieved).c_str(), pct(fragmentation(*achieved, load), load));
        std::printf("\n");
        const Size unavoidable = fragmentation(achievable, load);
        const Size avoidable = *achieved >= achievable ? *achieved - achievable : 0;
        std::printf("  unavoidable gap:  %-14s  (achievable - L)      intrinsic to workload\n",
                    human(unavoidable).c_str());
        std::printf("  avoidable gap:    %-14s  (achieved - achievable)  a better plan would save this\n",
                    human(avoidable).c_str());
        if (*achieved > 0)
            std::printf("  headroom:         %.2f%% of achieved footprint is avoidable\n",
                        pct(avoidable, *achieved));
    } else {
        std::printf("\n");
        std::printf("  (trace carried no addresses -- achieved footprint unknown;\n");
        std::printf("   report shows the achievable floor only. Replay the emitted\n");
        std::printf("   resolved trace through your real allocator to get 'achieved'.)\n");
    }

    // --- Emit address-resolved trace for the fragmetrics pipeline ---
    if (!resolved_out.empty()) {
        std::ofstream out(resolved_out);
        if (!out) { std::fprintf(stderr, "cannot write %s\n", resolved_out.c_str()); return 1; }
        // Map job id -> resolved address.
        std::unordered_map<Id, Offset>& off = r.placement.offsets;
        // Re-emit every episode as an alloc (with addr) + a free, in ts order.
        // We reconstruct the event stream from episodes so the output is a valid
        // fragmetrics trace with idealloc's placement baked in.
        struct Ev { Time ts; bool is_free; Id job; };
        std::vector<Ev> evs;
        evs.reserve(trace.episodes.size() * 2);
        for (const auto& ep : trace.episodes) {
            evs.push_back({ep.alloc_ts, false, ep.job_id});
            evs.push_back({ep.free_ts, true, ep.job_id});
        }
        std::sort(evs.begin(), evs.end(), [](const Ev& a, const Ev& b) {
            if (a.ts != b.ts) return a.ts < b.ts;
            return a.is_free && !b.is_free; // frees before allocs at same ts
        });
        std::unordered_map<Id, const Episode*> ep_by_id;
        for (const auto& ep : trace.episodes) ep_by_id[ep.job_id] = &ep;

        for (const auto& e : evs) {
            const Episode* ep = ep_by_id[e.job];
            if (e.is_free) {
                out << "{\"ts\":" << e.ts << ",\"op\":\"free\",\"id\":"
                    << ep->trace_id << "}\n";
            } else {
                auto it = off.find(e.job);
                const Offset addr = it != off.end() ? it->second : opts.start;
                out << "{\"ts\":" << e.ts << ",\"op\":\"alloc\",\"id\":"
                    << ep->trace_id << ",\"size\":" << ep->size
                    << ",\"addr\":" << addr << "}\n";
            }
        }
        std::fprintf(stderr, "wrote address-resolved trace to %s\n", resolved_out.c_str());
    }

    return 0;
}
