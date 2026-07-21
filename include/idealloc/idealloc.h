// -*- C++ -*-
//
// idealloc -- public API.
//
// Offline Dynamic Storage Allocation: given a set of buffers with known sizes
// and lifetimes, assign each an offset so that no two overlapping buffers share
// address space and the peak address used (the "makespan") is as small as
// possible. This is NP-complete; idealloc is a stochastic, bootstrapped
// heuristic built on the (2+e)-approximation "boxing" algorithm of Buchsbaum
// et al. (2003), with the fixes and engineering of Lamprakos et al. (2025).
//
//   auto result = idealloc::solve(jobs, idealloc::Options{});
//   for (auto& [id, off] : result.placement.offsets) ...
//
#ifndef IDEALLOC_IDEALLOC_H
#define IDEALLOC_IDEALLOC_H

#include <cstdint>
#include <vector>

#include "idealloc/job.h"
#include "idealloc/placement.h"

namespace idealloc {

struct Options {
    // Base address to which all offsets are relative (address = start + offset).
    Offset start = 0;

    // Early-stop target expressed as a makespan/load ratio (as in the reference
    // CLI's -f flag). 1.0 means "stop only on a zero-fragmentation solution";
    // 1.1 means "stop once fragmentation drops to <=10% of max load". Values
    // below 1.0 are clamped to 1.0 (a makespan below the load is impossible).
    double max_fragmentation = 1.0;

    // Upper bound on box-unbox-place iterations. Each iteration is one full
    // stochastic pass; the best result seen is kept (bootstrapping). More
    // iterations explore more of the solution space at linear time cost.
    std::uint32_t max_iterations = 1;

    // Seed for the solver's randomness (shuffles, tie-breaks). Fixing it makes
    // a run reproducible; the paper's production runs leave it varying.
    std::uint64_t seed = 0xC0FFEE;

    // Worker threads for the (embarrassingly parallel) iteration search. 0 means
    // "use hardware_concurrency". Capped by iteration count and hardware. The
    // result is independent of thread count -- each iteration is deterministic
    // given its index -- so this trades cores for wall-clock only.
    unsigned max_threads = 0;
};

struct Result {
    Placement placement; // offsets + makespan
    Size load = 0;       // instance max load (lower bound on makespan)
    std::uint32_t iterations_run = 0;
    bool elementary = false; // solved exactly by an elementary-case shortcut

    [[nodiscard]] Size fragmentation() const noexcept {
        return idealloc::fragmentation(placement.makespan, load);
    }
};

// Solve an instance. `jobs` are taken in exclusive lifetime semantics; convert
// first with to_exclusive() if your source uses another convention. Sizes must
// be non-zero, start < end, and alignment non-zero; violations are rejected by
// throwing std::invalid_argument.
Result solve(std::vector<Job> jobs, const Options& opts = {});

} // namespace idealloc

#endif // IDEALLOC_IDEALLOC_H
