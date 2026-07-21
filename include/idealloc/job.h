// -*- C++ -*-
//
// idealloc: a low-fragmentation, high-performance offline Dynamic Storage
// Allocation (DSA) solver, after Lamprakos et al., "Futureproof Static Memory
// Planning" (arXiv:2504.04874).
//
// This header defines the fundamental input type -- the Job -- and the event
// traversal that underpins every load/overlap computation in the solver.
//
#ifndef IDEALLOC_JOB_H
#define IDEALLOC_JOB_H

#include <cstdint>
#include <limits>
#include <vector>

namespace idealloc {

using Id = std::uint64_t;
using Size = std::uint64_t;   // buffer size / box height, in bytes
using Time = std::int64_t;    // allocation / de-allocation coordinate
using Offset = std::uint64_t; // assigned address relative to the start address

// Lifetime semantics of an input instance. idealloc reasons internally in
// *exclusive* semantics: a job is live on the OPEN interval (start, end), i.e.
// it is not live at either endpoint. Real-world suites disagree on this, so we
// convert on ingestion (see to_exclusive()).
enum class Semantics {
    Exclusive,      // live on (start, end)              -- "Ex"
    StartInclusive, // live on [start, end)              -- "In" / minimalloc
    Inclusive       // live on [start, end]              -- "InEx" / XLA sim
};

// A Job is both an original input buffer AND, recursively, a "Matryoshka" box
// produced by the boxing algorithm; the paper deliberately uses one struct for
// both. A box carries the ids of the jobs nested directly inside it.
struct Job {
    Id id = 0;
    Size size = 0;         // allocated size (== box height for boxes)
    Time start = 0;        // allocation coordinate (exclusive: not live here)
    Time end = 0;          // de-allocation coordinate (exclusive: not live here)
    Size alignment = 1;    // final address must be a multiple of this
    Size requested_size = 0; // <= size; only for internal-fragmentation reporting
    bool is_box = false;   // true if produced by boxing (a container)
    std::vector<Id> contents; // ids nested one level down (boxes only)

    // Lifespan per Eq. (1): number of time units at which the job is live.
    // Under exclusive semantics this is end - start - 1.
    [[nodiscard]] Time lifespan() const noexcept { return end - start - 1; }

    // Exclusive-interval overlap. Two jobs conflict iff their open lifetimes
    // intersect, i.e. neither is entirely before the other. Adjacent jobs
    // (a.end == b.start) do NOT conflict.
    [[nodiscard]] bool overlaps(const Job& o) const noexcept {
        return start < o.end && o.start < end;
    }
};

// Convert a single (start, end) pair from `from` semantics into the exclusive
// convention idealloc uses everywhere else. The transform is a pure endpoint
// shift, exactly as the paper's adapter (Section 5.4) prescribes.
inline void to_exclusive(Semantics from, Time& start, Time& end) noexcept {
    switch (from) {
        case Semantics::Exclusive:
            break;
        case Semantics::StartInclusive:
            // [start, end) live -> (start-1, end) exclusive.
            start -= 1;
            break;
        case Semantics::Inclusive:
            // [start, end] live -> (start-1, end+1) exclusive.
            start -= 1;
            end += 1;
            break;
    }
}

// A time-line event: either an allocation or a de-allocation of some job. Event
// traversal is idealloc's fundamental primitive -- "no change of any kind
// occurs between consecutive events" -- so any per-instant quantity (load,
// conflict sets, ...) can be maintained by a single ordered sweep of 2N events.
struct Event {
    Time when;
    Id job;
    bool is_dealloc; // de-allocations sort BEFORE allocations at the same coord

    // Ordering: by coordinate, then de-allocations first. The latter enforces
    // exclusive semantics -- a job dying at t frees its space for a job born at
    // t without the two ever being counted as simultaneously live.
    bool operator<(const Event& o) const noexcept {
        if (when != o.when) return when < o.when;
        return is_dealloc && !o.is_dealloc;
    }
};

// Build the sorted event stream for a set of jobs.
std::vector<Event> make_events(const std::vector<Job>& jobs);

// Maximum load L: the peak sum of live job sizes across all coordinates. This
// is the tightest lower bound on any placement's makespan (Eq. 2: F = M - L).
Size max_load(const std::vector<Job>& jobs);

} // namespace idealloc

#endif // IDEALLOC_JOB_H
