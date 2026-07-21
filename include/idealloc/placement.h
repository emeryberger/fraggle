// -*- C++ -*-
//
// Placement primitives: the two "fit" steps that turn an ordering of jobs into
// concrete offsets.
//
//   * interval_graph_coloring -- OPTIMAL for equal-size jobs (zero
//     fragmentation). This is what places the contents of each Matryoshka box.
//   * first_fit               -- the final "squeeze". Given ANY ordering of the
//     original buffers it produces a feasible, alignment-respecting placement.
//     Feasibility of idealloc as a whole rests here: boxing/unboxing is just an
//     elaborate way to choose the order in which first_fit sees the buffers.
//
#ifndef IDEALLOC_PLACEMENT_H
#define IDEALLOC_PLACEMENT_H

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "idealloc/job.h"

namespace idealloc {

// A solved placement: an offset per job id, plus the resulting makespan.
struct Placement {
    std::unordered_map<Id, Offset> offsets;
    Size makespan = 0; // peak address reached == max memory usage M

    [[nodiscard]] bool empty() const noexcept { return offsets.empty(); }
};

// Fragmentation of a placement relative to an instance's lower bound (Eq. 2).
[[nodiscard]] inline Size fragmentation(Size makespan, Size load) noexcept {
    return makespan >= load ? makespan - load : 0;
}

// Interval graph coloring. Assumes (but does not require) that all jobs share a
// size; it assigns each job the lowest "row" not occupied by a currently-live
// job, reusing rows freed by de-allocations. For equal sizes this is optimal.
// Offsets are row_index * row_height, where row_height is the common size (or,
// if sizes differ, the max size -- keeping the packing valid but not optimal).
Placement interval_graph_coloring(const std::vector<Job>& jobs);

// First-fit placement over jobs in the given order. For each job in turn, find
// the already-placed jobs it conflicts with in time and drop it at the lowest
// address gap that (a) is large enough and (b) satisfies the job's alignment.
// `start` is the base address to which offsets are relative.
//
// Conflict lookup uses an internal augmented interval tree built incrementally
// as jobs are placed -- O(n log n + total-overlaps) time and O(n) memory, with
// no precomputed interference graph. `seed` randomizes the tree's balancing
// priorities (it does not affect the result, only the tree shape).
Placement first_fit(const std::vector<Job>& jobs_in_order,
                    Offset start,
                    std::uint64_t seed = 0);

} // namespace idealloc

#endif // IDEALLOC_PLACEMENT_H
