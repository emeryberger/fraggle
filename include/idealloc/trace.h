// -*- C++ -*-
//
// Trace ingestion: turn an allocation trace (the fragmetrics JSONL schema) into
// idealloc Jobs, so the achievable non-moving footprint of a real workload can
// be measured against what an online allocator actually achieved.
//
// Trace schema (one JSON object per line):
//   {"ts": 0, "op": "alloc", "id": 1, "size": 64}
//   {"ts": 1, "op": "alloc", "id": 2, "size": 64, "addr": 64}
//   {"ts": 2, "op": "free",  "id": 1}
//
//   ts   -- monotonic event index; only ordering matters.
//   op   -- "alloc" | "free".
//   id   -- object id, unique AMONG LIVE OBJECTS (may be reused after free).
//   size -- positive, on alloc only.
//   addr -- OPTIONAL. If present, the trace already carries a placement (e.g.
//           from a real allocator); we use it to report the ACHIEVED footprint.
//
#ifndef IDEALLOC_TRACE_H
#define IDEALLOC_TRACE_H

#include <istream>
#include <optional>
#include <vector>

#include "idealloc/job.h"

namespace idealloc {

// One allocation episode recovered from a trace: a single object's lifetime.
// Because a trace id may be reused after a free, each alloc..free pair becomes
// its own episode with a fresh, unique job id.
struct Episode {
    Id job_id = 0;             // fresh id assigned per episode
    Id trace_id = 0;           // the id as it appeared in the trace
    Size size = 0;
    Time alloc_ts = 0;
    Time free_ts = 0;          // exclusive: object not live at free_ts
    std::optional<Offset> achieved_addr; // if the trace carried one
    bool never_freed = false;  // still live at end of trace
};

struct Trace {
    std::vector<Episode> episodes;
    Time last_ts = 0;
    bool any_addresses = false; // did any alloc carry an addr?
};

// Parse a JSONL trace. Alloc events are paired with the next free of the same
// trace id; objects never freed are given a lifetime extending one past the
// last event. Throws std::runtime_error on malformed input.
Trace parse_jsonl_trace(std::istream& in);

// Convert recovered episodes to Jobs in idealloc's exclusive lifetime
// semantics. A malloc trace is start-inclusive / end-exclusive (an object is
// live at its alloc instant, not at its free instant), so we convert from
// Semantics::StartInclusive.
std::vector<Job> episodes_to_jobs(const Trace& trace);

// The footprint a real allocator ACHIEVED, if the trace carried addresses:
// the peak of (addr + size) over all live objects. Returns nullopt if the
// trace had no addresses. This is the "achieved" rung of the gap.
std::optional<Size> achieved_footprint(const Trace& trace);

} // namespace idealloc

#endif // IDEALLOC_TRACE_H
