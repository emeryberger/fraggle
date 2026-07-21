#include "idealloc/job.h"

#include <algorithm>
#include <unordered_map>

namespace idealloc {

std::vector<Event> make_events(const std::vector<Job>& jobs) {
    std::vector<Event> events;
    events.reserve(jobs.size() * 2);
    for (const auto& j : jobs) {
        events.push_back(Event{j.start, j.id, /*is_dealloc=*/false});
        events.push_back(Event{j.end, j.id, /*is_dealloc=*/true});
    }
    std::sort(events.begin(), events.end());
    return events;
}

Size max_load(const std::vector<Job>& jobs) {
    // Single event sweep. Because de-allocations sort before allocations at the
    // same coordinate (Event::operator<), a job dying at t and one born at t are
    // never both counted -- which is exactly exclusive lifetime semantics.
    std::unordered_map<Id, Size> size_by_id;
    size_by_id.reserve(jobs.size());
    for (const auto& j : jobs) size_by_id[j.id] = j.size;

    const auto events = make_events(jobs);
    Size current = 0;
    Size peak = 0;
    for (const auto& e : events) {
        if (e.is_dealloc) {
            current -= size_by_id[e.job];
        } else {
            current += size_by_id[e.job];
            peak = std::max(peak, current);
        }
    }
    return peak;
}

} // namespace idealloc
