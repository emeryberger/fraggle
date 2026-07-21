#include "idealloc/trace.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace idealloc {

namespace {

// Minimal, allocation-light scan for a top-level numeric or string field in one
// flat JSON object line. Traces are machine-generated and flat, so a full JSON
// parser would be overkill; we look for "key" and read the value after the
// colon. Returns false if the key is absent.
bool find_field(std::string_view line, std::string_view key,
                std::string_view& value_out) {
    // Search for the quoted key.
    std::string quoted;
    quoted.reserve(key.size() + 2);
    quoted.push_back('"');
    quoted.append(key);
    quoted.push_back('"');

    std::size_t pos = line.find(quoted);
    if (pos == std::string_view::npos) return false;
    pos += quoted.size();

    // Skip whitespace and the colon.
    while (pos < line.size() && (std::isspace((unsigned char)line[pos]))) ++pos;
    if (pos >= line.size() || line[pos] != ':') return false;
    ++pos;
    while (pos < line.size() && std::isspace((unsigned char)line[pos])) ++pos;
    if (pos >= line.size()) return false;

    if (line[pos] == '"') {
        // String value: read until the closing quote.
        std::size_t start = ++pos;
        while (pos < line.size() && line[pos] != '"') ++pos;
        value_out = line.substr(start, pos - start);
    } else {
        // Numeric / literal value: read until delimiter.
        std::size_t start = pos;
        while (pos < line.size() && line[pos] != ',' && line[pos] != '}' &&
               !std::isspace((unsigned char)line[pos]))
            ++pos;
        value_out = line.substr(start, pos - start);
    }
    return true;
}

bool parse_u64(std::string_view sv, std::uint64_t& out) {
    auto res = std::from_chars(sv.data(), sv.data() + sv.size(), out);
    return res.ec == std::errc{} && res.ptr == sv.data() + sv.size();
}

} // namespace

Trace parse_jsonl_trace(std::istream& in) {
    Trace trace;
    // Map trace id -> index of its currently-open episode (still live).
    std::unordered_map<Id, std::size_t> open;
    Id next_job_id = 1;
    std::string line;
    std::size_t lineno = 0;
    Time fallback_ts = 0; // used when a line omits "ts"

    while (std::getline(in, line)) {
        ++lineno;
        std::string_view sv(line);
        // Trim and skip blank lines.
        while (!sv.empty() && std::isspace((unsigned char)sv.front())) sv.remove_prefix(1);
        while (!sv.empty() && std::isspace((unsigned char)sv.back())) sv.remove_suffix(1);
        if (sv.empty()) continue;

        std::string_view v;
        if (!find_field(sv, "op", v))
            throw std::runtime_error("trace line " + std::to_string(lineno) +
                                     ": missing \"op\"");
        const bool is_alloc = (v == "alloc");
        const bool is_free = (v == "free");
        if (!is_alloc && !is_free)
            throw std::runtime_error("trace line " + std::to_string(lineno) +
                                     ": unknown op");

        std::uint64_t id = 0;
        if (!find_field(sv, "id", v) || !parse_u64(v, id))
            throw std::runtime_error("trace line " + std::to_string(lineno) +
                                     ": missing/bad \"id\"");

        Time ts = fallback_ts;
        std::uint64_t ts_u = 0;
        if (find_field(sv, "ts", v) && parse_u64(v, ts_u))
            ts = static_cast<Time>(ts_u);
        fallback_ts = ts + 1;
        trace.last_ts = std::max(trace.last_ts, ts);

        if (is_alloc) {
            std::uint64_t size = 0;
            if (!find_field(sv, "size", v) || !parse_u64(v, size) || size == 0)
                throw std::runtime_error("trace line " + std::to_string(lineno) +
                                         ": alloc needs positive \"size\"");

            Episode ep;
            ep.job_id = next_job_id++;
            ep.trace_id = id;
            ep.size = size;
            ep.alloc_ts = ts;
            ep.never_freed = true; // until a matching free arrives
            if (find_field(sv, "addr", v)) {
                std::uint64_t addr = 0;
                if (parse_u64(v, addr)) {
                    ep.achieved_addr = addr;
                    trace.any_addresses = true;
                }
            }
            // A live id must be unique; if the trace reuses an id without an
            // intervening free, close the stale episode at this instant.
            auto it = open.find(id);
            if (it != open.end()) {
                Episode& stale = trace.episodes[it->second];
                stale.free_ts = ts;
                stale.never_freed = false;
                open.erase(it);
            }
            open[id] = trace.episodes.size();
            trace.episodes.push_back(ep);
        } else { // free
            auto it = open.find(id);
            if (it == open.end())
                // Unmatched free (object allocated before tracing began).
                // Skip silently, matching fragmetrics' replay behavior.
                continue;
            Episode& ep = trace.episodes[it->second];
            ep.free_ts = ts;
            ep.never_freed = false;
            open.erase(it);
        }
    }

    // Objects still live at end of trace: extend their lifetime one past the
    // last observed event so they remain live to the very end.
    for (auto& [id, idx] : open) {
        trace.episodes[idx].free_ts = trace.last_ts + 1;
        // never_freed stays true (informational).
    }
    return trace;
}

std::vector<Job> episodes_to_jobs(const Trace& trace) {
    std::vector<Job> jobs;
    jobs.reserve(trace.episodes.size());
    for (const auto& ep : trace.episodes) {
        Job j;
        j.id = ep.job_id;
        j.size = ep.size;
        j.requested_size = ep.size;
        // Trace is start-inclusive / end-exclusive; convert to exclusive.
        Time s = ep.alloc_ts;
        Time e = ep.free_ts;
        to_exclusive(Semantics::StartInclusive, s, e);
        // Guard against degenerate zero-length lifetimes (alloc and free at the
        // same ts): give the object a minimal live span so it is a valid job.
        if (e <= s + 1) e = s + 2;
        j.start = s;
        j.end = e;
        jobs.push_back(j);
    }
    return jobs;
}

std::optional<Size> achieved_footprint(const Trace& trace) {
    if (!trace.any_addresses) return std::nullopt;
    // Peak reserved address = high-water mark of (addr + size) over every
    // episode that carried an address. This is the footprint the real
    // allocator actually reserved.
    Size peak = 0;
    bool seen = false;
    for (const auto& ep : trace.episodes) {
        if (ep.achieved_addr) {
            peak = std::max(peak, *ep.achieved_addr + ep.size);
            seen = true;
        }
    }
    return seen ? std::optional<Size>(peak) : std::nullopt;
}

} // namespace idealloc
