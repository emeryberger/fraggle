//! Trace ingestion: turn an allocation trace (the fragmetrics JSONL schema)
//! into idealloc jobs, so the achievable non-moving footprint of a real
//! workload can be measured against what an online allocator actually achieved.
//!
//! Trace schema (one JSON object per line):
//! ```text
//! {"ts": 0, "op": "alloc", "id": 1, "size": 64}
//! {"ts": 1, "op": "alloc", "id": 2, "size": 64, "addr": 64}
//! {"ts": 2, "op": "free",  "id": 1}
//! ```
//!
//! * `ts`   -- monotonic event index; only ordering matters.
//! * `op`   -- `"alloc"` | `"free"`.
//! * `id`   -- object id, unique AMONG LIVE OBJECTS (may be reused after free).
//! * `size` -- positive, on alloc only.
//! * `addr` -- OPTIONAL. If present, the trace already carries a placement
//!             (e.g. from a real allocator); used to report the ACHIEVED footprint.

use std::collections::HashMap;
use std::io::BufRead;

/// One allocation episode recovered from a trace: a single object's lifetime.
/// Because a trace id may be reused after a free, each alloc..free pair becomes
/// its own episode with a fresh, dense job id.
#[derive(Clone, Debug)]
pub struct Episode {
    /// Fresh dense id assigned per episode (fits the solver's u32 id space).
    pub job_id: u32,
    /// The id as it appeared in the trace (may be a 64-bit pointer).
    pub trace_id: u64,
    pub size: u64,
    pub alloc_ts: i64,
    /// Exclusive: object not live at this instant.
    pub free_ts: i64,
    /// Address the real allocator used, if the trace carried one.
    pub achieved_addr: Option<u64>,
    /// Still live at end of trace.
    pub never_freed: bool,
}

/// Lifetime semantics of the episodes' (alloc_ts, free_ts) coordinates.
#[derive(Clone, Copy, PartialEq, Default)]
pub enum Lifetimes {
    /// Live at alloc_ts, not at free_ts (a malloc request stream). Must be
    /// shifted to exclusive before handing to the solver.
    #[default]
    StartInclusive,
    /// Already exclusive: the source's own liveness per step, no shift needed
    /// (e.g. a per-partition liveness report where step k lists exactly the
    /// buffers live at k).
    Exclusive,
}

#[derive(Default)]
pub struct Trace {
    pub episodes: Vec<Episode>,
    pub last_ts: i64,
    pub any_addresses: bool,
    pub lifetimes: Lifetimes,
}

/// Minimal, dependency-free scan for a top-level field in one flat JSON object
/// line. Traces are machine-generated and flat, so a full JSON parser is
/// overkill; we find `"key"` and read the value after the colon. Returns the
/// value slice (unquoted for strings) or `None` if the key is absent.
fn find_field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let quoted = format!("\"{key}\"");
    let start = line.find(&quoted)? + quoted.len();
    let rest = line[start..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    if let Some(after_quote) = rest.strip_prefix('"') {
        // String value: up to the closing quote.
        let end = after_quote.find('"')?;
        Some(&after_quote[..end])
    } else {
        // Numeric / literal value: up to a delimiter.
        let end = rest
            .find(|c: char| c == ',' || c == '}' || c.is_whitespace())
            .unwrap_or(rest.len());
        Some(&rest[..end])
    }
}

/// Parse a JSONL trace. Alloc events are paired with the next free of the same
/// trace id; objects never freed are given a lifetime extending one past the
/// last event.
pub fn parse_jsonl<R: BufRead>(reader: R) -> Result<Trace, String> {
    let mut trace = Trace::default();
    // trace id -> index of its currently-open (still live) episode.
    let mut open: HashMap<u64, usize> = HashMap::new();
    let mut next_job_id: u32 = 1;
    let mut fallback_ts: i64 = 0;

    for (lineno, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("read error on line {}: {e}", lineno + 1))?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        let op = find_field(line, "op")
            .ok_or_else(|| format!("trace line {}: missing \"op\"", lineno + 1))?;
        let is_alloc = op == "alloc";
        let is_free = op == "free";
        if !is_alloc && !is_free {
            return Err(format!("trace line {}: unknown op {op:?}", lineno + 1));
        }

        let id: u64 = find_field(line, "id")
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| format!("trace line {}: missing/bad \"id\"", lineno + 1))?;

        let ts: i64 = find_field(line, "ts")
            .and_then(|s| s.parse().ok())
            .unwrap_or(fallback_ts);
        fallback_ts = ts + 1;
        trace.last_ts = trace.last_ts.max(ts);

        if is_alloc {
            let size: u64 = find_field(line, "size")
                .and_then(|s| s.parse().ok())
                .filter(|&s| s > 0)
                .ok_or_else(|| {
                    format!("trace line {}: alloc needs positive \"size\"", lineno + 1)
                })?;

            let achieved_addr = find_field(line, "addr").and_then(|s| s.parse::<u64>().ok());
            if achieved_addr.is_some() {
                trace.any_addresses = true;
            }

            // A live id must be unique; if the trace reuses an id without an
            // intervening free, close the stale episode at this instant.
            if let Some(stale_idx) = open.remove(&id) {
                let stale = &mut trace.episodes[stale_idx];
                stale.free_ts = ts;
                stale.never_freed = false;
            }

            open.insert(id, trace.episodes.len());
            trace.episodes.push(Episode {
                job_id: next_job_id,
                trace_id: id,
                size,
                alloc_ts: ts,
                free_ts: ts + 1, // provisional; fixed on matching free
                achieved_addr,
                never_freed: true,
            });
            next_job_id = next_job_id
                .checked_add(1)
                .ok_or("trace exceeds u32 episode-id capacity")?;
        } else {
            // free: pair with the open episode, or skip if unmatched (object
            // allocated before tracing began) -- matches fragmetrics replay.
            if let Some(idx) = open.remove(&id) {
                let ep = &mut trace.episodes[idx];
                ep.free_ts = ts;
                ep.never_freed = false;
            }
        }
    }

    // Objects still live at end of trace: extend their lifetime one past the
    // last observed event so they remain live to the very end.
    for &idx in open.values() {
        trace.episodes[idx].free_ts = trace.last_ts + 1;
    }
    Ok(trace)
}

/// The footprint a real allocator ACHIEVED, if the trace carried addresses.
///
/// Addresses are **rebased** to the lowest observed address before measuring:
/// footprint = peak of `(addr - base) + size`. This is essential because a
/// malloc tracer records raw heap pointers (e.g. 0x1_0080_0000), whose absolute
/// value is meaningless -- only the layout relative to the heap's low-water mark
/// matters. `None` if the trace carried no addresses.
///
/// This is an approximation of the true achieved footprint: the real heap may
/// span discontiguous regions (multiple mmap arenas), in which case peak minus
/// base overstates the reserved bytes. It is exact for a single contiguous arena
/// (the common case for the region-style allocators fraggle targets, and for
/// device-memory allocators like Neuron's).
pub fn achieved_footprint(trace: &Trace) -> Option<u64> {
    let base = trace
        .episodes
        .iter()
        .filter_map(|ep| ep.achieved_addr)
        .min()?;
    let mut peak = 0u64;
    for ep in &trace.episodes {
        if let Some(addr) = ep.achieved_addr {
            // addr >= base by construction of `base`.
            peak = peak.max((addr - base) + ep.size);
        }
    }
    Some(peak)
}

/// Fraction of the addressed span that is *not* covered by any object -- i.e.
/// how much of `[min_addr, max_addr+size)` falls in gaps between allocations.
///
/// A raw malloc trace records pointers scattered across several discontiguous
/// arenas (small vs. large size classes, separate mmap regions), so the naive
/// `peak - base` footprint is dominated by inter-arena gaps and is meaningless.
/// A genuinely address-resolved trace (from a single contiguous region, e.g. a
/// device-memory allocator) has near-zero gap coverage. fraggle uses this to
/// decide whether to trust the `addr` fields. Returns `None` if no addresses.
pub fn address_gap_fraction(trace: &Trace) -> Option<f64> {
    // Collect [addr, addr+size) intervals, sort, and sum covered bytes.
    let mut ivals: Vec<(u64, u64)> = trace
        .episodes
        .iter()
        .filter_map(|ep| ep.achieved_addr.map(|a| (a, a + ep.size)))
        .collect();
    if ivals.is_empty() {
        return None;
    }
    ivals.sort_unstable();
    let span_lo = ivals.first().unwrap().0;
    let span_hi = ivals.iter().map(|&(_, hi)| hi).max().unwrap();
    let span = span_hi.saturating_sub(span_lo);
    if span == 0 {
        return Some(0.0);
    }
    // Union of covered bytes (merge overlapping/adjacent intervals).
    let mut covered: u64 = 0;
    let mut cur = ivals[0];
    for &(lo, hi) in &ivals[1..] {
        if lo <= cur.1 {
            cur.1 = cur.1.max(hi);
        } else {
            covered += cur.1 - cur.0;
            cur = (lo, hi);
        }
    }
    covered += cur.1 - cur.0;
    Some(1.0 - covered as f64 / span as f64)
}
