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

#[derive(Default)]
pub struct Trace {
    pub episodes: Vec<Episode>,
    pub last_ts: i64,
    pub any_addresses: bool,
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

/// The footprint a real allocator ACHIEVED, if the trace carried addresses:
/// the peak of `addr + size` over all placed objects. `None` if no addresses.
pub fn achieved_footprint(trace: &Trace) -> Option<u64> {
    let mut peak = 0u64;
    let mut seen = false;
    for ep in &trace.episodes {
        if let Some(addr) = ep.achieved_addr {
            peak = peak.max(addr + ep.size);
            seen = true;
        }
    }
    seen.then_some(peak)
}
