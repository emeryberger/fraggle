//! Neuron / XLA HLO memory-plan ingestion.
//!
//! The Neuron compiler (neuronx-cc) computes a whole-graph liveness plan and can
//! emit it as `LiveRangeReport_PostHloPart.txt` in its intermediate directory
//! (`~/neuronxcc-*/`). That report is exactly the input idealloc needs: per
//! logical schedule step ("partition"), which intermediate tensors are live and
//! how big each is. We turn it into the same `Episode`/`Trace` representation the
//! JSONL path produces, so the whole downstream pipeline (episodes -> JobSet ->
//! solve -> gap report) is reused.
//!
//! Report format (verified against neuronx-cc 2.21):
//! ```text
//! *** HLO Partition Intermediate Tensor Lifetimes Report ***
//!
//! Num Partitions: 77 Num Intermediates: 1022
//! ...
//! Part[0] #Live 19 TotByts 73521484
//!   intermediate0 get-tuple-element.10459:0 5120
//!   intermediate1 custom-call.798:0 81920
//!   ...
//! Part[1] #Live 24 TotByts 89250134
//!   ...
//! ```
//!
//! Each `Part[k]` is a logical timestep; the indented lines list the tensors live
//! at step `k` as `<intermediateN> <hlo_name>:<idx> <size_bytes>`. A tensor's
//! lifetime is the span of partitions in which it appears. In this compiler's
//! output those spans are contiguous (a tensor live at steps i and k is live at
//! every step in between), so birth = first partition, death = last partition.
//!
//! Lifetime is in LOGICAL schedule-step units, not wall-clock -- which is exactly
//! what DSA wants. We emit an alloc at `birth` and a free at `death + 1`
//! (half-open), matching XLA's own HeapSimulator convention.
//!
//! What this gives: the ACHIEVABLE footprint for a real Neuron graph, at
//! HLO-tensor granularity. It does NOT carry the compiler's chosen offsets (those
//! are assigned in a later allocation stage), so it has no `addr` -- fraggle
//! reports the achievable floor from it. Achieved-offset extraction is a separate
//! source (post-allocation plan / NEFF).

use std::collections::HashMap;
use std::io::BufRead;

use crate::trace::{Episode, Lifetimes, Trace};

/// Parse a `LiveRangeReport_PostHloPart.txt` into a `Trace` of episodes.
///
/// Non-contiguous lifetimes (a tensor that disappears and reappears) would make
/// a single birth/death span unsound; we detect and reject them rather than
/// silently over-report a buffer's liveness.
pub fn parse_live_range_report<R: BufRead>(reader: R) -> Result<Trace, String> {
    // For each tensor: min and max partition it is live in, and its size.
    struct Span {
        first: i64,
        last: i64,
        size: u64,
        count: i64, // number of partitions it appeared in (for contiguity check)
    }
    let mut spans: HashMap<String, Span> = HashMap::new();
    let mut order: Vec<String> = Vec::new(); // first-seen order, for stable ids
    let mut cur_part: Option<i64> = None;
    let mut max_part: i64 = -1;
    let mut saw_header = false;

    for (lineno, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("read error on line {}: {e}", lineno + 1))?;
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if t.starts_with("Part[") {
            // Part[<k>] #Live <n> TotByts <b>
            let k = t
                .strip_prefix("Part[")
                .and_then(|r| r.split(']').next())
                .and_then(|s| s.parse::<i64>().ok())
                .ok_or_else(|| format!("line {}: malformed Part header: {t:?}", lineno + 1))?;
            cur_part = Some(k);
            max_part = max_part.max(k);
            continue;
        }
        if t.starts_with("***") || t.starts_with("Num ") || t.starts_with("Each ")
            || t.starts_with("followed") || t.starts_with("intermediate name")
        {
            saw_header = true;
            continue;
        }
        // A live-tensor entry (only meaningful once we're inside a Part).
        let Some(part) = cur_part else { continue };
        // Format: <intermediateN> <hlo_name>:<idx> <size_bytes>
        // The hlo name can itself contain no spaces; split into 3 whitespace
        // fields from the right so a stray space in the label can't misparse.
        let fields: Vec<&str> = t.split_whitespace().collect();
        if fields.len() < 3 {
            continue; // not a tensor line
        }
        let size: u64 = match fields[fields.len() - 1].parse() {
            Ok(v) => v,
            Err(_) => continue, // last field isn't a size -> not a tensor line
        };
        // Key by the HLO tensor name (second-to-last field); this is what makes
        // the lifetime an HLO-level tensor lifetime, and is stable across parts.
        let key = fields[fields.len() - 2].to_string();

        match spans.get_mut(&key) {
            Some(s) => {
                s.first = s.first.min(part);
                s.last = s.last.max(part);
                s.count += 1;
                // sizes should be constant across parts; keep the max defensively
                s.size = s.size.max(size);
            }
            None => {
                order.push(key.clone());
                spans.insert(key, Span { first: part, last: part, size, count: 1 });
            }
        }
    }

    if !saw_header && spans.is_empty() {
        return Err("not a LiveRangeReport (no partitions found)".into());
    }
    if spans.is_empty() {
        return Err("LiveRangeReport contained no live tensors".into());
    }

    // Build episodes. Reject non-contiguous lifetimes (span length must equal the
    // number of partitions the tensor appeared in).
    let mut trace = Trace::default();
    // The report already states per-step liveness (partition k lists exactly the
    // tensors live at k), so the coordinates are exclusive as-is -- no shift.
    trace.lifetimes = Lifetimes::Exclusive;
    let mut job_id: u32 = 1;
    let mut noncontig = 0u64;
    for key in &order {
        let s = &spans[key];
        let span_len = s.last - s.first + 1;
        if span_len != s.count {
            noncontig += 1;
        }
        trace.episodes.push(Episode {
            job_id,
            trace_id: job_id as u64, // synthetic; the report has no numeric id
            size: s.size,
            // Logical schedule steps. The tensor is live on partitions
            // [first, last] inclusive; as exclusive coordinates that is
            // (first, last+1), which downstream uses directly (Lifetimes::
            // Exclusive) so the solver's open-interval overlap equals inclusive
            // range intersection.
            alloc_ts: s.first,
            free_ts: s.last + 1,
            achieved_addr: None, // report carries no offsets
            never_freed: false,
        });
        job_id = job_id
            .checked_add(1)
            .ok_or("report exceeds u32 episode-id capacity")?;
    }
    trace.last_ts = max_part + 1;

    if noncontig > 0 {
        return Err(format!(
            "{noncontig} tensor(s) have non-contiguous lifetimes; a single \
             birth/death span would over-report their liveness. This compiler \
             output was assumed contiguous -- please report this input."
        ));
    }

    Ok(trace)
}
