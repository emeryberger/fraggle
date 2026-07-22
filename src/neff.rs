//! Neuron NEFF memory-plan (`def.json`) ingestion.
//!
//! After neuronx-cc places every buffer, the final DRAM layout is baked into the
//! compiled NEFF. `NeffInfo(neff).getDefJson()` (from the neuronxcc Python
//! package) extracts a `def.json` whose top-level `var` map holds every placed
//! buffer:
//!
//! ```json
//! { "var": {
//!     "<buffer name>": {
//!        "type": "virtual" | "input" | "output" | "file" | "state-buffer" | ...,
//!        "size": <bytes>,
//!        "backing_variable_off": <DRAM offset>,   // present for placed buffers
//!        "backing_buf": <area> | null,            // which backing area, if any
//!        "fabric_path": <area> | null,
//!        "var_id": <int>
//!     }, ... } }
//! ```
//!
//! This is the *achieved* placement: Neuron's own allocator output. Extract it
//! with the bundled `scripts/neff_defjson.py` (a thin `NeffInfo` wrapper) and
//! feed the resulting file here.
//!
//! IMPORTANT -- what this gives and does NOT give:
//!  * ACHIEVED footprint: peak of (offset + size) over placed `virtual` buffers
//!    in the main DRAM area. This is real and exact.
//!  * Packing density: sum(size) / peak. Neuron reuses addresses across time, so
//!    the sum of all buffer sizes exceeds the peak; the ratio shows how hard the
//!    allocator is already working.
//!  * It does NOT carry per-buffer lifetimes (the `ops` field is empty and there
//!    is no schedule here), so idealloc cannot re-pack these buffers for the
//!    ACHIEVABLE figure from this file alone. Lifetimes come from the HLO
//!    LiveRangeReport (a different, HLO-level buffer set) -- see `hlo.rs`. The two
//!    are not the same buffer universe, so do not subtract one from the other.

use std::io::Read;

/// Summary of Neuron's achieved DRAM placement, read from a NEFF `def.json`.
pub struct AchievedPlan {
    /// Peak (offset + size) over placed DRAM buffers -- the achieved footprint.
    pub footprint: u64,
    /// Sum of all placed buffer sizes (exceeds footprint due to address reuse).
    pub total_size: u64,
    /// Number of placed DRAM buffers considered.
    pub placed: usize,
}

impl AchievedPlan {
    /// Address reuse factor: how many times, on average, each footprint byte is
    /// reused across the schedule. > 1 means the allocator packs buffers that are
    /// live at different times into the same addresses.
    pub fn reuse_factor(&self) -> f64 {
        if self.footprint == 0 {
            0.0
        } else {
            self.total_size as f64 / self.footprint as f64
        }
    }
}

/// Minimal JSON reader for `def.json`. It is a large machine-generated file; we
/// avoid a full serde dependency and scan the `var` object's entries for the
/// three fields we need (type, size, backing_variable_off). Robust to field
/// order and to the presence of the huge sibling instruction/debug sections,
/// which we skip.
///
/// We only count buffers that are (a) `type == "virtual"` (the transient DRAM
/// working set -- inputs/outputs/constants are separate categories) and (b) have
/// a `backing_variable_off` (i.e. are actually placed).
pub fn parse_def_json<R: Read>(mut reader: R) -> Result<AchievedPlan, String> {
    let mut text = String::new();
    reader
        .read_to_string(&mut text)
        .map_err(|e| format!("read error: {e}"))?;

    // Use serde_json for correctness on a file this large and nested; the flat
    // hand-scan used for JSONL traces would be fragile here.
    let v: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("def.json parse error: {e}"))?;
    let var = v
        .get("var")
        .and_then(|x| x.as_object())
        .ok_or("def.json has no top-level \"var\" object")?;

    let mut footprint: u64 = 0;
    let mut total_size: u64 = 0;
    let mut placed = 0usize;
    for (_name, entry) in var {
        let Some(obj) = entry.as_object() else { continue };
        if obj.get("type").and_then(|t| t.as_str()) != Some("virtual") {
            continue;
        }
        // Only the main DRAM area (no separate fabric_path / backing_buf): those
        // are distinct backing regions with their own address spaces.
        let has_area = obj.get("fabric_path").is_some_and(|x| !x.is_null())
            || obj.get("backing_buf").is_some_and(|x| !x.is_null());
        if has_area {
            continue;
        }
        let Some(off) = obj.get("backing_variable_off").and_then(|x| x.as_u64()) else {
            continue; // not placed
        };
        let size = obj.get("size").and_then(|x| x.as_u64()).unwrap_or(0);
        footprint = footprint.max(off + size);
        total_size += size;
        placed += 1;
    }

    if placed == 0 {
        return Err("def.json contained no placed virtual DRAM buffers".into());
    }
    Ok(AchievedPlan { footprint, total_size, placed })
}
