//! fraggle -- measure the gap between ACHIEVED and ACHIEVABLE fragmentation for
//! an allocation trace.
//!
//! Given a trace (fragmetrics JSONL schema) it reports, in bytes:
//!
//!   L (max load)          theoretical floor -- peak of concurrently-live bytes.
//!   achievable (idealloc) smallest footprint reachable WITHOUT moving any
//!                         buffer -- the honest target for a non-moving allocator.
//!   achieved (trace)      what the real allocator reserved, if the trace carried
//!                         addresses.
//!
//! and the two gaps that matter:
//!
//!   unavoidable = achievable - L         (fragmentation intrinsic to workload)
//!   avoidable   = achieved - achievable  (what a better static plan would save)
//!
//! The achievable figure is produced by the authors' reference idealloc solver
//! (the `coreba` crate), called directly.

mod hlo;
mod neff;
mod trace;

use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::process::ExitCode;

use coreba::{ByteSteps, Job};

/// RAII guard that redirects the process's stdout (fd 1) to stderr (fd 2) for
/// its lifetime, restoring the original stdout on drop. Used to keep coreba's
/// progress prints off fraggle's machine-readable stdout report. Flushes Rust's
/// own stdout first so no buffered fraggle output is misrouted.
struct StdoutToStderr {
    saved_stdout: i32,
}

impl StdoutToStderr {
    fn new() -> Self {
        use std::io::Write as _;
        let _ = std::io::stdout().flush();
        // SAFETY: dup/dup2 on the standard descriptors; failures are tolerated
        // (worst case the chatter stays on stdout, never a crash).
        unsafe {
            let saved = libc::dup(1);
            libc::dup2(2, 1);
            StdoutToStderr { saved_stdout: saved }
        }
    }
}

impl Drop for StdoutToStderr {
    fn drop(&mut self) {
        // SAFETY: restore fd 1 from the saved copy, then close the copy.
        unsafe {
            libc::fflush(std::ptr::null_mut()); // flush C-side stdio (coreba)
            if self.saved_stdout >= 0 {
                libc::dup2(self.saved_stdout, 1);
                libc::close(self.saved_stdout);
            }
        }
    }
}

/// Input trace format.
#[derive(Clone, Copy, PartialEq)]
enum Format {
    /// fragmetrics JSONL alloc/free stream (default).
    Jsonl,
    /// Neuron `LiveRangeReport_PostHloPart.txt` (whole-graph HLO liveness).
    HloLiveRange,
    /// Neuron NEFF `def.json` (achieved DRAM placement; no lifetimes).
    NeffPlan,
}

/// Parsed command line.
struct Args {
    trace_path: String,
    format: Format,
    max_frag: f64,
    start: ByteSteps,
    max_lives: u32,
    emit_resolved: Option<String>,
    ignore_addresses: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        trace_path: String::new(),
        format: Format::Jsonl,
        max_frag: 1.0,
        // One iteration: extra iterations rarely improve the gap, so a single
        // box-unbox-place pass is the right cost/quality point (see README).
        max_lives: 1,
        start: 0,
        emit_resolved: None,
        ignore_addresses: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut want = |what: &str| {
            args.next()
                .ok_or_else(|| format!("missing value for {what}"))
        };
        match arg.as_str() {
            "-l" | "--max-lives" => a.max_lives = want("-l")?.parse().map_err(|_| "bad -l")?,
            "-f" | "--max-frag" => a.max_frag = want("-f")?.parse().map_err(|_| "bad -f")?,
            "--start" => a.start = want("--start")?.parse().map_err(|_| "bad --start")?,
            "--format" => {
                a.format = match want("--format")?.as_str() {
                    "jsonl" => Format::Jsonl,
                    "hlo-liverange" | "hlo" => Format::HloLiveRange,
                    "neff-plan" | "neff" => Format::NeffPlan,
                    other => return Err(format!(
                        "unknown --format {other:?} (jsonl | hlo-liverange | neff-plan)"
                    )),
                }
            }
            "--emit-resolved" => a.emit_resolved = Some(want("--emit-resolved")?),
            "--ignore-addresses" => a.ignore_addresses = true,
            "-h" | "--help" => return Err("help".into()),
            other if other.starts_with('-') && other != "-" => {
                return Err(format!("unknown flag {other}"));
            }
            other => a.trace_path = other.to_string(),
        }
    }
    if a.trace_path.is_empty() {
        return Err("no trace path given".into());
    }
    if a.max_frag < 1.0 {
        return Err("--max-frag must be >= 1.0".into());
    }
    Ok(a)
}

fn usage() {
    eprintln!(
        "usage: fraggle TRACE [-l ITERS] [-f MAXFRAG] [--start ADDR]\n\
         \x20                     [--format jsonl|hlo-liverange] [--ignore-addresses]\n\
         \x20                     [--emit-resolved OUT.jsonl]\n\
         \x20 reads '-' as stdin. Reports achieved vs achievable fragmentation.\n\
         \x20 --format FMT   input format (default jsonl):\n\
         \x20                  jsonl         fragmetrics alloc/free JSONL stream\n\
         \x20                  hlo-liverange Neuron LiveRangeReport_PostHloPart.txt\n\
         \x20                  neff-plan     Neuron NEFF def.json (achieved placement)\n\
         \x20 -l ITERS      box-unbox-place iterations (default 1; more rarely helps)\n\
         \x20 -f MAXFRAG    early-stop makespan/load ratio (default 1.0)\n\
         \x20 --ignore-addresses   ignore any addr fields; report achievable floor only\n\
         \x20                      (use for raw malloc traces: heap pointers span\n\
         \x20                       discontiguous arenas and are not a real footprint)\n\
         \x20 --emit-resolved OUT   write an address-resolved trace for fragmetrics"
    );
}

fn human(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    let v = bytes as f64;
    if v >= KIB * KIB * KIB {
        format!("{:.2} GiB", v / (KIB * KIB * KIB))
    } else if v >= KIB * KIB {
        format!("{:.2} MiB", v / (KIB * KIB))
    } else if v >= KIB {
        format!("{:.2} KiB", v / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Probe whether coreba crashes on this input, by re-executing fraggle itself
/// with FRAGGLE_PROBE=1 (which runs the plain solve and aborts with 101 on a
/// panic, even one raised on a rayon worker). Returns true if the child crashed,
/// meaning we should inject a dummy job on the real solve. Reads from stdin ("-")
/// are not re-runnable, so we conservatively return true there (safe: the dummy
/// is result-neutral, it only affects --emit-resolved tightness).
fn plain_solve_crashes(trace_path: &str, format: Format) -> bool {
    if trace_path == "-" {
        return true;
    }
    let exe = match std::env::current_exe() {
        Ok(e) => e,
        Err(_) => return false,
    };
    let fmt = match format {
        Format::Jsonl => "jsonl",
        Format::HloLiveRange => "hlo-liverange",
        Format::NeffPlan => "neff-plan",
    };
    let status = std::process::Command::new(exe)
        .arg(trace_path)
        .args(["--format", fmt])
        .env("FRAGGLE_PROBE", "1")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
    match status {
        Ok(s) => !s.success(), // non-zero (incl. 101 abort) => crashed
        Err(_) => false,
    }
}

fn pct(num: u64, den: u64) -> f64 {
    if den == 0 {
        0.0
    } else {
        100.0 * num as f64 / den as f64
    }
}

/// Report Neuron's achieved DRAM placement from a NEFF `def.json`.
fn report_neff_plan(args: &Args) -> Result<(), String> {
    let plan = if args.trace_path == "-" {
        neff::parse_def_json(std::io::stdin().lock())?
    } else {
        let f = File::open(&args.trace_path)
            .map_err(|e| format!("cannot open {}: {e}", args.trace_path))?;
        neff::parse_def_json(BufReader::new(f))?
    };
    let out = std::io::stdout();
    let mut o = out.lock();
    let _ = writeln!(o, "fraggle NEFF plan report");
    let _ = writeln!(o, "  source:           {}", args.trace_path);
    let _ = writeln!(o, "  placed buffers:   {}", plan.placed);
    let _ = writeln!(o);
    let _ = writeln!(
        o,
        "  achieved:         {:<14}  Neuron's DRAM footprint (peak offset+size)",
        human(plan.footprint)
    );
    let _ = writeln!(
        o,
        "  sum of sizes:     {:<14}  total bytes requested across the schedule",
        human(plan.total_size)
    );
    let _ = writeln!(
        o,
        "  address reuse:    {:.2}x          the allocator packs {:.2}x its footprint",
        plan.reuse_factor(),
        plan.reuse_factor()
    );
    let _ = writeln!(o);
    let _ = writeln!(
        o,
        "  note: def.json carries offsets + sizes but no per-buffer lifetimes,\n   \
         so the achievable footprint cannot be re-solved from this file. Use the\n   \
         HLO LiveRangeReport (--format hlo-liverange) for achievable; the two are\n   \
         different buffer granularities and are not directly comparable."
    );
    Ok(())
}

fn run() -> Result<(), String> {
    let args = parse_args()?;

    // --- NEFF plan: a distinct report (achieved footprint + packing density);
    // no lifetimes, so nothing to solve. Handle it and return. ---
    if args.format == Format::NeffPlan {
        return report_neff_plan(&args);
    }

    // --- Ingest (parser chosen by --format) ---
    let parse = |r: Box<dyn BufRead>| -> Result<trace::Trace, String> {
        match args.format {
            Format::Jsonl => trace::parse_jsonl(r),
            Format::HloLiveRange => hlo::parse_live_range_report(r),
            Format::NeffPlan => unreachable!("handled above"),
        }
    };
    let trace = if args.trace_path == "-" {
        parse(Box::new(BufReader::new(std::io::stdin().lock())))?
    } else {
        let f = File::open(&args.trace_path)
            .map_err(|e| format!("cannot open {}: {e}", args.trace_path))?;
        parse(Box::new(BufReader::new(f)))?
    };

    if trace.episodes.is_empty() {
        return Err("trace has no allocation episodes".into());
    }

    // --- Build the solver's JobSet directly from episodes. ---
    // coreba is fully exclusive ("memory is not live at the extremes"): a job is
    // live on the open interval (birth, death). We map each episode so the
    // solver's overlap test matches the source's real conflict relation:
    //
    //   StartInclusive (a malloc request stream, live at alloc_ts): shift birth
    //     left by one so the object is live from alloc_ts onward.
    //   Exclusive (a per-step liveness report where alloc_ts=first live step and
    //     free_ts=last+1): use the coordinates as-is. Then coreba's overlap
    //     (a.birth < b.death && b.birth < a.death) reduces exactly to
    //     inclusive-range intersection of the live-step ranges.
    let start_inclusive = trace.lifetimes == trace::Lifetimes::StartInclusive;
    // Map each episode to a coreba Job. coreba is fully exclusive ("memory is not
    // live at the extremes"): a job is live on the open interval (birth, death).
    let make_jobs = || -> Vec<Job> {
        trace
            .episodes
            .iter()
            .map(|ep| {
                let birth = if start_inclusive { ep.alloc_ts - 1 } else { ep.alloc_ts };
                let mut death = ep.free_ts;
                if death <= birth + 1 {
                    death = birth + 2;
                }
                let mut j = Job::new();
                j.size = ep.size as ByteSteps;
                j.req_size = ep.size as ByteSteps;
                j.birth = birth.max(0) as ByteSteps;
                j.death = death.max(1) as ByteSteps;
                j.id = ep.job_id;
                j
            })
            .collect()
    };

    let load = {
        let js = coreba::jobset::init(make_jobs())
            .map_err(|e| format!("invalid jobs: {e:?}"))?;
        coreba::get_load(&js) as u64
    };

    // --- Solve. -----------------------------------------------------------
    // coreba::idealloc prints progress to stdout (redirect fd 1 -> fd 2 so our
    // report stays clean) and, on some low-size-spread overlapping instances,
    // panics with "cannot sample empty range" (see the upstream bug we filed).
    // That panic often lands on a rayon worker, which ABORTS the whole process,
    // so an in-process catch_unwind cannot save us. To stay robust we first run
    // the solve in a throwaway child process (FRAGGLE_PROBE=1); if the child
    // crashes we skip the in-process solve entirely and report the max-load
    // lower bound honestly, rather than aborting fraggle.
    let is_probe = std::env::var("FRAGGLE_PROBE").is_ok();
    if is_probe {
        // Child probe: attempt the solve; a panic (even on a worker) exits != 0,
        // which the parent detects. On success, exit 0.
        let js = coreba::jobset::init(make_jobs())
            .map_err(|e| format!("invalid jobs: {e:?}"))?;
        let _guard = StdoutToStderr::new();
        coreba::algo::idealloc(js, args.max_frag, args.start, args.max_lives);
        return Ok(());
    }
    let will_crash = plain_solve_crashes(&args.trace_path, args.format);
    let (registry, achievable, solver_ok) = if will_crash {
        eprintln!(
            "warning: the idealloc solver cannot place this instance (a known upstream\n\
             \x20        crash on some overlapping low-size-spread sets:\n\
             \x20        https://github.com/cappadokes/idealloc/issues/7). Reporting the\n\
             \x20        max-load lower bound as the achievable floor -- a valid lower\n\
             \x20        bound, not a proven-tight placement."
        );
        (None, load, false)
    } else {
        let js = coreba::jobset::init(make_jobs())
            .map_err(|e| format!("invalid jobs: {e:?}"))?;
        let solved = {
            let _guard = StdoutToStderr::new();
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                coreba::algo::idealloc(js, args.max_frag, args.start, args.max_lives)
            }))
        };
        match solved {
            Ok((reg, m)) => (Some(reg), m as u64, true),
            // The probe said it was safe but it panicked anyway: degrade honestly.
            Err(_) => {
                eprintln!(
                    "warning: the idealloc solver could not place this instance; \
                     reporting the\n         max-load lower bound as the achievable floor."
                );
                (None, load, false)
            }
        }
    };

    // --- Decide whether the trace's addresses describe a real footprint. ---
    // Raw malloc traces scatter pointers across discontiguous arenas, so their
    // naive footprint is dominated by inter-arena gaps and is not meaningful.
    // Honor an explicit --ignore-addresses, and otherwise auto-detect: if more
    // than 50% of the addressed span is gaps, treat the trace as address-free
    // and warn, rather than report a garbage "achieved" figure.
    let achieved = if args.ignore_addresses {
        None
    } else {
        match trace::address_gap_fraction(&trace) {
            Some(gap) if gap > 0.5 => {
                eprintln!(
                    "warning: addresses span discontiguous regions ({:.0}% of the \n\
                     addressed range is gaps between arenas), so they do not describe a\n\
                     single contiguous footprint. Ignoring them and reporting the\n\
                     achievable floor only. Pass --ignore-addresses to silence this, or\n\
                     replay the request stream through a reference allocator for a\n\
                     meaningful 'achieved' figure.",
                    gap * 100.0
                );
                None
            }
            _ => trace::achieved_footprint(&trace),
        }
    };

    // --- Report (stdout). ---
    let out = std::io::stdout();
    let mut o = out.lock();
    let _ = writeln!(o, "fraggle gap report");
    let _ = writeln!(
        o,
        "  trace:            {}",
        if args.trace_path == "-" {
            "<stdin>"
        } else {
            &args.trace_path
        }
    );
    let _ = writeln!(o, "  episodes:         {}", trace.episodes.len());
    let _ = writeln!(o);
    let _ = writeln!(
        o,
        "  L (max load):     {:<14}  theoretical floor",
        human(load)
    );
    let _ = writeln!(
        o,
        "  achievable:       {:<14}  idealloc, non-moving   (frag {:.2}% over L)",
        human(achievable),
        pct(achievable.saturating_sub(load), load)
    );
    if let Some(ach) = achieved {
        let _ = writeln!(
            o,
            "  achieved:         {:<14}  real allocator         (frag {:.2}% over L)",
            human(ach),
            pct(ach.saturating_sub(load), load)
        );
        let _ = writeln!(o);
        let unavoidable = achievable.saturating_sub(load);
        let avoidable = ach.saturating_sub(achievable);
        let _ = writeln!(
            o,
            "  unavoidable gap:  {:<14}  (achievable - L)      intrinsic to workload",
            human(unavoidable)
        );
        let _ = writeln!(
            o,
            "  avoidable gap:    {:<14}  (achieved - achievable)  a better plan would save this",
            human(avoidable)
        );
        if ach > 0 {
            let _ = writeln!(
                o,
                "  headroom:         {:.2}% of achieved footprint is avoidable",
                pct(avoidable, ach)
            );
        }
    } else {
        let _ = writeln!(o);
        let _ = writeln!(
            o,
            "  (trace carried no addresses -- achieved footprint unknown;\n   \
             report shows the achievable floor only. Replay the emitted\n   \
             resolved trace through your real allocator to get 'achieved'.)"
        );
    }

    // --- Emit address-resolved trace for the fragmetrics pipeline. ---
    if let Some(path) = args.emit_resolved {
        match &registry {
            Some(reg) => {
                emit_resolved(&trace, reg, args.start, &path)?;
                eprintln!("wrote address-resolved trace to {path}");
            }
            None => eprintln!(
                "note: --emit-resolved skipped (solver did not produce a placement)"
            ),
        }
    }
    let _ = solver_ok;
    Ok(())
}

/// Re-emit the trace with idealloc's offsets baked into each alloc's `addr`.
fn emit_resolved(
    trace: &trace::Trace,
    registry: &coreba::PlacedJobRegistry,
    start: ByteSteps,
    path: &str,
) -> Result<(), String> {
    // Reconstruct the event stream (alloc + free per episode) in ts order,
    // frees before allocs at the same instant.
    let mut evs: Vec<(i64, bool, usize)> = Vec::with_capacity(trace.episodes.len() * 2);
    for (idx, ep) in trace.episodes.iter().enumerate() {
        evs.push((ep.alloc_ts, false, idx));
        evs.push((ep.free_ts, true, idx));
    }
    evs.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));

    let f = File::create(path).map_err(|e| format!("cannot write {path}: {e}"))?;
    let mut w = std::io::BufWriter::new(f);
    for (ts, is_free, idx) in evs {
        let ep = &trace.episodes[idx];
        if is_free {
            let _ = writeln!(w, "{{\"ts\":{ts},\"op\":\"free\",\"id\":{}}}", ep.trace_id);
        } else {
            let addr = registry
                .get(&ep.job_id)
                .map(|pj| pj.offset.get())
                .unwrap_or(start);
            let _ = writeln!(
                w,
                "{{\"ts\":{ts},\"op\":\"alloc\",\"id\":{},\"size\":{},\"addr\":{addr}}}",
                ep.trace_id, ep.size
            );
        }
    }
    w.flush().map_err(|e| format!("flush {path}: {e}"))?;
    Ok(())
}

fn main() -> ExitCode {
    // Silence the default panic printout: coreba panics are expected on some
    // degenerate instances and we handle them via catch_unwind, so the backtrace
    // noise would only confuse. Our own warning explains what happened.
    if std::env::var("FRAGGLE_DEBUG").is_err() {
        std::panic::set_hook(Box::new(|_| {}));
    }
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) if e == "help" => {
            usage();
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("fraggle: {e}");
            ExitCode::from(1)
        }
    }
}
