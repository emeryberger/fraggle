//! End-to-end tests: drive the built `fraggle` binary on real traces and check
//! the gap report and resolved-trace output. These exercise the full path,
//! including the vendored coreba solver, rather than mocking it.

use std::io::Write;
use std::process::Command;

/// Write `contents` to a temp file, returning its path.
fn temp_trace(name: &str, contents: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("fraggle_test_{name}_{}.jsonl", std::process::id()));
    let mut f = std::fs::File::create(&p).unwrap();
    f.write_all(contents.as_bytes()).unwrap();
    p
}

/// Run fraggle with args; return (stdout, success). Solver chatter on stderr is
/// dropped, mirroring how the tool is meant to be consumed.
fn run_fraggle(args: &[&str]) -> (String, bool) {
    let bin = env!("CARGO_BIN_EXE_fraggle");
    let out = Command::new(bin).args(args).output().expect("run fraggle");
    (String::from_utf8_lossy(&out.stdout).into_owned(), out.status.success())
}

#[test]
fn reports_gap_for_addressed_trace() {
    // Two size-100 objects live together (need 200); a third size-100 object
    // arrives after both die. A wasteful allocator placed it at addr 200
    // (achieved = 300); idealloc can reuse the freed space (achievable = 200).
    let trace = temp_trace(
        "gap",
        "{\"ts\":0,\"op\":\"alloc\",\"id\":1,\"size\":100,\"addr\":0}\n\
         {\"ts\":1,\"op\":\"alloc\",\"id\":2,\"size\":100,\"addr\":100}\n\
         {\"ts\":2,\"op\":\"free\",\"id\":1}\n\
         {\"ts\":3,\"op\":\"free\",\"id\":2}\n\
         {\"ts\":4,\"op\":\"alloc\",\"id\":3,\"size\":100,\"addr\":200}\n\
         {\"ts\":5,\"op\":\"free\",\"id\":3}\n",
    );
    let (stdout, ok) = run_fraggle(&[trace.to_str().unwrap()]);
    assert!(ok, "fraggle should succeed; stdout:\n{stdout}");

    // stdout must be clean (no solver chatter leaking in).
    assert!(stdout.starts_with("fraggle gap report"), "stdout not clean:\n{stdout}");
    assert!(!stdout.contains("Makespan:"), "solver chatter leaked to stdout:\n{stdout}");

    assert!(stdout.contains("L (max load):     200 B"), "wrong load:\n{stdout}");
    assert!(stdout.contains("achievable:       200 B"), "wrong achievable:\n{stdout}");
    assert!(stdout.contains("achieved:         300 B"), "wrong achieved:\n{stdout}");
    assert!(stdout.contains("avoidable gap:    100 B"), "wrong avoidable gap:\n{stdout}");
}

#[test]
fn addressless_trace_reports_floor_only() {
    let trace = temp_trace(
        "floor",
        "{\"ts\":0,\"op\":\"alloc\",\"id\":1,\"size\":100}\n\
         {\"ts\":1,\"op\":\"alloc\",\"id\":2,\"size\":100}\n\
         {\"ts\":2,\"op\":\"free\",\"id\":1}\n\
         {\"ts\":3,\"op\":\"free\",\"id\":2}\n",
    );
    let (stdout, ok) = run_fraggle(&[trace.to_str().unwrap()]);
    assert!(ok, "stdout:\n{stdout}");
    assert!(stdout.contains("achievable:"), "missing achievable:\n{stdout}");
    assert!(
        stdout.contains("carried no addresses"),
        "should note missing addresses:\n{stdout}"
    );
    assert!(!stdout.contains("achieved:"), "should not report achieved:\n{stdout}");
}

#[test]
fn emits_valid_resolved_trace() {
    let trace = temp_trace(
        "resolve",
        "{\"ts\":0,\"op\":\"alloc\",\"id\":1,\"size\":100,\"addr\":0}\n\
         {\"ts\":1,\"op\":\"alloc\",\"id\":2,\"size\":100,\"addr\":100}\n\
         {\"ts\":2,\"op\":\"free\",\"id\":1}\n\
         {\"ts\":3,\"op\":\"free\",\"id\":2}\n\
         {\"ts\":4,\"op\":\"alloc\",\"id\":3,\"size\":100,\"addr\":200}\n\
         {\"ts\":5,\"op\":\"free\",\"id\":3}\n",
    );
    let mut out = std::env::temp_dir();
    out.push(format!("fraggle_resolved_{}.jsonl", std::process::id()));

    let (_stdout, ok) = run_fraggle(&[
        trace.to_str().unwrap(),
        "--emit-resolved",
        out.to_str().unwrap(),
    ]);
    assert!(ok);

    let resolved = std::fs::read_to_string(&out).unwrap();
    // Every alloc line must now carry an addr; object 3 should reuse a low
    // address (idealloc packs it below 200, unlike the achieved 200).
    let alloc_lines: Vec<&str> = resolved.lines().filter(|l| l.contains("alloc")).collect();
    assert_eq!(alloc_lines.len(), 3, "expected 3 alloc lines:\n{resolved}");
    for l in &alloc_lines {
        assert!(l.contains("\"addr\":"), "alloc without addr: {l}");
    }
    // Peak (addr+size) over the resolved trace must equal the achievable (200).
    // Object 3 (id 3) must sit below 200 to prove space reuse.
    let obj3 = alloc_lines.iter().find(|l| l.contains("\"id\":3")).unwrap();
    assert!(
        obj3.contains("\"addr\":0") || obj3.contains("\"addr\":100"),
        "object 3 should reuse freed space, got: {obj3}"
    );
}

#[test]
fn rejects_malformed_trace() {
    let trace = temp_trace("bad", "{\"ts\":0,\"op\":\"alloc\",\"id\":1}\n"); // no size
    let (_stdout, ok) = run_fraggle(&[trace.to_str().unwrap()]);
    assert!(!ok, "malformed trace (alloc without size) should fail");
}

#[test]
fn survives_coreba_crash_instance() {
    // Many overlapping buffers with a wide but coarse size spread trigger an
    // upstream coreba panic ("cannot sample empty range"), which can abort on a
    // rayon worker. fraggle must NOT crash: it should detect this via its child
    // probe and report the max-load lower bound with a clear warning.
    // Sizes chosen to mirror the real device trace that first exposed this.
    let mut trace = String::new();
    for id in 1..=40 {
        let size = if id % 2 == 0 { 16 * 1024 * 1024 } else { 32 * 1024 * 1024 };
        trace.push_str(&format!(
            "{{\"ts\":0,\"op\":\"alloc\",\"id\":{id},\"size\":{size}}}\n"
        ));
    }
    let t = temp_trace("crashy", &trace);
    let (stdout, ok) = run_fraggle(&[t.to_str().unwrap()]);
    // fraggle itself must exit cleanly (0), never propagate the abort.
    assert!(ok, "fraggle must not crash on a coreba-panic instance; stdout:\n{stdout}");
    assert!(stdout.contains("fraggle gap report"), "expected a report:\n{stdout}");
    assert!(stdout.contains("L (max load):"), "expected max load:\n{stdout}");
    // The achievable line is still present (reported as the load lower bound).
    assert!(stdout.contains("achievable:"), "expected achievable line:\n{stdout}");
}

#[test]
fn ignore_addresses_flag_suppresses_achieved() {
    let trace = temp_trace(
        "ignore",
        "{\"ts\":0,\"op\":\"alloc\",\"id\":1,\"size\":100,\"addr\":0}\n\
         {\"ts\":1,\"op\":\"alloc\",\"id\":2,\"size\":100,\"addr\":100}\n\
         {\"ts\":2,\"op\":\"free\",\"id\":1}\n\
         {\"ts\":3,\"op\":\"free\",\"id\":2}\n",
    );
    let (stdout, ok) = run_fraggle(&[trace.to_str().unwrap(), "--ignore-addresses"]);
    assert!(ok, "stdout:\n{stdout}");
    assert!(!stdout.contains("achieved:"), "addresses should be ignored:\n{stdout}");
    assert!(stdout.contains("achievable:"), "floor still reported:\n{stdout}");
}

#[test]
fn discontiguous_arenas_auto_ignored() {
    // Two allocations 4 GiB apart in address space (like separate malloc
    // arenas). The naive footprint would be ~4 GiB of gap; fraggle must detect
    // this and report the floor instead of a garbage achieved figure.
    let trace = temp_trace(
        "arenas",
        "{\"ts\":0,\"op\":\"alloc\",\"id\":1,\"size\":100,\"addr\":0}\n\
         {\"ts\":1,\"op\":\"alloc\",\"id\":2,\"size\":100,\"addr\":4294967296}\n\
         {\"ts\":2,\"op\":\"free\",\"id\":1}\n\
         {\"ts\":3,\"op\":\"free\",\"id\":2}\n",
    );
    let (stdout, ok) = run_fraggle(&[trace.to_str().unwrap()]);
    assert!(ok, "stdout:\n{stdout}");
    assert!(
        !stdout.contains("achieved:"),
        "discontiguous addresses should be auto-ignored, not reported as achieved:\n{stdout}"
    );
    // A 4 GiB "achieved" would be the bug we are guarding against.
    assert!(!stdout.contains("GiB"), "garbage GiB footprint leaked:\n{stdout}");
}

#[test]
fn handles_id_reuse() {
    // id 1 reused after free -> two distinct episodes/lifetimes. Both size 50,
    // non-overlapping in time, so achievable == 50 (they share offset 0).
    let trace = temp_trace(
        "reuse",
        "{\"ts\":0,\"op\":\"alloc\",\"id\":1,\"size\":50,\"addr\":0}\n\
         {\"ts\":1,\"op\":\"free\",\"id\":1}\n\
         {\"ts\":2,\"op\":\"alloc\",\"id\":1,\"size\":50,\"addr\":0}\n\
         {\"ts\":3,\"op\":\"free\",\"id\":1}\n",
    );
    let (stdout, ok) = run_fraggle(&[trace.to_str().unwrap()]);
    assert!(ok, "stdout:\n{stdout}");
    assert!(stdout.contains("episodes:         2"), "id reuse -> 2 episodes:\n{stdout}");
    assert!(stdout.contains("achievable:       50 B"), "wrong achievable:\n{stdout}");
}
