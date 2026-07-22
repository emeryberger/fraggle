//! Tests for the Neuron LiveRangeReport adapter, driving the built binary.

use std::io::Write;
use std::process::Command;

fn temp_report(name: &str, contents: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("fraggle_hlo_{name}_{}.txt", std::process::id()));
    std::fs::File::create(&p).unwrap().write_all(contents.as_bytes()).unwrap();
    p
}

fn run(args: &[&str]) -> (String, bool) {
    let bin = env!("CARGO_BIN_EXE_fraggle");
    let out = Command::new(bin).args(args).output().expect("run fraggle");
    (String::from_utf8_lossy(&out.stdout).into_owned(), out.status.success())
}

// A tiny report in the real neuronx-cc format: three tensors with distinct,
// contiguous lifetimes over four partitions.
//   A (size 100): live parts 0..2   B (size 200): live parts 1..3
//   C (size 50):  live part 3 only
// Max load = max over parts of sum(live sizes):
//   p0: A=100  p1: A+B=300  p2: A+B=300  p3: B+C=250  -> L = 300
const REPORT: &str = "\
*** HLO Partition Intermediate Tensor Lifetimes Report ***

Num Partitions: 4 Num Intermediates: 3

Part[0] #Live 1 TotByts 100
  intermediate0 tensorA:0 100
Part[1] #Live 2 TotByts 300
  intermediate0 tensorA:0 100
  intermediate1 tensorB:0 200
Part[2] #Live 2 TotByts 300
  intermediate0 tensorA:0 100
  intermediate1 tensorB:0 200
Part[3] #Live 2 TotByts 250
  intermediate0 tensorB:0 200
  intermediate1 tensorC:0 50
";

#[test]
fn parses_live_range_report() {
    let f = temp_report("basic", REPORT);
    let (stdout, ok) = run(&[f.to_str().unwrap(), "--format", "hlo-liverange"]);
    assert!(ok, "stdout:\n{stdout}");
    assert!(stdout.contains("episodes:         3"), "3 tensors:\n{stdout}");
    // Max load is 300 bytes.
    assert!(stdout.contains("L (max load):     300 B"), "wrong load:\n{stdout}");
    // These lifetimes are perfectly packable (achievable == load).
    assert!(stdout.contains("achievable:       300 B"), "wrong achievable:\n{stdout}");
    // No offsets in the report -> achievable floor only.
    assert!(stdout.contains("carried no addresses"), "should note no addresses:\n{stdout}");
}

#[test]
fn hlo_alias_accepts_short_flag() {
    let f = temp_report("alias", REPORT);
    let (stdout, ok) = run(&[f.to_str().unwrap(), "--format", "hlo"]);
    assert!(ok && stdout.contains("episodes:         3"), "stdout:\n{stdout}");
}

#[test]
fn rejects_non_report_as_hlo() {
    // A JSONL trace fed as hlo-liverange must fail cleanly, not misparse.
    let f = temp_report("wrong", "{\"ts\":0,\"op\":\"alloc\",\"id\":1,\"size\":64}\n");
    let (_stdout, ok) = run(&[f.to_str().unwrap(), "--format", "hlo-liverange"]);
    assert!(!ok, "a JSONL file parsed as a live-range report should fail");
}

#[test]
fn unknown_format_rejected() {
    let f = temp_report("fmt", REPORT);
    let (_stdout, ok) = run(&[f.to_str().unwrap(), "--format", "bogus"]);
    assert!(!ok, "unknown --format should be rejected");
}
