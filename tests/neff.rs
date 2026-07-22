//! Tests for the NEFF def.json achieved-plan reader, driving the built binary.

use std::io::Write;
use std::process::Command;

fn temp_def(name: &str, contents: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("fraggle_neff_{name}_{}.json", std::process::id()));
    std::fs::File::create(&p).unwrap().write_all(contents.as_bytes()).unwrap();
    p
}

fn run(args: &[&str]) -> (String, bool) {
    let bin = env!("CARGO_BIN_EXE_fraggle");
    let out = Command::new(bin).args(args).output().expect("run fraggle");
    (String::from_utf8_lossy(&out.stdout).into_owned(), out.status.success())
}

// Two placed virtual buffers reusing the same address range across time:
//   A: off 0,   size 100
//   B: off 0,   size 100   (same offset -> reused; not live at the same time)
//   C: off 100, size 50
// footprint = max(off+size) = 150 ; sum sizes = 250 ; reuse = 250/150 = 1.67x
const DEF: &str = r#"{
  "var": {
    "A": {"type": "virtual", "size": 100, "backing_variable_off": 0,   "var_id": 0},
    "B": {"type": "virtual", "size": 100, "backing_variable_off": 0,   "var_id": 1},
    "C": {"type": "virtual", "size": 50,  "backing_variable_off": 100, "var_id": 2},
    "in0": {"type": "input", "size": 999, "backing_variable_off": 0,   "var_id": 3},
    "unplaced": {"type": "virtual", "size": 42, "var_id": 4}
  }
}"#;

#[test]
fn reports_achieved_footprint_and_reuse() {
    let f = temp_def("basic", DEF);
    let (stdout, ok) = run(&[f.to_str().unwrap(), "--format", "neff-plan"]);
    assert!(ok, "stdout:\n{stdout}");
    // Only the 3 placed virtual buffers count (input and unplaced excluded).
    assert!(stdout.contains("placed buffers:   3"), "wrong count:\n{stdout}");
    assert!(stdout.contains("achieved:         150 B"), "wrong footprint:\n{stdout}");
    assert!(stdout.contains("sum of sizes:     250 B"), "wrong sum:\n{stdout}");
    assert!(stdout.contains("1.67x"), "wrong reuse factor:\n{stdout}");
}

#[test]
fn neff_alias_accepted() {
    let f = temp_def("alias", DEF);
    let (stdout, ok) = run(&[f.to_str().unwrap(), "--format", "neff"]);
    assert!(ok && stdout.contains("placed buffers:   3"), "stdout:\n{stdout}");
}

#[test]
fn rejects_json_without_var() {
    let f = temp_def("novar", r#"{"something": 1}"#);
    let (_stdout, ok) = run(&[f.to_str().unwrap(), "--format", "neff-plan"]);
    assert!(!ok, "def.json without a var object should fail");
}
