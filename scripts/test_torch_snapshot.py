#!/usr/bin/env python3
"""Self-contained test for torch_snapshot.py (run: python3 test_torch_snapshot.py).

Builds a synthetic PyTorch memory snapshot in the real schema and checks the
converter emits the expected fraggle JSONL for both --allocs and --segments.
No torch dependency -- we construct the pickle by hand.
"""
import json
import os
import pickle
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CONVERTER = os.path.join(HERE, "torch_snapshot.py")

SNAPSHOT = {
    "segments": [{"address": 0, "total_size": 300, "allocated_size": 100,
                  "active_size": 100, "stream": 0, "blocks": []}],
    "device_traces": [[
        {"action": "alloc", "addr": 0, "size": 100, "stream": 0, "time_us": 10, "frames": []},
        {"action": "alloc", "addr": 100, "size": 100, "stream": 0, "time_us": 11, "frames": []},
        {"action": "free_requested", "addr": 0, "size": 100, "stream": 0, "time_us": 12, "frames": []},
        {"action": "free_completed", "addr": 0, "size": 100, "stream": 0, "time_us": 13, "frames": []},
        {"action": "free_completed", "addr": 100, "size": 100, "stream": 0, "time_us": 14, "frames": []},
        {"action": "segment_alloc", "addr": 0, "size": 2097152, "stream": 0, "time_us": 5, "frames": []},
        {"action": "alloc", "addr": 200, "size": 100, "stream": 0, "time_us": 15, "frames": []},
        {"action": "free_completed", "addr": 200, "size": 100, "stream": 0, "time_us": 16, "frames": []},
    ]],
}


def run(args):
    return subprocess.run([sys.executable, CONVERTER, *args],
                          capture_output=True, text=True)


def main():
    failures = 0

    def check(cond, msg):
        nonlocal failures
        if not cond:
            failures += 1
            print(f"  FAIL: {msg}")

    with tempfile.TemporaryDirectory() as d:
        pkl = os.path.join(d, "snap.pickle")
        with open(pkl, "wb") as f:
            pickle.dump(SNAPSHOT, f)

        # --allocs (default): 3 alloc + 3 free events, addresses preserved.
        r = run([pkl, "-o", "-"])
        check(r.returncode == 0, f"allocs mode exit {r.returncode}: {r.stderr}")
        rows = [json.loads(l) for l in r.stdout.splitlines() if l.strip()]
        allocs = [x for x in rows if x["op"] == "alloc"]
        frees = [x for x in rows if x["op"] == "free"]
        check(len(allocs) == 3, f"expected 3 allocs, got {len(allocs)}")
        check(len(frees) == 3, f"expected 3 frees, got {len(frees)}")
        check(all("addr" in a for a in allocs), "allocs must carry addr")
        check({a["addr"] for a in allocs} == {0, 100, 200}, "addresses preserved")
        check(all(a["size"] == 100 for a in allocs), "sizes preserved")

        # --segments: only the one segment_alloc becomes an object.
        r = run([pkl, "--segments", "-o", "-"])
        check(r.returncode == 0, f"segments mode exit {r.returncode}")
        segrows = [json.loads(l) for l in r.stdout.splitlines() if l.strip()]
        check(len(segrows) == 1 and segrows[0]["size"] == 2097152,
              f"segments mode should emit the one 2 MiB segment, got {segrows}")

        # device out of range -> error exit.
        r = run([pkl, "--device", "9"])
        check(r.returncode != 0, "out-of-range device should fail")

        # non-snapshot pickle -> error exit.
        bad = os.path.join(d, "bad.pickle")
        with open(bad, "wb") as f:
            pickle.dump({"nope": 1}, f)
        r = run([bad])
        check(r.returncode != 0, "non-snapshot pickle should fail")

    if failures:
        print(f"{failures} failure(s)")
        return 1
    print("torch_snapshot: ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
