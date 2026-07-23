#!/usr/bin/env python3
"""Convert a PyTorch memory snapshot (pickle) into a fraggle JSONL trace.

PyTorch's memory-history capture -- `torch.cuda.memory._record_memory_history()`
then `torch.cuda.memory._dump_snapshot(path)`, and the equivalent on other
backends (incl. torch-xla / torch-neuronx) -- produces a pickle with this shape:

    {
      "segments": [ { "address", "total_size", "allocated_size",
                      "active_size", "stream", "blocks": [...] }, ... ],
      "device_traces": [                     # one list per device
          [ { "action": "alloc" | "free_requested" | "free_completed" |
                        "segment_alloc" | "segment_free" | "oom" | "snapshot",
              "addr": <int>, "size": <int>, "stream": <int>,
              "time_us": <int>, "frames": [ {filename,line,name}, ... ] },
            ... ],
          ... ]
    }

This is the caching-allocator layer -- exactly the alloc/free request stream that
carries the fragmentation the allocator introduces (unlike a device-resident
chunk dump, which only shows live tensors). We turn the per-device trace events
into fraggle's schema, one object per line:

    {"ts": <event index>, "op": "alloc"|"free", "id": <n>, "size": <bytes>, "addr": <addr>}

Mapping rules
-------------
* `alloc`           -> an `alloc` event. We key the live object by `addr`.
* `free_completed`  -> a `free` of the object currently live at that `addr`.
* `free_requested`  -> ignored (the block is not actually reclaimed until
                       `free_completed`; using it would double-count).
* `segment_alloc` / `segment_free` -> the allocator reserving/releasing whole
                       segments from the driver. By default these are NOT emitted
                       as objects (they are pool arenas, not user allocations),
                       but `--segments` emits them instead of individual allocs to
                       measure the allocator's *reserved* footprint.
* `oom` / `snapshot` -> ignored.

`ts` is the event's position in the trace (a logical clock); `time_us` is
wall-clock and only preserved for reference. Addresses are the allocator's own
virtual addresses within one pool, so they ARE a meaningful contiguous space --
fraggle can use them for the achieved footprint.

Usage:
    python3 torch_snapshot.py snapshot.pickle -o trace.jsonl [--device N]
                                              [--segments] [--allocs]
    fraggle trace.jsonl            # then measure the gap
"""
import argparse
import json
import pickle
import sys


ALLOC_ACTIONS = {"alloc"}
FREE_ACTIONS = {"free_completed"}
SEG_ALLOC = {"segment_alloc"}
SEG_FREE = {"segment_free"}


def load_snapshot(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def emit(snapshot, out, device, mode):
    traces = snapshot.get("device_traces")
    if not traces:
        sys.exit("error: snapshot has no 'device_traces' (not a memory-history pickle?)")
    if device >= len(traces):
        sys.exit(f"error: device {device} out of range (snapshot has {len(traces)} devices)")
    events = traces[device]

    # Which actions count as alloc/free depends on mode:
    #   allocs   (default): individual tensor allocs (alloc / free_completed)
    #   segments          : the allocator's reserved pool segments
    if mode == "segments":
        alloc_actions, free_actions = SEG_ALLOC, SEG_FREE
    else:
        alloc_actions, free_actions = ALLOC_ACTIONS, FREE_ACTIONS

    live = {}          # addr -> emitted id
    next_id = 1
    ts = 0
    n_alloc = n_free = n_skip = 0

    for ev in events:
        action = ev.get("action")
        addr = ev.get("addr")
        if action in alloc_actions:
            size = ev.get("size", 0)
            if not size:
                n_skip += 1
                continue
            # A live addr should be unique; if the trace reuses one without a
            # free (shouldn't happen in a well-formed snapshot), close the stale
            # object first so ids stay unambiguous.
            if addr in live:
                out.write(json.dumps({"ts": ts, "op": "free", "id": live[addr]}) + "\n")
                del live[addr]
                ts += 1
            oid = next_id
            next_id += 1
            live[addr] = oid
            out.write(json.dumps(
                {"ts": ts, "op": "alloc", "id": oid, "size": int(size), "addr": int(addr)}
            ) + "\n")
            n_alloc += 1
            ts += 1
        elif action in free_actions:
            oid = live.pop(addr, None)
            if oid is None:
                # free of something allocated before the trace window began; skip.
                n_skip += 1
                continue
            out.write(json.dumps({"ts": ts, "op": "free", "id": oid}) + "\n")
            n_free += 1
            ts += 1
        # everything else (free_requested, oom, snapshot, the other pool's
        # segment events) is intentionally ignored.

    sys.stderr.write(
        f"device {device}: {n_alloc} allocs, {n_free} frees, "
        f"{len(live)} still live at end, {n_skip} skipped ({mode} mode)\n"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pickle", help="path to a PyTorch memory-snapshot .pickle")
    ap.add_argument("-o", "--output", default="-",
                    help="output JSONL path ('-' for stdout, default)")
    ap.add_argument("--device", type=int, default=0,
                    help="which device's trace to convert (default 0)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--allocs", dest="mode", action="store_const", const="allocs",
                   help="convert individual tensor allocs (default)")
    g.add_argument("--segments", dest="mode", action="store_const", const="segments",
                   help="convert allocator reserved segments instead of allocs "
                        "(measures the allocator's reserved footprint)")
    ap.set_defaults(mode="allocs")
    args = ap.parse_args()

    snap = load_snapshot(args.pickle)
    out = sys.stdout if args.output == "-" else open(args.output, "w")
    try:
        emit(snap, out, args.device, args.mode)
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == "__main__":
    main()
