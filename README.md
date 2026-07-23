# fraggle

A tool for measuring the **memory-fragmentation gap**: given an allocation
trace, it reports the footprint a real allocator *achieved* against the smallest
footprint *achievable* by an optimal static, non-moving placement — so you can
quantify how much of an allocator's memory use is fragmentation you could
actually eliminate.

The achievable figure comes from **idealloc**, the low-fragmentation offline
Dynamic Storage Allocation (DSA) solver from Lamprakos et al., *"Futureproof
Static Memory Planning"* ([arXiv:2504.04874]). DSA is the NP-complete problem of
assigning a fixed **offset** to each of a set of buffers with known **sizes**
and **lifetimes**, so that no two buffers alive at the same time share address
space and the peak address used (the **makespan**) is as small as possible.

fraggle calls the **authors' reference solver** directly: the [`coreba`] crate
from [cappadokes/idealloc] is a vendored, version-pinned dependency, invoked
in-process (no CSV round-trip, no subprocess). fraggle itself adds what the
reference CLI does not: JSONL **trace** ingestion, the **achieved-vs-achievable
gap** report, and emission of address-resolved traces for downstream tooling.

[arXiv:2504.04874]: https://arxiv.org/abs/2504.04874
[cappadokes/idealloc]: https://github.com/cappadokes/idealloc
[`coreba`]: https://github.com/cappadokes/idealloc/tree/main/coreba

## Building

```bash
cargo build --release      # fetches and builds the pinned coreba solver
```

The binary is `target/release/fraggle`. Requires a Rust toolchain (edition 2021,
rustc ≥ 1.82) and network access on the first build to fetch `coreba`.

## Capturing a trace

fraggle ships an allocation tracer in [`tracer/`](tracer), built on
[alloc8] — the Hoard/DieHard/Scalene-lineage interposition library. Using alloc8
(rather than a hand-rolled `malloc` shim) means the tracer captures the
**complete** allocation surface, including C++ `operator new`/`operator delete`
and the C++17 aligned/sized variants. That matters for real workloads: a
malloc-only shim silently drops every `new`, which for a C++ program like
PyTorch would undercount most allocations and produce a wrong trace.

```bash
cmake -S tracer -B tracer/build && cmake --build tracer/build   # -> libfragtrace.{so,dylib}

# Linux
FRAGTRACE_OUT=app.jsonl LD_PRELOAD=tracer/build/libfragtrace.so ./your_app
# macOS
FRAGTRACE_OUT=app.jsonl DYLD_INSERT_LIBRARIES=tracer/build/libfragtrace.dylib ./your_app

fraggle app.jsonl                         # measure the gap
```

The tracer records the *request stream* — every allocation/free, with the
*actual reserved size* (via `malloc_usable_size` / `malloc_size`). It writes raw
heap pointers in the `addr` field, but those scatter across discontiguous
allocator arenas and do **not** describe a single contiguous footprint — so
fraggle auto-detects this and reports the achievable floor only. (The real
allocator's own footprint isn't recoverable from the request stream; use its
internal stats, e.g. `mi_stats_print` / jemalloc `stats.*`, for that.) The
tracer's value is capturing a realistic workload to ask *"how small could this
have been?"*. alloc8 is located from a sibling `../alloc8` checkout or fetched
(pinned); override with `-DALLOC8_TAG=<sha>`.

[alloc8]: https://github.com/emeryberger/alloc8

## PyTorch memory-snapshot traces

PyTorch's built-in memory-history facility (`torch.cuda.memory._record_memory_history()` + `_dump_snapshot()`)
produces a pickle with a `device_traces` field: a sequence of alloc/free events
with addresses, sizes, and stack frames — exactly the caching-allocator layer
where fragmentation happens. **This is the ideal input for fraggle** on any
PyTorch-based workload (CUDA, XLA/Neuron, etc.).

Convert the pickle to fraggle's JSONL, then measure the gap:

```bash
python3 scripts/torch_snapshot.py snapshot.pickle -o trace.jsonl
fraggle trace.jsonl
```

The converter pairs `alloc` → `free_completed` events by address into the
`{ts, op, id, size, addr}` stream fraggle consumes. The addresses are the
*allocator's own addresses* within a single contiguous pool, so they produce
a meaningful **achieved** footprint and a real gap.

Two modes:
- `--allocs` (default) — individual tensor allocations. The gap measures whether
  the allocator could have *placed* tensors better within its reserved pool.
- `--segments` — the allocator's reserved segments (the pool-level "how much did
  we hold from the driver"). The gap measures whether the allocator needed to
  *reserve* that much, given the actual alloc/free lifetimes.

```bash
# segment-level gap (matches torch-native-allocation.md's reserved/span metric)
python3 scripts/torch_snapshot.py snapshot.pickle --segments -o segments.jsonl
fraggle segments.jsonl
```

### Worked example: Llama3 8B FSDP

A real memory snapshot from a Llama3 8B FSDP training step (254,040 trace events;
86,164 tensor allocations) run through both modes:

```
                        achieved    achievable   avoidable gap
  --allocs  (per-tensor placement)  18.42 GiB    12.34 GiB    6.08 GiB (33%)
  --segments (reserved pool)        16.53 GiB    14.94 GiB    1.59 GiB (9.6%)
```

Two things stand out. First, **achievable equals the max load exactly** (0%
unavoidable fragmentation) in both modes — the workload's tensor lifetimes are
perfectly packable, so *every* byte of the gap is placement waste, none is
intrinsic. Second, the two modes answer different questions and both are honest:

- **`--segments` (9.6%)** is the apples-to-apples match to the allocator's
  reserved footprint — "given the pool segments it reserved from the driver, how
  much was avoidable?" This is the defensible headline number. (Cross-check: the
  snapshot's own `segments` sum to 16.05 GiB reserved vs. only 4.11 GiB *active*
  at dump time — the caching allocator holds ~4× its live data, which is why the
  reservation timeline, not any single snapshot, is what to measure.)
- **`--allocs` (33%)** is the looser per-tensor notion: it treats each tensor's
  allocator address as its placement, which overstates reservation (the allocator
  hands out addresses *inside* pre-reserved segments). Useful as an upper bound on
  placement headroom, not as the reserved-footprint gap.

## Neuron / XLA HLO graphs

For a deep-learning graph compiled by AWS Neuron, the achievable footprint can be
measured directly from the compiler's whole-graph liveness plan — no runtime
tracing needed, because the compiler already computes every buffer's size and
lifetime ahead of time.

`neuronx-cc` emits a `LiveRangeReport_PostHloPart.txt` in its intermediate
directory (`~/neuronxcc-<rand>/`) listing, per logical schedule step, which
tensors are live and how big each is. Point fraggle at it:

```bash
fraggle LiveRangeReport_PostHloPart.txt --format hlo-liverange
```

```
fraggle gap report
  episodes:         1022
  L (max load):     4.34 GiB        theoretical floor
  achievable:       4.34 GiB        idealloc, non-moving   (frag 0.00% over L)
```

This reports the **achievable** footprint at HLO-tensor granularity (lifetimes in
logical schedule-step units, per the compiler's own liveness).

### Neuron's *achieved* placement (from the NEFF)

Neuron bakes the final DRAM layout into the compiled NEFF. Extract it and report
what the allocator actually achieved:

```bash
python3 scripts/neff_defjson.py model.neff -o def.json   # needs a Neuron venv
fraggle def.json --format neff-plan
```

```
fraggle NEFF plan report
  placed buffers:   12711
  achieved:         7.06 GiB        Neuron's DRAM footprint (peak offset+size)
  sum of sizes:     19.05 GiB       total bytes requested across the schedule
  address reuse:    2.70x           the allocator packs 2.70x its footprint
```

The `def.json` gives each buffer's size and DRAM offset — so the achieved
footprint and how aggressively Neuron reuses addresses are exact. It does **not**
carry per-buffer lifetimes, so idealloc cannot re-pack these buffers for a like-
for-like achievable figure from this file. The HLO liveness report and the NEFF
plan are **different buffer granularities** (1k HLO tensors vs. ~13k post-fusion/
spill buffers), so their numbers are not directly subtractable — closing that gap
needs lifetimes reconstructed for the placed buffer set, which is future work.

> The intermediate directory is normally cleaned up on exit; to retain it, run
> the compile with `--verbose debug` and detach it (`nohup … &`) so a dropped SSH
> session doesn't kill it — the dir then survives for inspection.

### Neuron eager / native-PyTorch traces (on device)

For the *eager* (non-compiled) Neuron path there is no static plan, but the
runtime knows the resident device buffers at any instant. `scripts/neuron_capture.py`
polls `nrt_dump_device_allocation_info` (exported by `libnrt`) across execution
steps and diffs consecutive snapshots by physical address into an alloc/free
JSONL trace — run it on a Trainium/Inferentia host inside your torch-neuronx
workload:

```bash
TRACE_OUT=trace.jsonl python scripts/neuron_capture.py   # emits fraggle JSONL
fraggle trace.jsonl
```

Lifetimes are recovered at *poll granularity* (per `mark_step`), so this captures
the step-level working set, not every transient sub-step allocation. The raw
`addr` values are physical device addresses spanning multiple memory regions, so
fraggle auto-ignores them and reports the achievable floor.

### A note on the solver

The vendored `coreba` solver panics on some overlapping, low-size-spread
instances ([cappadokes/idealloc#7](https://github.com/cappadokes/idealloc/issues/7)) —
and the panic can land on a worker thread and abort the process. fraggle guards
against this: it runs the solve in a throwaway child process first, and if that
crashes it reports the max-load lower bound (a valid floor) with a warning rather
than crashing. A minimal reproducer for the upstream bug is in
[`repro/coreba-empty-range/`](repro/coreba-empty-range).

## Measuring the fragmentation gap from traces

The reason to run an *offline* solver on a *real* workload is to learn how much
of an allocator's footprint is fragmentation you could actually eliminate. There
are four rungs:

| Rung | Assumes | How to get it |
|---|---|---|
| **achieved** | a real, online allocator; buffers pinned | replay the trace |
| **achievable** | the best *static* plan; buffers still **pinned** | **← idealloc** |
| **compaction floor** | buffers may **move** (defrag) | a compaction oracle |
| **max load `L`** | theoretical minimum | one event sweep |

idealloc fills the *achievable* rung: the smallest footprint reachable **without
ever relocating a buffer** — the honest target for a non-moving allocator. The
two gaps that matter are **avoidable = achieved − achievable** (what a better
static plan would save) and **unavoidable = achievable − L** (fragmentation
intrinsic to the workload's lifetime/size mix).

A trace *is* the input idealloc needs: every `alloc`→`free` pair is a buffer's
lifetime, with its size. fraggle reads the JSONL schema used by [fragmetrics]:

```text
{"ts": 0, "op": "alloc", "id": 1, "size": 64}
{"ts": 1, "op": "alloc", "id": 2, "size": 64, "addr": 64}
{"ts": 2, "op": "free",  "id": 1}
```

`addr` is optional: when present (a trace from a real allocator), fraggle reports
the *achieved* footprint and the full gap; when absent, it reports the achievable
floor only.

```bash
fraggle trace.jsonl [-l ITERS] [-f MAXFRAG] [--start ADDR] [--emit-resolved OUT.jsonl]
```

```
fraggle gap report
  trace:            trace.jsonl
  episodes:         160055

  L (max load):     347.31 KiB      theoretical floor
  achievable:       352.80 KiB      idealloc, non-moving   (frag 1.58% over L)
  achieved:         360.00 KiB      real allocator         (frag 3.6% over L)

  unavoidable gap:  5.49 KiB        (achievable - L)      intrinsic to workload
  avoidable gap:    7.20 KiB        (achieved - achievable)  a better plan would save this
  headroom:         2.00% of achieved footprint is avoidable
```

The report goes to **stdout**; the solver's own progress output is redirected to
stderr, so stdout stays clean for piping/parsing.

`--emit-resolved OUT.jsonl` writes an **address-resolved** copy of the trace with
idealloc's offsets baked into each `alloc`'s `addr`. That file is a valid
[fragmetrics] trace, so its pipeline replays idealloc as just another "policy"
alongside first-fit / best-fit / its compaction oracle — the achievable rung
drops straight into the existing F(S)-curve and heap-layout figures.

### Flags

| Flag | Meaning |
|---|---|
| `--format FMT` | input format: `jsonl` (default), `hlo-liverange`, or `neff-plan` |
| `-l ITERS` | box-unbox-place iterations (default 1; more rarely helps) |
| `-f MAXFRAG` | early-stop makespan/load ratio (default 1.0 = stop only on zero-frag) |
| `--start ADDR` | base address to which offsets are relative |
| `--emit-resolved OUT` | write an address-resolved trace for fragmetrics |

The gap fraggle reports is a **guaranteed-achievable** footprint — idealloc
produces a real, feasible, non-moving layout — so `achieved − achievable` is a
sound lower bound on recoverable waste. One iteration is the default: extra
iterations improve the result on only a small fraction of hard instances and by
a fraction of a percent when they do. The solver parallelizes internally (rayon),
and traces of ~160k episodes solve in a couple of seconds.

[fragmetrics]: ../fragmentation

## How it fits together

```
trace.jsonl ──▶ fraggle (Rust)
                 │  parse JSONL ─▶ recover per-object lifetime "episodes"
                 │  build coreba::JobSet (exclusive lifetime semantics)
                 ▼
              coreba::algo::idealloc()   ◀─ authors' reference solver, in-process
                 │  (progressive Matryoshka boxing + first-fit squeeze)
                 ▼
              (placement registry, makespan)
                 │
                 ├─▶ gap report on stdout
                 └─▶ address-resolved trace (--emit-resolved)
```

## Layout

```
Cargo.toml     pins the coreba solver as a git dependency
src/
  main.rs      CLI: trace in (JSONL/HLO/NEFF), gap report + resolved-trace out
  trace.rs     JSONL parser, episode recovery, achieved-footprint extraction
  hlo.rs       Neuron LiveRangeReport parser -> episodes (achievable from a graph)
  neff.rs      Neuron NEFF def.json reader -> achieved footprint + address reuse
scripts/
  torch_snapshot.py  convert a PyTorch memory-snapshot pickle to fraggle JSONL
  neff_defjson.py    extract def.json from a compiled .neff (NeffInfo wrapper)
  neuron_capture.py  poll libnrt for on-device eager traces (Trainium/Inf)
tests/
  gap.rs       end-to-end gap-measurement tests against the real solver
  hlo.rs / neff.rs  format-adapter tests
tracer/
  fragtrace.cpp   alloc8-based tracing allocator (captures malloc AND operator new)
  CMakeLists.txt  builds libfragtrace.{so,dylib}; vendors alloc8
```

> **On the solver.** fraggle deliberately does not reimplement the boxing
> algorithm; it uses the authors' Rust solver as the source of truth for the
> achievable figure. A prior self-contained C++ reimplementation lives on the
> `cpp-implementation` branch for reference.

## License

Apache-2.0. See [LICENSE](LICENSE).

The `idealloc` name and algorithm are from Lamprakos et al.; the `coreba` solver
is their work (MIT-licensed). fraggle is an independent trace-analysis tool built
around it and is not affiliated with the paper's authors.
