# idealloc

A tool for measuring the **memory-fragmentation gap**: given an allocation
trace, it reports the footprint a real allocator *achieved* against the smallest
footprint *achievable* by an optimal static, non-moving placement — so you can
quantify how much of an allocator's memory use is fragmentation you could
actually eliminate.

The achievable figure comes from a clean, modern-C++ implementation of
**idealloc**, the low-fragmentation offline Dynamic Storage Allocation (DSA)
solver from Lamprakos et al., *"Futureproof Static Memory Planning"*
([arXiv:2504.04874]). DSA is the NP-complete problem of assigning a fixed
**offset** to each of a set of buffers with known **sizes** and **lifetimes**,
so that no two buffers alive at the same time share address space and the peak
address used (the **makespan**) is as small as possible.

[arXiv:2504.04874]: https://arxiv.org/abs/2504.04874

> **Note on the solver.** The boxing solver here is an independent C++
> reimplementation of the algorithm in the paper. The authors' reference
> implementation is in Rust at [cappadokes/idealloc]; it solves a single CSV
> instance and does not ingest traces or report an achieved-vs-achievable gap,
> which is what this tool adds. The solver core is behind a stable interface, so
> it could be swapped for the reference implementation without changing the
> trace/gap workflow.

[cappadokes/idealloc]: https://github.com/cappadokes/idealloc

## Using it

```cpp
#include "idealloc/idealloc.h"
using namespace idealloc;

std::vector<Job> jobs = {
    // id, size, start, end   (exclusive lifetime semantics)
    {.id = 1, .size = 100, .start = 0,  .end = 10},
    {.id = 2, .size = 200, .start = 5,  .end = 20},
    {.id = 3, .size =  50, .start = 15, .end = 30},
};

Options opts;
opts.max_iterations = 100;      // stochastic search budget
opts.max_fragmentation = 1.0;   // stop early only on a zero-frag solution

Result r = solve(jobs, opts);
for (auto& [id, offset] : r.placement.offsets) { /* address = start + offset */ }
// r.placement.makespan, r.load, r.fragmentation()
```

Lifetime semantics are **exclusive** internally (a job is live on the *open*
interval `(start, end)`). If your data is start-inclusive (`minimalloc`) or fully
inclusive (XLA's heap simulator), convert on ingestion with `to_exclusive()`.

## The algorithm

idealloc is a *stochastic bootstrapped heuristic* wrapped around the Buchsbaum
et al. (2003) `(2+ε)`-approximation "boxing" algorithm ("BA"). The pipeline
(`solve()` in `src/idealloc.cpp`):

1. **Prelude / analysis** — one event sweep computes max load `L`, size extremes,
   peak concurrency, and the interference graph. Elementary cases (all sizes
   equal → optimal interval-graph-coloring; nothing overlaps → all at offset 0)
   are solved exactly and returned immediately.
2. **ε-calibration** — the boxing core is governed by an error parameter `ε`
   confined to an input-dependent range (Inequality 11 of the paper). At small
   size spreads a tall **dummy job** is injected to satisfy the `h_max/h_min ≥
   2216.53` invariant; it is boxed like any job and dropped before placement.
3. **Bootstrap** — the initial best is `SLFF` ("big-rocks-first": sort by
   decreasing size, ties by lifespan, then first-fit).
4. **Box → unbox → place**, iterated — each iteration performs *progressive
   Matryoshka boxing* (box the smallest size-tranche into equal-height boxes via
   capacity-k interval graph coloring, recurse on `boxes ∪ larger jobs`, raising
   the minimum height geometrically until sizes coincide), then diffuses the
   box offsets back down to the original buffers. The resulting sparse offsets
   define an **ordering**, and a final **first-fit "squeeze"** over the original
   buffers turns that ordering into a feasible, alignment-respecting placement.
   The best result across iterations is kept (bootstrapping); the search stops
   early once the fragmentation target is met.

**Why the final first-fit matters.** As the paper stresses, the whole
box/unbox process is *"an intricate sorting step"*. Feasibility of the output
rests entirely on the robust first-fit pass — boxing only chooses the *order* in
which first-fit sees the buffers, and therefore only affects *quality*. This is
why idealloc is never worse than its SLFF bootstrap: a boxing-derived ordering
is accepted only when it produces a smaller makespan.

### Faithfulness notes / deviations

* The boxing recursion reproduces BA's *structure* — Corollary 15 size-class
  boxing, Theorem 2 same-height boxing via IGC, Theorem 16's progressive
  height-raising — and the paper's engineering fixes (μ*/ε invariants, dummy-job
  injection, event-driven everything). It does **not** reproduce Theorem 2's
  worst-case free-space bookkeeping, because the final first-fit guarantees
  feasibility regardless; this is the same simplification the paper itself makes
  (Section 5.8, *"Theorem 2 Simplification"*).
* Stochasticity comes from shuffling equal jobs before coloring and from sampling
  ε within its valid range across iterations (Sections 5.9–5.10).

## Reused building blocks

* **[Heap Layers]** — used *where obvious*: the solver's internal scratch
  allocation (`include/idealloc/scratch.h`) is a composed Heap Layers stack,
  `HL::ANSIWrapper<HL::SizeHeap<HL::MmapHeap>>`, exposed as an STL allocator for
  the hot-path containers. On million-buffer instances this keeps the solver's
  own bookkeeping off the general system allocator. Heap Layers is header-only;
  CMake locates a sibling checkout or fetches it.

[Heap Layers]: https://github.com/emeryberger/Heap-Layers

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
lifetime, with its size. The `idealloc-gap` CLI reads the JSONL schema used by
[fragmetrics] and reports the gap:

```bash
idealloc-gap trace.jsonl -l 100 --emit-resolved resolved.jsonl
```

```
  L (max load):     1.18 MiB        theoretical floor
  achievable:       1.19 MiB        idealloc, non-moving   (frag 0.08% over L)
  achieved:         1.24 MiB        real allocator         (frag 5.1% over L)
  avoidable gap:    50 KiB          (achieved - achievable)  a better plan would save this
```

### Performance & how many iterations

The gap idealloc reports is a **guaranteed-achievable** footprint — it is a real,
feasible, non-moving layout — so `achieved − achievable` is a sound lower bound
on recoverable waste no matter the settings. Given that:

* **Use one iteration** (the CLI default). Across the hard instances tested,
  extra iterations improved the result on only ~3% of them, and by a fraction of
  a percent when they did. One box-unbox-place pass is the right cost/quality
  point for measuring the gap.
* **It scales.** Conflict lookup during the final first-fit uses an incremental
  augmented interval tree (O(n log n) time, O(n) memory) rather than a
  precomputed interference graph, so high-concurrency traces no longer blow past
  RAM. ~160k episodes solve in a few seconds on a laptop.
* **Iterations parallelize** (`--threads N`, or `Options::max_threads`) when you
  do want a wider search — a ~4× speedup on 8 cores — and the result is
  independent of thread count (each iteration is deterministic given its index).

`--emit-resolved` writes an **address-resolved** copy of the trace with
idealloc's offsets baked into each `alloc`'s `addr` field. That file is a valid
[fragmetrics] trace, so its pipeline replays idealloc as just another "policy"
alongside first-fit / best-fit / its compaction oracle — the achievable rung
drops straight into the existing F(S)-curve and heap-layout figures. If the
input trace already carries addresses (from a real allocator), `idealloc-gap`
also reports the *achieved* footprint and the avoidable/unavoidable split
directly.

[fragmetrics]: ../fragmentation

## Building

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build          # or: ./build/tests/test_idealloc
```

CMake finds Heap Layers automatically if `../Heap-Layers` exists next to this
repo; otherwise it is fetched via `FetchContent`. Override with
`-DHEAP_LAYERS_DIR=/path/to/Heap-Layers`.

## Layout

```
include/idealloc/
  job.h         Job, Event, lifetime semantics, event traversal, max_load
  placement.h   Placement result, interval_graph_coloring, first_fit
  scratch.h     Heap Layers scratch heap + STL allocator
  trace.h       JSONL trace ingestion -> Jobs; achieved-footprint extraction
  idealloc.h    public API: Options, Result, solve()
src/
  job.cpp       event stream + max-load sweep
  placement.cpp IGC and first-fit
  idealloc.cpp  prelude, progressive boxing/unboxing, bootstrap loop
  trace.cpp     trace parser + episode recovery
  gap_main.cpp  idealloc-gap CLI: achieved-vs-achievable report
tests/
  test_idealloc.cpp  independent feasibility checker + unit tests
  test_trace.cpp     trace ingestion + gap-measurement tests
```

## Correctness

`tests/test_idealloc.cpp` includes an *independent* placement validator that
re-checks, by brute force, that no two time-overlapping buffers share address
space and that all alignments are honored — every test asserts feasibility
through it rather than trusting the solver's self-reported makespan. Covered:
empty/singleton inputs, non-overlapping and equal-size elementary cases,
overlapping staircases, alignment, non-zero start address, input validation,
wide size spreads, and the monotonicity guarantee (more iterations never worsen
the result).

## License

Apache-2.0. See [LICENSE](LICENSE).

The `idealloc` name and algorithm are from Lamprakos et al.; this is an
independent implementation and is not affiliated with the paper's authors.
