// -*- C++ -*-
//
// Internal scratch allocation for the solver, composed from Heap Layers.
//
// idealloc targets *million-buffer* instances and runs its box-unbox-place
// core many times per solve. That churns through large transient containers
// (event streams, interference vectors, per-recursion job sets). Rather than
// hammer the system allocator, we route the solver's own bookkeeping through a
// composed Heap Layers stack -- this is the "use Heap Layers where obvious"
// integration point.
//
// The stack is deliberately simple and proven:
//
//   ANSIWrapper< SizeHeap< MmapHeap > >
//
//   * MmapHeap    -- gets memory straight from the OS in big chunks.
//   * SizeHeap    -- stamps each block with its size so free()/getSize() work
//                    without the caller passing the size back.
//   * ANSIWrapper -- gives malloc(0), alignment, and null-safe free() the exact
//                    semantics std:: containers expect.
//
// Exposed as an STL-compatible allocator so it can back std::vector / the like
// directly, and as a plain Heap for ad-hoc node allocation.
//
#ifndef IDEALLOC_SCRATCH_H
#define IDEALLOC_SCRATCH_H

// Heap Layers is header-only; the include path is added by CMake
// (the Heap-Layers source dir). Keep this the single point of contact so the
// dependency is easy to find or swap.
#include "heaplayers.h"

namespace idealloc {

// General-purpose, size-tracking scratch heap for the solver's transient data.
using ScratchHeap = HL::ANSIWrapper<HL::SizeHeap<HL::MmapHeap>>;

// STL allocator adaptor backed by ScratchHeap. Use as the allocator argument of
// hot-path containers, e.g. std::vector<Event, ScratchAllocator<Event>>.
template <class T>
using ScratchAllocator = HL::STLAllocator<T, ScratchHeap>;

} // namespace idealloc

#endif // IDEALLOC_SCRATCH_H
