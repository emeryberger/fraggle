#include "idealloc/idealloc.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <mutex>
#include <queue>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "idealloc/placement.h"

namespace idealloc {

namespace {

// ---------------------------------------------------------------------------
// Small analysis helpers (all single-pass over jobs / events).
// ---------------------------------------------------------------------------

struct Stats {
    Size load = 0;      // max load L (lower bound on makespan)
    Size h_min = 0;     // smallest job size
    Size h_max = 0;     // largest job size
    std::size_t max_concurrency = 0; // peak count of simultaneously live jobs
    bool all_same_size = true;
};

Stats analyze(const std::vector<Job>& jobs) {
    Stats s;
    if (jobs.empty()) return s;
    s.h_min = jobs.front().size;
    s.h_max = jobs.front().size;

    std::unordered_map<Id, Size> size_by_id;
    size_by_id.reserve(jobs.size());
    for (const auto& j : jobs) {
        s.h_min = std::min(s.h_min, j.size);
        s.h_max = std::max(s.h_max, j.size);
        if (j.size != jobs.front().size) s.all_same_size = false;
        size_by_id[j.id] = j.size;
    }

    Size cur_load = 0;
    std::size_t cur_count = 0;
    for (const auto& e : make_events(jobs)) {
        if (e.is_dealloc) {
            cur_load -= size_by_id[e.job];
            --cur_count;
        } else {
            cur_load += size_by_id[e.job];
            ++cur_count;
            s.load = std::max(s.load, cur_load);
            s.max_concurrency = std::max(s.max_concurrency, cur_count);
        }
    }
    return s;
}

// ---------------------------------------------------------------------------
// Boxing ("BA"): the recursive Matryoshka construction.
//
// Faithful to the paper's decomposition -- Corollary 15 boxes jobs per size
// class, Theorem 2 boxes same-height jobs into H-tall boxes via interval graph
// coloring -- but organized around the paper's own key observation (Section
// 4/2.2): the whole box-unbox process is "an intricate SORTING step". Its job
// is to produce sparse offsets that induce a good *ordering*; the final
// first-fit squeeze is what guarantees a feasible placement. That lets the
// recursion stay clean without reproducing Theorem 2's free-space accounting.
//
// box_and_place(jobs) returns a sparse offset for every id in `jobs`.
// Recursion always terminates: one boxing round yields boxes that are all the
// same height H, so the next call hits the same-size base case (optimal IGC).
// ---------------------------------------------------------------------------

class Boxer {
public:
    Boxer(double eps, std::mt19937_64& rng) : eps_(eps), rng_(rng) {}

    std::unordered_map<Id, Offset> box_and_place(std::vector<Job> jobs,
                                                 int depth = 0) {
        std::unordered_map<Id, Offset> out;
        if (jobs.empty()) return out;
        if (jobs.size() == 1) {
            out[jobs.front().id] = 0;
            return out;
        }

        const Stats s = analyze(jobs);

        // Base case: equal sizes are packed optimally (zero fragmentation) by
        // interval graph coloring. Also the natural recursion terminator.
        if (s.all_same_size) {
            auto p = interval_graph_coloring(jobs);
            return std::move(p.offsets);
        }
        // Base case: nothing overlaps -> everything can sit at offset 0.
        if (s.max_concurrency <= 1) {
            for (const auto& j : jobs) out[j.id] = 0;
            return out;
        }
        // Safety valve against pathological non-termination.
        if (depth >= kMaxDepth) {
            auto p = interval_graph_coloring(jobs);
            return std::move(p.offsets);
        }

        // --- Theorem 16, progressive boxing (the crux). --------------------
        // Rather than box every size class at once (which degenerates when the
        // paper's invariants force a large eps, collapsing everything into one
        // or two classes), we box only the SMALLEST size tranche each round and
        // recurse on the resulting boxes together with the larger jobs. This
        // raises the minimum job height geometrically -- by a factor of (1+eps)
        // per round -- until sizes coincide and IGC finishes optimally. It is
        // what produces genuine Matryoshka nesting and diverse orderings.
        //
        // The bottom tranche is one (1+eps) size class: [h_min, (1+eps)*h_min).
        // Its jobs are boxed into boxes of height H = the tranche's ceiling.
        const double factor = 1.0 + eps_;
        const Size threshold = static_cast<Size>(
            std::ceil(static_cast<double>(s.h_min) * factor));
        const Size H = threshold; // box height: the tranche ceiling

        std::vector<Job> small, large;
        for (const auto& j : jobs) {
            if (j.size < threshold) small.push_back(j);
            else large.push_back(j);
        }
        // If everything fits in the bottom tranche, box it all this round; the
        // recursion then terminates on the same-size boxes.
        // `small` is always non-empty here (it contains the h_min jobs).

        // Capacity for this tranche: how many jobs (rounded to the tranche's
        // tallest height) stack within one H-tall box.
        Size class_h = 0;
        for (const auto& j : small) class_h = std::max(class_h, j.size);
        const std::size_t k =
            std::max<std::size_t>(1, static_cast<std::size_t>(H / class_h));

        // Optional stochasticity: unstable ordering of equal jobs (Section 5.10).
        std::shuffle(small.begin(), small.end(), rng_);

        // Theorem 2 via capacity-k IGC: each small job gets a row; k consecutive
        // rows share one H-tall box (box = row / k), stacked at within-box offset
        // (row % k) * class_h. A box is live whenever any content is.
        struct BoxContents { std::vector<std::pair<Id, Offset>> items; };
        std::unordered_map<Id, BoxContents> contents_of;
        std::vector<Job> next_round = std::move(large); // carried-forward jobs
        Id next_box_id = kBoxIdBase + static_cast<Id>(depth) * kDepthStride;

        const auto rows = color_rows(small);
        std::unordered_map<std::size_t, Id> box_id_of_index;
        std::unordered_map<Id, std::size_t> box_pos; // box id -> index in next_round
        for (const auto& j : small) {
            const std::size_t row = rows.at(j.id);
            const std::size_t box_index = row / k;
            const Offset within = static_cast<Offset>(row % k) * class_h;

            auto it = box_id_of_index.find(box_index);
            Id bid;
            if (it == box_id_of_index.end()) {
                bid = next_box_id++;
                box_id_of_index[box_index] = bid;
                Job box;
                box.id = bid;
                box.size = H;
                box.is_box = true;
                box.start = j.start;
                box.end = j.end;
                box_pos[bid] = next_round.size();
                next_round.push_back(box);
                contents_of[bid];
            } else {
                bid = it->second;
                Job& b = next_round[box_pos.at(bid)];
                b.start = std::min(b.start, j.start);
                b.end = std::max(b.end, j.end);
            }
            contents_of[bid].items.emplace_back(j.id, within);
        }

        // --- Recurse on (boxes + larger jobs); min height has risen. --------
        auto box_offsets = box_and_place(std::move(next_round), depth + 1);

        // Larger jobs kept their identity through the recursion; copy their
        // offsets straight through.
        for (const auto& [id, off] : box_offsets) {
            if (contents_of.find(id) == contents_of.end()) out[id] = off;
        }

        // --- Unbox: diffuse each box's offset down to its contents. ---
        for (const auto& [bid, bc] : contents_of) {
            const Offset base = box_offsets.at(bid);
            for (const auto& [cid, within] : bc.items) {
                out[cid] = base + within;
            }
        }
        return out;
    }

private:
    // Lowest-free-row interval graph coloring, returning row per id (no offset
    // scaling -- callers interpret rows). Rows freed on de-allocation are
    // reused, so the row count equals the peak concurrency.
    std::unordered_map<Id, std::size_t>
    color_rows(const std::vector<Job>& jobs) {
        std::unordered_map<Id, std::size_t> row_of;
        std::unordered_map<Id, std::size_t> live_row;
        row_of.reserve(jobs.size());

        std::priority_queue<std::size_t, std::vector<std::size_t>,
                            std::greater<std::size_t>> free_rows;
        std::size_t next_row = 0;

        for (const auto& e : make_events(jobs)) {
            if (e.is_dealloc) {
                auto it = live_row.find(e.job);
                if (it != live_row.end()) {
                    free_rows.push(it->second);
                    live_row.erase(it);
                }
            } else {
                std::size_t row;
                if (!free_rows.empty()) {
                    row = free_rows.top();
                    free_rows.pop();
                } else {
                    row = next_row++;
                }
                live_row[e.job] = row;
                row_of[e.job] = row;
            }
        }
        return row_of;
    }

    static constexpr int kMaxDepth = 16;
    static constexpr Id kBoxIdBase = Id{1} << 60; // synthetic ids, disjoint from input
    static constexpr Id kDepthStride = Id{1} << 40;

    double eps_;
    std::mt19937_64& rng_;
};

// ---------------------------------------------------------------------------
// Input validation (Section 5.2 security checks).
// ---------------------------------------------------------------------------

void validate(const std::vector<Job>& jobs) {
    std::unordered_set<Id> seen;
    seen.reserve(jobs.size());
    for (const auto& j : jobs) {
        if (j.size == 0)
            throw std::invalid_argument("idealloc: zero-sized job");
        if (j.start >= j.end)
            throw std::invalid_argument("idealloc: job start >= end");
        if (j.alignment == 0)
            throw std::invalid_argument("idealloc: zero alignment");
        if (j.requested_size > j.size)
            throw std::invalid_argument("idealloc: requested size > allocated");
        if (!seen.insert(j.id).second)
            throw std::invalid_argument("idealloc: duplicate job id");
    }
}

// The bootstrap heuristic: sort by decreasing size (ties by decreasing
// lifespan), then first-fit. "Big-rocks-first" / SLFF -- the paper's baseline
// and initial best. A good, cheap seed the stochastic search must beat.
Placement bootstrap(const std::vector<Job>& jobs, Offset start) {
    std::vector<Job> ordered = jobs;
    std::sort(ordered.begin(), ordered.end(), [](const Job& a, const Job& b) {
        if (a.size != b.size) return a.size > b.size;
        return a.lifespan() > b.lifespan();
    });
    return first_fit(ordered, start);
}

// Valid epsilon range for the boxing core (Inequality 11), given r = h_max/h_min.
// Returns {lo, hi}; lo > hi signals "no boxing configuration is valid" (the
// caller then relies on the dummy-job prelude fix having enlarged r).
std::pair<double, double> epsilon_range(Size h_min, Size h_max) {
    const double r = static_cast<double>(h_max) / static_cast<double>(h_min);
    const double log2r = std::log2(r);
    const double golden = (std::sqrt(5.0) - 1.0) / 2.0; // ~0.618033
    const double lo = std::pow(std::pow(log2r, 14.0) / r, 1.0 / 6.0);
    const double hi = golden * log2r * log2r;
    return {lo, hi};
}

} // namespace

Result solve(std::vector<Job> jobs, const Options& opts) {
    validate(jobs);

    Result result;
    if (jobs.empty()) return result;

    result.load = max_load(jobs);
    const Offset start = opts.start;

    // --- Prelude: elementary cases solved exactly, in linear time. ---
    Stats s = analyze(jobs);

    if (s.all_same_size || s.max_concurrency <= 1) {
        // Equal sizes -> IGC optimal; non-overlapping -> everything at start.
        Placement p = s.all_same_size ? interval_graph_coloring(jobs)
                                      : Placement{};
        if (!s.all_same_size) {
            for (const auto& j : jobs) p.offsets[j.id] = start;
            p.makespan = s.h_max;
        } else {
            // Shift IGC offsets by the start address.
            for (auto& [id, off] : p.offsets) off += start;
        }
        result.placement = std::move(p);
        result.elementary = true;
        result.iterations_run = 0;
        return result;
    }

    // --- Prelude: enforce the r = h_max/h_min invariant (Inequality 12). ---
    // If the spread is too small for a valid epsilon range, inject a tall dummy
    // job spanning the whole timeline. It is boxed like any other job but
    // dropped before the final placement, so it only widens r.
    // The dummy is boxed alongside the real jobs but is dropped implicitly at
    // placement time, since the final first-fit iterates over `jobs` only.
    std::vector<Job> boxing_input = jobs;
    constexpr double kMinRatio = 2216.53;
    if (static_cast<double>(s.h_max) <
        std::ceil(kMinRatio * static_cast<double>(s.h_min))) {
        Time t_lo = jobs.front().start, t_hi = jobs.front().end;
        for (const auto& j : jobs) {
            t_lo = std::min(t_lo, j.start);
            t_hi = std::max(t_hi, j.end);
        }
        Job dummy;
        dummy.id = (Id{1} << 63) | 0x1; // disjoint from any real / box id
        dummy.size = static_cast<Size>(std::ceil(kMinRatio *
                                                 static_cast<double>(s.h_min)));
        dummy.start = t_lo - 1;
        dummy.end = t_hi + 1;
        boxing_input.push_back(dummy);
        s = analyze(boxing_input);
    }

    // --- Epsilon calibration (Section 5.6). ---
    auto [eps_lo, eps_hi] = epsilon_range(s.h_min, s.h_max);
    if (!(eps_lo > 0.0) || eps_lo > eps_hi) {
        // Fall back to a safe small value if the range is degenerate.
        eps_lo = 0.1;
        eps_hi = std::max(0.1, eps_lo);
    }

    // --- Bootstrapping loop (Section 5.5). Keep the best of SLFF and every
    // stochastic box-unbox-place iteration; stop early on the frag target. ---
    Placement best = bootstrap(jobs, start);
    const double target_ratio = std::max(1.0, opts.max_fragmentation);
    const Size target_makespan =
        static_cast<Size>(std::floor(target_ratio *
                                     static_cast<double>(result.load)));

    // One box-unbox-place iteration, fully self-contained so iterations can run
    // on independent threads. `eps` drives boxing; `iter_seed` seeds this
    // iteration's randomness, making each iteration deterministic given its
    // index (so results are reproducible regardless of thread scheduling).
    auto run_iteration = [&](double eps, std::uint64_t iter_seed) -> Placement {
        std::mt19937_64 iter_rng(iter_seed);
        Boxer boxer(eps, iter_rng);
        auto sparse = boxer.box_and_place(boxing_input);

        // Turn the sparse offsets into an ordering (increasing offset) and
        // squeeze the ORIGINAL buffers with first-fit -- the feasibility
        // guarantee. The dummy job, if any, is dropped here.
        std::vector<Job> ordered = jobs;
        std::sort(ordered.begin(), ordered.end(),
                  [&](const Job& a, const Job& b) {
                      const Offset oa = sparse.count(a.id) ? sparse[a.id] : 0;
                      const Offset ob = sparse.count(b.id) ? sparse[b.id] : 0;
                      if (oa != ob) return oa < ob;
                      return a.id < b.id;
                  });
        return first_fit(ordered, start, iter_seed);
    };

    // eps schedule: iteration 0 uses the deepest-recursion end of the valid
    // range; the rest are spread across [eps_lo, eps_hi] deterministically by
    // index (no shared RNG, so it parallelizes cleanly).
    const std::uint32_t n_iters = opts.max_iterations;
    auto eps_for = [&](std::uint32_t i) -> double {
        if (i == 0 || n_iters <= 1) return eps_lo;
        const double frac = static_cast<double>(i) / (n_iters - 1);
        return eps_lo + frac * (eps_hi - eps_lo);
    };

    std::atomic<std::uint32_t> iters{0};
    if (best.makespan > target_makespan && n_iters > 0) {
        // Decide worker count: bounded by iterations, hardware, and the opt-in.
        unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0) hw = 1;
        unsigned workers = std::min<unsigned>(
            {opts.max_threads ? opts.max_threads : hw, hw, n_iters});

        std::atomic<Size> best_makespan{best.makespan};
        std::atomic<bool> stop{false};
        std::atomic<std::uint32_t> next{0};
        std::mutex best_mtx;

        auto worker = [&](std::uint64_t base_seed) {
            for (;;) {
                if (stop.load(std::memory_order_relaxed)) return;
                const std::uint32_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= n_iters) return;
                iters.fetch_add(1, std::memory_order_relaxed);

                Placement p = run_iteration(eps_for(i), base_seed ^ (0x9E3779B97F4A7C15ull * (i + 1)));

                // Publish if better than the running best.
                if (p.makespan < best_makespan.load(std::memory_order_relaxed)) {
                    std::lock_guard<std::mutex> lk(best_mtx);
                    if (p.makespan < best.makespan) {
                        best = std::move(p);
                        best_makespan.store(best.makespan, std::memory_order_relaxed);
                    }
                }
                if (best_makespan.load(std::memory_order_relaxed) <= target_makespan)
                    stop.store(true, std::memory_order_relaxed);
            }
        };

        if (workers <= 1) {
            worker(opts.seed);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(workers);
            for (unsigned w = 0; w < workers; ++w)
                pool.emplace_back(worker, opts.seed + w);
            for (auto& t : pool) t.join();
        }
    }

    result.placement = std::move(best);
    result.iterations_run = iters.load();
    return result;
}

} // namespace idealloc
