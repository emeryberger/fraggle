#include "idealloc/placement.h"

#include <algorithm>
#include <cstdint>
#include <queue>
#include <random>

namespace idealloc {

namespace {

// Round `value` up to the next multiple of `alignment` (a power-of-two-agnostic
// rounding; alignment is guaranteed non-zero by input validation).
inline Offset align_up(Offset value, Size alignment) noexcept {
    if (alignment <= 1) return value;
    const Offset rem = value % alignment;
    return rem == 0 ? value : value + (alignment - rem);
}

} // namespace

Placement interval_graph_coloring(const std::vector<Job>& jobs) {
    Placement out;
    if (jobs.empty()) return out;

    // Row height is the common size; if sizes happen to differ we use the max so
    // the packing stays valid (IGC is only *optimal* for equal sizes).
    Size row_height = 0;
    for (const auto& j : jobs) row_height = std::max(row_height, j.size);

    std::unordered_map<Id, Size> size_by_id;
    std::unordered_map<Id, std::size_t> row_of; // live job -> its row index
    size_by_id.reserve(jobs.size());
    for (const auto& j : jobs) size_by_id[j.id] = j.size;

    // Lowest-free-row-first: a min-heap of freed row indices, and a high-water
    // `next_row` counter for when no freed row is available.
    std::priority_queue<std::size_t, std::vector<std::size_t>,
                        std::greater<std::size_t>> free_rows;
    std::size_t next_row = 0;
    std::size_t peak_rows = 0;

    for (const auto& e : make_events(jobs)) {
        if (e.is_dealloc) {
            auto it = row_of.find(e.job);
            if (it != row_of.end()) {
                free_rows.push(it->second);
                row_of.erase(it);
            }
        } else {
            std::size_t row;
            if (!free_rows.empty()) {
                row = free_rows.top();
                free_rows.pop();
            } else {
                row = next_row++;
            }
            row_of[e.job] = row;
            out.offsets[e.job] = static_cast<Offset>(row) * row_height;
            peak_rows = std::max(peak_rows, row + 1);
        }
    }

    out.makespan = static_cast<Size>(peak_rows) * row_height;
    return out;
}

namespace {

// Augmented interval tree (treap) over PLACED jobs' time intervals. It answers,
// for a query interval, "which already-placed jobs overlap me in time" in
// O(log n + k) expected, using O(n) memory -- replacing the old precomputed
// interference graph, whose O(n * concurrency) memory blew past RAM (and into
// swap) on large, high-concurrency traces. Intervals are keyed by start time
// and each node caches the max end time in its subtree so whole branches that
// end before the query can be pruned.
class IntervalTree {
public:
    explicit IntervalTree(std::size_t capacity, std::uint64_t seed)
        : rng_(seed) {
        nodes_.reserve(capacity);
    }

    // Insert a placed job's interval (exclusive: live on (s, e)) with its
    // assigned offset range [off, off+size).
    void insert(Time s, Time e, Offset off, Size size) {
        const int idx = static_cast<int>(nodes_.size());
        nodes_.push_back(Node{s, e, off, size, e, next_prio(), -1, -1});
        root_ = insert_rec(root_, idx);
    }

    // Append the offset ranges [lo, hi) blocked by jobs overlapping (qs, qe).
    void collect_overlaps(Time qs, Time qe,
                          std::vector<std::pair<Offset, Offset>>& out) const {
        collect_rec(root_, qs, qe, out);
    }

private:
    struct Node {
        Time s, e;        // this interval's (start, end), live on the open range
        Offset off;       // assigned offset
        Size size;        // occupies [off, off+size)
        Time max_e;       // max end time in this subtree (augmentation)
        std::uint64_t prio;
        int l, r;
    };

    std::uint64_t next_prio() { return rng_(); }

    void pull(int i) {
        Node& n = nodes_[i];
        n.max_e = n.e;
        if (n.l != -1) n.max_e = std::max(n.max_e, nodes_[n.l].max_e);
        if (n.r != -1) n.max_e = std::max(n.max_e, nodes_[n.r].max_e);
    }

    int rotate_right(int i) {
        int l = nodes_[i].l;
        nodes_[i].l = nodes_[l].r;
        nodes_[l].r = i;
        pull(i);
        pull(l);
        return l;
    }
    int rotate_left(int i) {
        int r = nodes_[i].r;
        nodes_[i].r = nodes_[r].l;
        nodes_[r].l = i;
        pull(i);
        pull(r);
        return r;
    }

    int insert_rec(int root, int idx) {
        if (root == -1) return idx;
        if (nodes_[idx].s < nodes_[root].s) {
            nodes_[root].l = insert_rec(nodes_[root].l, idx);
            if (nodes_[nodes_[root].l].prio < nodes_[root].prio)
                root = rotate_right(root);
        } else {
            nodes_[root].r = insert_rec(nodes_[root].r, idx);
            if (nodes_[nodes_[root].r].prio < nodes_[root].prio)
                root = rotate_left(root);
        }
        pull(root);
        return root;
    }

    void collect_rec(int i, Time qs, Time qe,
                     std::vector<std::pair<Offset, Offset>>& out) const {
        if (i == -1) return;
        const Node& n = nodes_[i];
        // Prune: every interval in this subtree ends at or before the query
        // starts, so none can overlap.
        if (n.max_e <= qs) return;
        collect_rec(n.l, qs, qe, out);
        // Exclusive-interval overlap: (n.s, n.e) and (qs, qe) intersect.
        if (n.s < qe && qs < n.e) out.emplace_back(n.off, n.off + n.size);
        // The right subtree holds intervals with start >= n.s; recurse only if
        // some could still start before the query ends.
        if (n.s < qe) collect_rec(n.r, qs, qe, out);
    }

    std::vector<Node> nodes_;
    int root_ = -1;
    std::mt19937_64 rng_;
};

} // namespace

Placement first_fit(const std::vector<Job>& jobs_in_order,
                    Offset start,
                    std::uint64_t seed) {
    Placement out;
    out.makespan = 0;
    out.offsets.reserve(jobs_in_order.size());

    IntervalTree placed(jobs_in_order.size(), seed);
    std::vector<std::pair<Offset, Offset>> blocked; // scratch, reused per job

    for (const auto& job : jobs_in_order) {
        // Gather the offset ranges already occupied by time-overlapping jobs.
        blocked.clear();
        placed.collect_overlaps(job.start, job.end, blocked);
        std::sort(blocked.begin(), blocked.end());

        // Sweep upward from `start`, jumping past every conflicting block until
        // we find a gap that both fits `job.size` and meets its alignment.
        Offset run = align_up(start, job.alignment);
        for (const auto& [lo, hi] : blocked) {
            if (lo >= run + job.size) break;   // gap below this block is enough
            if (hi > run) run = align_up(hi, job.alignment); // jump past block
        }

        placed.insert(job.start, job.end, run, job.size);
        out.offsets[job.id] = run;
        out.makespan = std::max(out.makespan, (run - start) + job.size);
    }

    return out;
}

} // namespace idealloc
