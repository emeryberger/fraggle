// Minimal reproducer for a panic in `coreba::algo::idealloc`.
//
//   thread '<unnamed>' panicked at rand-0.8.7/src/rng.rs:134:
//   cannot sample empty range
//
// It fires on a rayon worker thread, so the whole process aborts (exit 101)
// instead of `idealloc` returning a placement.
//
// Instance: two jobs.
//   * job A: size 45056, lifetime (birth=0, death=6)  -- live
//   * job B: size  4096, lifetime (birth=0, death=1)  -- EMPTY open interval
//
// Note job B's lifespan is death - birth - 1 = 0: under coreba's exclusive
// semantics it is never live at any coordinate. `jobset::init` accepts it (it
// only checks birth < death), but the boxing algorithm's size-ratio math then
// samples an empty range and panics. A larger real workload (a Trainium
// allocation trace) hits the same panic; this is the ddmin-minimized case.
//
// Expected: either `jobset::init` rejects the empty-lifetime job, or `idealloc`
// returns a valid placement -- not a process abort.
use coreba::Job;

fn job(id: u32, size: usize, birth: usize, death: usize) -> Job {
    let mut j = Job::new();
    j.id = id;
    j.size = size;
    j.req_size = size;
    j.birth = birth;
    j.death = death;
    j
}

fn main() {
    let jobs = vec![
        job(1, 45056, 0, 6),
        job(2, 4096, 0, 1), // empty open interval (0,1): never live
    ];
    let set = coreba::jobset::init(jobs).expect("jobset::init accepts these");
    let (_registry, makespan) = coreba::algo::idealloc(set, 1.0, 0, 1);
    println!("makespan = {makespan}"); // never reached: panics above
}
