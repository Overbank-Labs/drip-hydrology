// Copyright 2026 Overbank Labs LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Configurable Rayon thread-pool management for local multi-core and distributed cluster runs.
//!
//! Honors `DRIP_NUM_THREADS`, then `RAYON_NUM_THREADS`, then hardware/cgroup parallelism
//! (`std::thread::available_parallelism`). Caches `rayon::ThreadPool` instances per thread count
//! so repeated simulation or calibration runs never incur thread-spawning overhead and never
//! oversubscribe outer-loop workers or cluster slots.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::{ThreadPool, ThreadPoolBuilder};

/// Minimum HRU / aquifer count before dispatching work to Rayon threads.
pub const PAR_HRU_THRESHOLD: usize = 128;
/// Minimum reaches in a topological level set before dispatching to Rayon threads.
pub const PAR_REACH_THRESHOLD: usize = 32;
/// Minimum lateral Darcy edges before dispatching to Rayon threads.
pub const PAR_CONN_THRESHOLD: usize = 256;

/// Global default thread count override (`0` means auto-detect via env / hardware).
static DEFAULT_NUM_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Cached Rayon pools keyed by thread count (`>= 2`).
static POOL_CACHE: OnceLock<Mutex<HashMap<usize, Arc<ThreadPool>>>> = OnceLock::new();

thread_local! {
    /// Active thread budget for the current execution scope (`0` = outside `with_thread_pool`).
    static ACTIVE_THREADS: Cell<usize> = const { Cell::new(0) };
}

struct ActiveThreadsGuard {
    prev: usize,
}

impl ActiveThreadsGuard {
    fn enter(n: usize) -> Self {
        let prev = ACTIVE_THREADS.with(|c| {
            let p = c.get();
            c.set(n);
            p
        });
        Self { prev }
    }
}

impl Drop for ActiveThreadsGuard {
    fn drop(&mut self) {
        ACTIVE_THREADS.with(|c| c.set(self.prev));
    }
}

/// Detect default available parallelism honoring `DRIP_NUM_THREADS`, `RAYON_NUM_THREADS`,
/// and OS/cgroup CPU affinity (`std::thread::available_parallelism`).
pub fn available_threads() -> usize {
    for var in ["DRIP_NUM_THREADS", "RAYON_NUM_THREADS"] {
        if let Ok(raw) = std::env::var(var) {
            if let Ok(n) = raw.trim().parse::<usize>() {
                if n >= 1 {
                    return n;
                }
            }
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Set process-wide default thread count for `drip` simulations (`None` or `Some(0)` restores auto).
pub fn set_num_threads(n: Option<usize>) {
    DEFAULT_NUM_THREADS.store(n.unwrap_or(0), Ordering::Relaxed);
}

/// Return the currently configured default thread count.
pub fn get_num_threads() -> usize {
    let configured = DEFAULT_NUM_THREADS.load(Ordering::Relaxed);
    if configured > 0 {
        configured
    } else {
        available_threads()
    }
}

/// Return the effective thread count for the current calling scope.
#[inline]
pub fn effective_threads() -> usize {
    let active = ACTIVE_THREADS.with(|c| c.get());
    if active > 0 {
        active
    } else {
        get_num_threads()
    }
}

/// Returns `true` when work size warrants parallel dispatch under the current thread budget.
#[inline]
pub fn should_parallelize(work_len: usize, threshold: usize) -> bool {
    work_len >= threshold && effective_threads() > 1
}

/// Return or create a cached Rayon thread pool with exactly `n` threads (`n >= 2`).
fn get_or_create_pool(n: usize) -> Arc<ThreadPool> {
    let cache = POOL_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pool) = guard.get(&n) {
        return Arc::clone(pool);
    }
    let pool = Arc::new(
        ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(move |idx| format!("drip-worker-{n}-{idx}"))
            .build()
            .expect("failed to build Rayon thread pool"),
    );
    guard.insert(n, Arc::clone(&pool));
    pool
}

/// Execute `f` under a bounded thread budget without oversubscribing global pools.
///
/// - `num_threads == Some(1)` (or resolved default `1`): runs directly on the caller thread
///   with `ACTIVE_THREADS = 1`, disabling Rayon dispatch completely.
/// - `num_threads == Some(k)` (`k >= 2`): installs into a cached `k`-thread Rayon pool.
/// - Fast path: if already executing inside a scope matching `target`, avoids mutex/re-install.
pub fn with_thread_pool<R, F>(num_threads: Option<usize>, f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    let target = match num_threads {
        Some(0) | None => get_num_threads(),
        Some(k) => k,
    }
    .max(1);

    let current = ACTIVE_THREADS.with(|c| c.get());
    if current == target {
        return f();
    }

    if target == 1 {
        let _guard = ActiveThreadsGuard::enter(1);
        return f();
    }

    // If already running on a Rayon worker thread belonging to a pool of size `target`,
    // avoid re-entering `pool.install` while still propagating `ACTIVE_THREADS`.
    if rayon::current_thread_index().is_some() && rayon::current_num_threads() == target {
        let _guard = ActiveThreadsGuard::enter(target);
        return f();
    }

    let pool = get_or_create_pool(target);
    pool.install(|| {
        let _guard = ActiveThreadsGuard::enter(target);
        f()
    })
}

/// Safely extract disjoint mutable references at strictly ascending unique indices in `O(indices.len())`.
///
/// Panics if `sorted_indices` is not strictly ascending or contains an out-of-bounds index.
#[inline]
pub fn disjoint_mut_refs<'a, T>(slice: &'a mut [T], sorted_indices: &[usize]) -> Vec<&'a mut T> {
    let mut out = Vec::with_capacity(sorted_indices.len());
    let mut rest = slice;
    let mut offset = 0usize;
    for &idx in sorted_indices {
        let rel = idx
            .checked_sub(offset)
            .expect("sorted_indices must be strictly ascending");
        let (_, tail) = rest.split_at_mut(rel);
        let (elem, next_rest) = tail.split_first_mut().expect("index out of bounds");
        out.push(elem);
        rest = next_rest;
        offset = idx + 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_disjoint_mut_refs_and_pool_budget() {
        let mut data = vec![10, 20, 30, 40, 50];
        {
            let refs = disjoint_mut_refs(&mut data, &[1, 3, 4]);
            for r in refs {
                *r += 1;
            }
        }
        assert_eq!(data, vec![10, 21, 30, 41, 51]);

        let t1 = with_thread_pool(Some(1), || effective_threads());
        assert_eq!(t1, 1);
        assert!(!with_thread_pool(Some(1), || should_parallelize(10_000, PAR_HRU_THRESHOLD)));

        let t2 = with_thread_pool(Some(2), || (effective_threads(), rayon::current_num_threads()));
        assert_eq!(t2, (2, 2));
    }
}
