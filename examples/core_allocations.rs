//! Allocation counts for the same fixture as `core_benchmark`.
//!
//! This executable is deliberately separate: allocator instrumentation changes
//! the work of an allocation and must not contaminate latency measurements.
//! Counts cover steady-state predict/update only, excluding construction, input
//! generation and the filter clone. Requested bytes are not peak memory or RSS.

#[allow(dead_code)]
#[path = "core_benchmark.rs"]
mod core_benchmark;

use core_benchmark::{fixture, replay, CASES};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct CountedSystem;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static REALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static REQUESTED_BYTES: AtomicUsize = AtomicUsize::new(0);

// The executable delegates every allocation/deallocation to System unchanged;
// the wrapper only records counts while the fixture is running. No allocator
// instrumentation or unsafe code is added to the library itself.
unsafe impl GlobalAlloc for CountedSystem {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: GlobalAlloc's caller supplies a valid layout; System owns the
        // returned allocation and receives that same layout at deallocation.
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() && COUNTING.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            REQUESTED_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: This forwards the unchanged GlobalAlloc contract to System.
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() && COUNTING.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            REQUESTED_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: All allocations were made by System; pointer and layout are
        // passed through unchanged from the GlobalAlloc caller.
        unsafe { System.dealloc(pointer, layout) };
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: The allocation belongs to System and all arguments retain
        // the validity required by GlobalAlloc::realloc.
        let result = unsafe { System.realloc(pointer, layout, new_size) };
        if !result.is_null() && COUNTING.load(Ordering::Relaxed) {
            REALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            REQUESTED_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        result
    }
}

#[global_allocator]
static ALLOCATOR: CountedSystem = CountedSystem;

fn main() {
    let steps: usize = std::env::args().nth(1).map_or(20_000, |value| {
        value.parse().expect("steps must be an integer")
    });
    assert!(steps > 0);
    println!("{{\"steps\":{steps},\"cases\":[");
    for (index, (case, gated)) in CASES
        .iter()
        .flat_map(|&case| [false, true].map(|gated| (case, gated)))
        .enumerate()
    {
        let (template, observations) = fixture(case, steps);
        replay(&mut template.clone(), &observations, gated);
        let mut filter = template.clone();
        ALLOCATIONS.store(0, Ordering::Relaxed);
        REALLOCATIONS.store(0, Ordering::Relaxed);
        REQUESTED_BYTES.store(0, Ordering::Relaxed);
        COUNTING.store(true, Ordering::Relaxed);
        replay(&mut filter, &observations, gated);
        COUNTING.store(false, Ordering::Relaxed);
        let allocations = ALLOCATIONS.load(Ordering::Relaxed);
        let reallocations = REALLOCATIONS.load(Ordering::Relaxed);
        let requested_bytes = REQUESTED_BYTES.load(Ordering::Relaxed);
        println!(
            "{}{{\"name\":\"{}\",\"state_dimension\":{},\"measurement_dimension\":{},\"gated\":{},\"allocations\":{},\"reallocations\":{},\"requested_bytes\":{}}}",
            if index == 0 { "" } else { "," }, case.name, case.state, case.measurement,
            gated, allocations, reallocations, requested_bytes,
        );
    }
    println!("]}}");
}
