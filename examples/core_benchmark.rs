//! Same-input numerical-core timing fixture, without Python or allocator hooks.
//!
//! Build this exact source in the before/after worktrees with `--release`.
//! Construction and input generation are outside timing; prediction, correction,
//! required diagnostics and result destruction are inside. Each repetition
//! starts from the same state. JSON retains every sample and final x/P.
//! Arguments are `[steps] [repetitions] [case-name]`; omitting the case runs all.

use filterpy_rust_core::KalmanFilter;
use nalgebra::{DMatrix, DVector};
use std::hint::black_box;
use std::time::Instant;

#[derive(Clone, Copy)]
pub struct Case {
    pub name: &'static str,
    pub state: usize,
    pub measurement: usize,
}

pub const CASES: [Case; 6] = [
    Case {
        name: "scalar",
        state: 1,
        measurement: 1,
    },
    Case {
        name: "position_velocity_1d",
        state: 2,
        measurement: 1,
    },
    Case {
        name: "position_velocity_2d",
        state: 4,
        measurement: 2,
    },
    Case {
        name: "position_velocity_3d",
        state: 6,
        measurement: 3,
    },
    Case {
        name: "box_state",
        state: 6,
        measurement: 4,
    },
    Case {
        name: "dynamic_fallback",
        state: 9,
        measurement: 3,
    },
];

pub fn fixture(case: Case, steps: usize) -> (KalmanFilter, Vec<Option<DVector<f64>>>) {
    let (n, m) = (case.state, case.measurement);
    let mut f = DMatrix::identity(n, n);
    for index in 0..m.min(n - m) {
        f[(index, index + m)] = 0.125;
    }
    let mut h = DMatrix::zeros(m, n);
    for index in 0..m {
        h[(index, index)] = 1.0;
    }
    let p = DMatrix::identity(n, n) * 3.0 + DMatrix::from_element(n, n, 0.05);
    let r = DMatrix::identity(m, m) * 0.15 + DMatrix::from_element(m, m, 0.02);
    let filter = KalmanFilter::new(
        DVector::zeros(n),
        p,
        f,
        DMatrix::identity(n, n) * 0.01,
        h,
        r,
    )
    .unwrap();
    let measurements = (0..steps)
        .map(|step| {
            if step % 37 == 19 {
                return None;
            }
            Some(DVector::from_iterator(
                m,
                (0..m).map(|index| {
                    let phase = step as f64 * 0.013 + index as f64 * 0.21;
                    phase.sin() * 2.0
                        + (phase * 0.37).cos() * 0.3
                        + if step % 211 == 97 { 20.0 } else { 0.0 }
                }),
            ))
        })
        .collect();
    (filter, measurements)
}

pub fn replay(filter: &mut KalmanFilter, observations: &[Option<DVector<f64>>], gated: bool) {
    for observation in observations {
        filter.predict(None, None, 1.0).unwrap();
        if gated {
            black_box(
                filter
                    .update_gated(observation.as_ref(), Some(16.0))
                    .unwrap(),
            );
        } else {
            filter.update(observation.as_ref()).unwrap();
        }
        black_box(filter.x());
        black_box(filter.p());
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let steps: usize = args
        .get(1)
        .map_or(20_000, |x| x.parse().expect("steps must be an integer"));
    let repetitions: usize = args
        .get(2)
        .map_or(9, |x| x.parse().expect("repetitions must be an integer"));
    let selected = args.get(3);
    assert!(steps > 0 && repetitions > 0);
    let fixtures: Vec<_> = CASES
        .iter()
        .filter(|case| selected.is_none_or(|name| case.name == name))
        .flat_map(|&case| {
            [false, true].map(|gated| {
                let (filter, measurements) = fixture(case, steps);
                (case, gated, filter, measurements)
            })
        })
        .collect();
    assert!(!fixtures.is_empty(), "unknown case name");
    for (_, gated, filter, observations) in &fixtures {
        replay(&mut filter.clone(), observations, *gated);
    }
    let mut timings = vec![Vec::with_capacity(repetitions); fixtures.len()];
    let mut final_states = Vec::with_capacity(fixtures.len());
    for (_, gated, filter, observations) in &fixtures {
        let mut copy = filter.clone();
        replay(&mut copy, observations, *gated);
        final_states.push((copy.x().clone(), copy.p().clone()));
    }
    for repetition in 0..repetitions {
        // Rotate order so a particular dimension is not always first or last.
        for offset in 0..fixtures.len() {
            let index = (offset + repetition) % fixtures.len();
            let (_, gated, template, observations) = &fixtures[index];
            let mut filter = template.clone();
            let started = Instant::now();
            replay(&mut filter, observations, *gated);
            let elapsed = started.elapsed().as_nanos();
            assert_eq!(filter.x(), &final_states[index].0);
            assert_eq!(filter.p(), &final_states[index].1);
            timings[index].push(elapsed);
        }
    }
    println!("{{\"steps\":{steps},\"repetitions\":{repetitions},\"cases\":[");
    for (index, (case, gated, _, _)) in fixtures.iter().enumerate() {
        let (x, p) = &final_states[index];
        println!(
            "{}{{\"name\":\"{}\",\"state_dimension\":{},\"measurement_dimension\":{},\"gated\":{},\"nanoseconds\":{:?},\"final_x\":{:?},\"final_p_column_major\":{:?}}}",
            if index == 0 { "" } else { "," }, case.name, case.state, case.measurement,
            gated, timings[index], x.as_slice(), p.as_slice(),
        );
    }
    println!("]}}");
}
