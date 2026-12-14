use filterpy_rust_core::{q_discrete_white_noise, KalmanFilter};
use nalgebra::{DMatrix, DVector};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A scalar position sensor estimates both position and velocity.
    let mut filter = KalmanFilter::new(
        DVector::from_vec(vec![0.0, 1.0]),
        DMatrix::identity(2, 2) * 10.0,
        DMatrix::from_row_slice(2, 2, &[1.0, 1.0, 0.0, 1.0]),
        q_discrete_white_noise(2, 1.0, 0.01, 1, true)?,
        DMatrix::from_row_slice(1, 2, &[1.0, 0.0]),
        DMatrix::from_element(1, 1, 0.25),
    )?;
    let observations = [Some(0.9), Some(2.2), None, Some(4.1), Some(4.8)];
    println!("step,observation,estimated_position,estimated_velocity");
    for (step, value) in observations.iter().enumerate() {
        filter.predict(None, None, 1.0)?;
        let observation = value.map(|z| DVector::from_vec(vec![z]));
        filter.update(observation.as_ref())?;
        println!("{step},{value:?},{:.6},{:.6}", filter.x()[0], filter.x()[1]);
    }
    Ok(())
}
