//! Optional tracking bindings; detector and video dependencies stay external.
use crate::tracking::{BoundingBox, Detection, MultiObjectTracker, TrackerConfig};
use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type TrackRow = (
    u64,
    (f64, f64, f64, f64),
    Option<u32>,
    f64,
    f64,
    f64,
    usize,
    bool,
    bool,
    f64,
    f64,
);

#[pyclass(name = "_MultiObjectTracker", module = "filterpy_rust._core")]
struct PyMultiObjectTracker {
    inner: MultiObjectTracker,
    max_detections: usize,
}

#[pymethods]
impl PyMultiObjectTracker {
    #[new]
    #[pyo3(signature = (*, max_tracks=256, max_detections=256, max_age_s=1.0,
        min_hits=2, max_mahalanobis_squared=16.0,
        acceleration_spectral_density=25.0, size_spectral_density=4.0,
        measurement_variance=4.0, initial_velocity_variance=100.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        max_tracks: usize,
        max_detections: usize,
        max_age_s: f64,
        min_hits: usize,
        max_mahalanobis_squared: f64,
        acceleration_spectral_density: f64,
        size_spectral_density: f64,
        measurement_variance: f64,
        initial_velocity_variance: f64,
    ) -> PyResult<Self> {
        let config = TrackerConfig {
            max_tracks,
            max_detections,
            max_age_s,
            min_hits,
            max_mahalanobis_squared,
            acceleration_spectral_density,
            size_spectral_density,
            measurement_variance,
            initial_velocity_variance,
        };
        Ok(Self {
            inner: MultiObjectTracker::new(config)
                .map_err(|error| PyValueError::new_err(error.to_string()))?,
            max_detections,
        })
    }

    fn update(
        &mut self,
        py: Python<'_>,
        timestamp_s: f64,
        boxes: PyReadonlyArray2<'_, f64>,
        scores: &Bound<'_, PyAny>,
        class_ids: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<TrackRow>> {
        let mut detections: Vec<_> = {
            let view = boxes.as_array();
            if view.ncols() != 4 {
                return Err(PyValueError::new_err("boxes must have shape (N, 4)"));
            }
            let count = view.nrows();
            // Keep metadata as Python objects until the capacity check succeeds.
            // Extracting Vec arguments in the signature would allocate before
            // this method body, even when the frame exceeds its configured limit.
            if count > self.max_detections {
                return Err(PyValueError::new_err(format!(
                    "detections capacity {} exceeded by requested count {count}",
                    self.max_detections
                )));
            }
            // Own the bounded box data before calling Python metadata methods.
            // Such methods can execute arbitrary Python, including modifying
            // the original NumPy input; no borrowed view is used afterward.
            view.outer_iter()
                .map(|b| Detection {
                    bbox: BoundingBox {
                        x_min: b[0],
                        y_min: b[1],
                        x_max: b[2],
                        y_max: b[3],
                    },
                    confidence: 0.0,
                    class_id: None,
                })
                .collect()
        };
        let count = detections.len();
        if scores.len()? != count || class_ids.len()? != count {
            return Err(PyValueError::new_err(
                "boxes must be (N, 4); scores and class_ids must have length N",
            ));
        }
        for (index, detection) in detections.iter_mut().enumerate() {
            // Read exactly the bounded number of rows. A custom metadata
            // sequence cannot cause unbounded Vec extraction by lying in len().
            detection.confidence = scores.get_item(index)?.extract()?;
            detection.class_id = class_ids.get_item(index)?.extract()?;
        }
        // Own all inputs before releasing the GIL. Independent tracker instances
        // may run concurrently; PyO3 guards mutable borrowing of this instance.
        let tracks = py
            .detach(|| self.inner.update(timestamp_s, &detections))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(tracks
            .into_iter()
            .map(|track| {
                (
                    track.id,
                    (
                        track.bbox.x_min,
                        track.bbox.y_min,
                        track.bbox.x_max,
                        track.bbox.y_max,
                    ),
                    track.class_id,
                    track.confidence,
                    track.last_seen_s,
                    track.age_s,
                    track.hits,
                    track.confirmed,
                    track.observed,
                    track.velocity_x,
                    track.velocity_y,
                )
            })
            .collect())
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMultiObjectTracker>()
}
