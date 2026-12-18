//! Optional tracking bindings; detector and video dependencies stay external.
use crate::tracking::{
    AssociationMetric, AssociationStage, BoundingBox, Detection, MultiObjectTracker, OverlapConfig,
    TrackedObject, TrackerConfig, TwoStageConfig,
};
use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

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

fn track_row(track: TrackedObject) -> TrackRow {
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
}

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
        measurement_variance=4.0, initial_velocity_variance=100.0, two_stage=None,
        association_metric="mahalanobis", overlap=None))]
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
        two_stage: Option<(f64, f64, f64, f64, f64)>,
        association_metric: &str,
        overlap: Option<(f64, f64, bool)>,
    ) -> PyResult<Self> {
        let metric = match association_metric {
            "mahalanobis" => AssociationMetric::Mahalanobis,
            "gaussian_likelihood" => AssociationMetric::GaussianLikelihood,
            _ => {
                return Err(PyValueError::new_err(
                    "association_metric must be 'mahalanobis' or 'gaussian_likelihood'",
                ))
            }
        };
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
        let stages = two_stage.map(
            |(low, high, new_track, max_lost_age_s, min_reactivation_iou)| TwoStageConfig {
                low_confidence_threshold: low,
                high_confidence_threshold: high,
                new_track_threshold: new_track,
                max_lost_age_s,
                min_reactivation_iou,
            },
        );
        let inner = match (stages, overlap) {
            (None, None) => MultiObjectTracker::with_association_metric(config, metric),
            (Some(stages), None) => {
                MultiObjectTracker::with_two_stage_and_association_metric(config, stages, metric)
            }
            (None, Some(_)) => return Err(PyValueError::new_err("overlap requires two_stage")),
            (Some(stages), Some((high_min_iou, low_min_iou, weight_by_confidence))) => {
                if !matches!(metric, AssociationMetric::Mahalanobis) {
                    return Err(PyValueError::new_err(
                        "overlap requires association_metric='mahalanobis'",
                    ));
                }
                MultiObjectTracker::with_overlap(
                    config,
                    stages,
                    OverlapConfig {
                        high_min_iou,
                        low_min_iou,
                        weight_by_confidence,
                    },
                )
            }
        }
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self {
            inner,
            max_detections,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (
        width, height, fps, unscored=false, observation_recovery=false, dense=false, shared_motion=false
    ))]
    fn for_video(
        width: u32,
        height: u32,
        fps: f64,
        unscored: bool,
        observation_recovery: bool,
        dense: bool,
        shared_motion: bool,
    ) -> PyResult<Self> {
        let inner = if shared_motion {
            if unscored || dense || observation_recovery {
                return Err(PyValueError::new_err(
                    "shared_motion requires scored video without dense or observation_recovery",
                ));
            }
            MultiObjectTracker::for_shared_motion_video(width, height, fps)
        } else if dense {
            if !unscored || observation_recovery {
                return Err(PyValueError::new_err(
                    "dense requires unscored=True and observation_recovery=False",
                ));
            }
            MultiObjectTracker::for_dense_video(width, height, fps)
        } else if unscored {
            MultiObjectTracker::for_unscored_video(width, height, fps)
        } else {
            MultiObjectTracker::for_video(width, height, fps)
        }
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let inner = if observation_recovery {
            inner
                .with_observation_recovery()
                .map_err(|error| PyValueError::new_err(error.to_string()))?
        } else {
            inner
        };
        Ok(Self {
            max_detections: inner.max_detections(),
            inner,
        })
    }

    #[getter]
    fn max_detections(&self) -> usize {
        self.max_detections
    }

    #[pyo3(signature = (timestamp_s, boxes, scores, class_ids, appearance_rgb=None))]
    fn update(
        &mut self,
        py: Python<'_>,
        timestamp_s: f64,
        boxes: PyReadonlyArray2<'_, f64>,
        scores: &Bound<'_, PyAny>,
        class_ids: &Bound<'_, PyAny>,
        appearance_rgb: Option<&Bound<'_, PyAny>>,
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
        let colors = if let Some(rows) = appearance_rgb {
            if rows.len()? != count {
                return Err(PyValueError::new_err("appearance_rgb must have length N"));
            }
            let mut colors = Vec::with_capacity(count);
            for i in 0..count {
                colors.push(rows.get_item(i)?.extract::<Option<[u8; 3]>>()?);
            }
            Some(colors)
        } else {
            None
        };
        // Own all inputs before releasing the GIL. Independent tracker instances
        // may run concurrently; PyO3 guards mutable borrowing of this instance.
        let tracks = py
            .detach(|| match colors {
                Some(rgb) => self
                    .inner
                    .update_with_appearance(timestamp_s, &detections, &rgb),
                None => self.inner.update(timestamp_s, &detections),
            })
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(tracks.into_iter().map(track_row).collect())
    }

    fn lost_tracks(&self) -> PyResult<Vec<TrackRow>> {
        self.inner
            .lost_tracks()
            .map(|tracks| tracks.into_iter().map(track_row).collect())
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn associations(&self) -> Vec<(usize, u64, &'static str)> {
        self.inner
            .associations()
            .iter()
            .map(|association| {
                let stage = match association.stage {
                    AssociationStage::SingleStage => "single_stage",
                    AssociationStage::HighConfidence => "high_confidence",
                    AssociationStage::LowConfidence => "low_confidence",
                    AssociationStage::Reactivation => "reactivation",
                    AssociationStage::Birth => "birth",
                };
                (association.detection_index, association.track_id, stage)
            })
            .collect()
    }

    fn diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let diagnostics = self.inner.diagnostics();
        let result = PyDict::new(py);
        result.set_item("single_stage_matches", diagnostics.single_stage_matches)?;
        result.set_item(
            "high_confidence_matches",
            diagnostics.high_confidence_matches,
        )?;
        result.set_item("low_confidence_matches", diagnostics.low_confidence_matches)?;
        result.set_item("ignored_detections", diagnostics.ignored_detections)?;
        result.set_item("suppressed_births", diagnostics.suppressed_births)?;
        result.set_item("new_track_ids", diagnostics.new_track_ids.clone())?;
        result.set_item(
            "reactivated_track_ids",
            diagnostics.reactivated_track_ids.clone(),
        )?;
        result.set_item("lost_track_ids", diagnostics.lost_track_ids.clone())?;
        result.set_item("expired_track_ids", diagnostics.expired_track_ids.clone())?;
        Ok(result)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMultiObjectTracker>()
}
