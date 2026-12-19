# When can a weak detection rejoin an existing track?

We implemented the score reassessment idea from [BoostTrack++](https://arxiv.org/html/2408.13003v1)
for Covryn's streaming tracker. The [authors' code](https://github.com/vukasin-stanojevic/BoostTrack/tree/fb5bfc3a8f067476565e753b3a73df4d757c9d03)
served as a reference. Results here describe our adaptation. We did not run their full tracker,
appearance model, camera stabilizer or offline interpolation.

The scorer reads only current detections and previous Covryn tracks. It keeps up to
seven observed boxes per track. It estimates velocity from up to three recent
steps and predicts the centre without changing the size. A return can use one
intervening missed frame. The observation history resets after that gap.

Each detection and predicted track get three votes of equal weight.

* Buffered overlap uses equation 7 of the paper. The confidence proxy is
  0.9 raised to the larger of missed frames and the number of missing
  observations in the seven-frame history.
* Shape compares width to width and height to height using the authors'
  corrected normalization.
* Motion uses squared Mahalanobis distance in centre and size coordinates.
  Covryn does not expose its posterior covariance. We use diagonal variance
  of increments, padding short histories with the first box. We add noise
  variances from 12% of each dimension for the centre and 16% for size.
  One gap doubles the variances. Distance above 13.2767 is ineligible.

Only a confirmed ID with three consecutive observations can support a
promotion. A strong competing detection or another predicted ID overlapping
by at least 0.15 blocks it. The pair needs at least 0.30 raw overlap and
its similarity must lead alternatives in both directions by at least 0.10.

For a weak score in [0.10, 0.50), the prospective score is 65% of the
original plus 35% of similarity raised to 1.5. Crossing 0.50 qualifies.
Similarity above 0.95 also qualifies, relaxed to 0.9425 after one miss.
A qualifying score becomes exactly 0.50. The gap-only option considers
only an ID missing in the previous frame.

Covryn's shared-motion preset permits new IDs at 0.50. These guards
cannot guarantee assignment to the intended ID before Covryn updates.
Compare each promotion's target against the resulting association.
Even a correct assignment can influence later shared-motion estimates,
track birth order and visible numeric IDs.
