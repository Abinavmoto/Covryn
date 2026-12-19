# Confidence history

Frigate's [object check](https://github.com/blakeblackshear/frigate/blob/aa063a28da370fd4ef6951ed36f22256fec2be2a/frigate/track/tracked_object.py#L91-L124)
keeps up to ten scores, including a zero when a detection is absent.
It compares their median to a configured threshold. Once the object's
score qualifies, it stays accepted. Its [Norfair adapter](https://github.com/blakeblackshear/frigate/blob/aa063a28da370fd4ef6951ed36f22256fec2be2a/frigate/track/norfair_tracker.py#L317-L326)
can initialize the history from earlier detections.

Our independent [adaptation](trust.py) sees only current confirmed,
observed Covryn reports, grouped by camera and class. It uses the
original detector score even if association used a revised score.
It pads histories shorter than three with zeros. A median of at least
0.50 qualifies. Scores at least 0.75 qualify immediately. By default a
score of 0.50 or more also qualifies immediately unless a higher-scoring
box has at least 0.50 intersection over union with it. This avoids
requiring another observation of an isolated object. The optional
`Trust(crowded_only=False)` disables only this last shortcut. Once a
track qualifies it stays accepted through four consecutive missing
frames. A fifth missing frame clears its history. The method never
emits a box in an absent frame or changes an earlier decision. Waiting
for confirmation can delay first visibility.

We used 16 previously scored DanceTrack clips to explore overlap,
confidence, window and gap settings. These are development results.
On the four clips used in the preceding field study, the default rule
reduced false positives from 2,460 to 2,350 and switches from 516 to 500.
It lost 53 correct matches. Six retained matches changed assigned ID.
These totals describe the adaptation. The full Frigate application was
never run.
