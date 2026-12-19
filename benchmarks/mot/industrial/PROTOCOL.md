# Industrial transfer test

The candidate is **combined**. Try to recover a weak box after one missed frame
using [BoostTrack++ ideas](BOOST.md), then check a track's history of unmodified
detector scores using [Frigate ideas](TRUST.md). These are adaptations within
Covryn. Both configurations were developed on other footage. There is no
training on these four clips by this project. We cannot establish whether the
pretrained detector has seen similar source material.

## Selection and controls

* Take the first three earthmoving sequences in archive order, the first 3,000
  consecutive images in each. Use COCO truck, 30 fps assumed and one replay
  per sequence. The labels cover four truck identities, so this is a narrow
  test of continuity.
* Take baggage frames 1–1,147 at 60 fps with COCO suitcase. An annotation
  review found an unlabelled bag later. Stop before the second person enters.
  Treat the source's model-assisted masks as provisional. Score people on
  frames 1–1,582 separately as a diagnostic. Never pool those frames twice.
* Use YOLOX-Nano at 0.10 with the repository connector. Each method sees
  identical ordered boxes and scores in the original image coordinates.
  Include empty frames. Reinitialize every method at each sequence boundary.
  The scorer sees labels only after all outputs have been frozen.
* Run the repository's pinned OC-SORT and ByteTrack adapters unchanged.
  Compare Covryn shared motion, each adaptation alone and both together.
  Also report broader promotion without requiring a gap, and a stricter
  admission rule without the isolated-box shortcut. Neither can replace the
  primary candidate after scoring.
* Read only the present and past. No interpolation, editing earlier decisions
  or emitting predictions during a gap. Check a cold 120-frame replay against
  each full run and record every promotion that misses its intended ID.
  A confirmation delay can still lose recall.

## Before recommending a change

Use TrackEval single-class MOT format with CLEAR overlap 0.50, Identity and
HOTA. Count false positives per reported box per frame. Pool over three
truck clips and the selected baggage interval by combining metric statistics.
Also show each video, trucks together and the person diagnostic separately.

Require fewer false positives than both OC-SORT and unchanged Covryn,
at least 67% pooled recall and no loss of an existing matched object-frame.
Check retained assignments for split or merged IDs after allowing a consistent
renumbering. Reject increases in switches or interruptions for any object,
drops in IDF1 or HOTA, and promotions that miss their target. Check for
individual clip regressions as well. A tie on zero false positives cannot
establish a win. A different domain cannot revalidate an earlier 67% result.

Record all failures. Once scored, these clips become development data.
