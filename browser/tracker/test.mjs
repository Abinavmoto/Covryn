// Smoke-test the exact browser ABI against the compiled Rust tracker.
// Usage: node test.mjs [path/to/covryn_web.wasm]
import { readFile } from "node:fs/promises";
import { strict as assert } from "node:assert";
import {
  configureTracker, loadTracker, readPredictions, setPredictions, updateTracker,
} from "./covryn.mjs";

const binary = process.argv[2] ??
  new URL("./target/wasm32-unknown-unknown/release/covryn_web.wasm", import.meta.url);
const wasm = await readFile(binary);
const { instance, module } = await WebAssembly.instantiate(wasm, {});
assert.deepEqual(WebAssembly.Module.imports(module), []);
const core = instance.exports;
const view = () => new Float64Array(core.memory.buffer, core.buffer_ptr(), 8 * 256);
const box = (x, score = 0.9, label = 2) => [x, 10, x + 25, 38, score, label];
const carton = (cx, score = 0.9) => [cx - 20, 120, cx + 20, 200, score, 0];

function configure(options = {}) {
  configureTracker(core, options);
}

function frame(time, boxes, expected) {
  const input = view();
  boxes.forEach((row, index) => input.set([...row, -1, -1], 8 * index));
  const count = core.update(time, boxes.length);
  if (typeof expected === "number") {
    assert.equal(count, expected);
    return;
  }
  assert.equal(count, expected.filter(([id]) => id > 0).length);
  const output = view();
  for (const [index, pair] of expected.entries()) {
    assert.deepEqual([...output.slice(index * 8 + 6, index * 8 + 8)], pair);
  }
}

function predictions() {
  return readPredictions(core);
}

// Default profile is native for_video at 416×416 / 10 fps: birth needs 0.60.
core.reset();
configure({ profile: "video", width: 416, height: 416, fps: 10, predictions: false });
frame(0, [box(10), box(200), box(300, 0.25)], [[1, 0], [2, 0], [0, 0]]);
frame(0.1, [box(201, 0.9), box(11)], [[2, 1], [1, 1]]);
frame(0.2, [box(12, 0.2), box(302, 0.01)], [[1, 1], [0, 0]]);
frame(0.25, [], []);
frame(0.8, [box(15, 0.2)], [[0, 0]]);
frame(0.9, [box(16)], [[1, 1]]);
assert.equal(core.update(1, 257), -1);
frame(1, [box(16, 0.8, 2.5)], -2);
frame(1, [box(16), box(200, NaN)], -2);
frame(1, [box(16, 0.8, -1)], [[1, 1]]);
frame(1, [], -2);
frame(2.6, [box(16)], [[3, 0]]);
core.reset();
frame(0, [box(16)], [[1, 0]]);
console.log("Covryn WASM passed association, gaps, expiry, rollback, and reset checks.");

// The legacy update ignores both scratch columns. RGB updates use column 6.
core.reset();
for (const bad of [-2, 1.5, 0x1000000, NaN]) {
  view().set([...box(10), bad, 0]);
  assert.equal(core.update_with_appearance(0, 1), -2);
}
for (const [i, colors] of [[0,[0,0xffffff]], [1,[0xffffff,0]]]) {
  colors.forEach((rgb,j) => view().set([...box(10+2*j), rgb, 0], j*8));
  assert.equal(core.update_with_appearance(i/10,2), 2);
  assert.deepEqual([view()[6],view()[14]], i===0?[1,2]:[2,1]);
}
view().set([...box(12),-1,0]);
assert.equal(core.update_with_appearance(.2,1),1);
console.log("RGB channel packing, rollback and optional matching passed.");

function runScene(frames, { predictions: wantPredictions = false } = {}) {
  configure({ profile: "video", width: 416, height: 416, fps: 10, predictions: wantPredictions });
  const assigned = [];
  const predicted = [];
  frames.forEach((boxes, n) => {
    const input = view();
    boxes.forEach((row, index) => input.set([...row, -1, -1], 8 * index));
    const count = core.update(n / 10, boxes.length);
    assert.ok(count >= 0);
    const output = view();
    assigned.push(boxes.map((_, i) => output[i * 8 + 6]));
    predicted.push(wantPredictions ? predictions() : []);
  });
  return { assigned, predicted };
}

function shortGaps() {
  return Array.from({ length: 36 }, (_, n) =>
    (n >= 8 && n < 11) || (n >= 18 && n < 26) ? [] : [carton(60 + 5 * n)]);
}

function crossing() {
  return Array.from({ length: 20 }, (_, n) => {
    const x = n < 10 ? 180 + 2 * n : 216 + 4 * (n - 10);
    return [carton(x), carton(416 - x)];
  });
}

const gaps = runScene(shortGaps(), { predictions: true });
assert.deepEqual(gaps.assigned[0], [1]);
assert.deepEqual(gaps.assigned[11], [1]);
assert.deepEqual(gaps.assigned[26], [1]);
for (const [frame, misses] of [[8, 1], [9, 2], [10, 3]]) {
  assert.equal(gaps.predicted[frame].length, 1);
  assert.equal(gaps.predicted[frame][0].track_id, 1);
  assert.equal(gaps.predicted[frame][0].predicted, true);
  assert.equal(gaps.predicted[frame][0].frames_since_seen, misses);
  assert.ok(gaps.predicted[frame][0].age_s > 0);
}
assert.equal(gaps.predicted[11].length, 0);
for (let frame = 18; frame < 26; frame++) {
  assert.equal(gaps.predicted[frame].length, 1);
  assert.equal(gaps.predicted[frame][0].track_id, 1);
  assert.equal(gaps.predicted[frame][0].frames_since_seen, frame - 17);
}
const gapsOff = runScene(shortGaps(), { predictions: false });
assert.deepEqual(gapsOff.assigned, gaps.assigned);
assert.equal(core.predictions_count(), 0);
console.log("3-frame and 8-frame gaps kept ID 1 with continuous predicted boxes.");

const crossed = runScene(crossing(), { predictions: true });
assert.deepEqual(crossed.assigned[9], [1, 2]);
assert.deepEqual(crossed.assigned[10], [2, 1]);
console.log("Crossing scene swapped IDs at frame 10, matching native for_video.");

// Parity fixture: default WASM IDs for a mixed-score sequence that native
// for_video(416, 416, 10) assigns as 1 then 1/2, with a coast through one miss.
configure({ profile: "video", width: 416, height: 416, fps: 10, predictions: true });
const parity = [
  [carton(40, 0.9), carton(200, 0.55)],
  [carton(45, 0.4), carton(205, 0.9)],
  [],
  [carton(55, 0.95), carton(215, 0.95)],
];
const parityIds = [];
parity.forEach((boxes, n) => {
  const input = view();
  boxes.forEach((row, index) => input.set([...row, -1, -1], 8 * index));
  core.update(n / 10, boxes.length);
  const output = view();
  parityIds.push(boxes.map((_, i) => output[i * 8 + 6]));
});
assert.deepEqual(parityIds, [[1, 0], [0, 2], [], [3, 4]]);
console.log("Default WASM associations matched the native for_video parity fixture.");

configure({ profile: "legacy", predictions: false });
frame(0, [box(10, 0.4)], [[1, 0]]);
configure({
  profile: "video", width: 416, height: 416, fps: 10,
  highConfidenceThreshold: 0.35, newTrackThreshold: 0.35,
});
frame(0, [box(10, 0.4)], [[1, 0]]);
const bad = new Float64Array(core.memory.buffer, core.config_ptr(), 16);
bad.fill(NaN);
bad[0] = 9;
assert.equal(core.configure(), -2);
assert.equal(core.set_predictions(2), -2);
console.log("Profile selection, threshold overrides, and config errors passed.");

const loaded = await loadTracker(wasm, {
  profile: "video", width: 416, height: 416, fps: 10, predictions: true,
});
let seen = [];
shortGaps().forEach((boxes, n) => {
  const rows = boxes.map(row => ({
    bbox: row.slice(0, 4), confidence: row[4], class_id: row[5],
  }));
  const result = loaded.update(n / 10, rows);
  if (n === 9) {
    assert.equal(result.predictions.length, 1);
    assert.equal(result.predictions[0].track_id, 1);
    seen = result.predictions;
  }
  if (n === 11) assert.equal(result.associations[0].track_id, 1);
});
assert.equal(seen[0].frames_since_seen, 2);
loaded.setPredictions(false);
assert.equal(loaded.core.predictions_enabled(), 0);
console.log("JS wrapper configured the video profile and returned predicted boxes.");
