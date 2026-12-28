// Time the compiled WASM tracker. Usage: node bench.mjs [path/to/covryn_web.wasm]
import { readFile } from "node:fs/promises";
import { performance } from "node:perf_hooks";

const binary = process.argv[2] ??
  new URL("./target/wasm32-unknown-unknown/release/covryn_web.wasm", import.meta.url);
const wasm = await readFile(binary);
const { instance } = await WebAssembly.instantiate(wasm, {});
const core = instance.exports;

function configure(predictions) {
  const row = new Float64Array(core.memory.buffer, core.config_ptr(), 16);
  row.fill(NaN);
  row[0] = 0;
  row[1] = 416;
  row[2] = 416;
  row[3] = 10;
  row[13] = predictions ? 1 : 0;
  if (core.configure() < 0) throw Error("configure failed");
}

function fill(boxes, frame) {
  const view = new Float64Array(core.memory.buffer, core.buffer_ptr(), 8 * boxes);
  const hidden = frame % 12 >= 8 && frame % 12 <= 10;
  const count = hidden ? 0 : boxes;
  for (let i = 0; i < count; i++) {
    const x = 16 + i * 12 + (frame % 5);
    view.set([x, 40, x + 24, 88, 0.9, 0, -1, -1], 8 * i);
  }
  return count;
}

function run(frames, boxes, predictions) {
  configure(predictions);
  const times = [];
  for (let frame = 0; frame < frames; frame++) {
    const count = fill(boxes, frame);
    const t0 = performance.now();
    const assigned = core.update(frame / 10, count);
    times.push(performance.now() - t0);
    if (assigned < 0) throw Error("update failed");
  }
  times.sort((a, b) => a - b);
  const pct = p => times[Math.min(times.length - 1, Math.round(p * (times.length - 1)))];
  return { p50_ms: pct(0.5), p95_ms: pct(0.95), mean_ms: times.reduce((a, b) => a + b, 0) / times.length };
}

for (const predictions of [false, true]) {
  for (const boxes of [1, 8, 32]) run(200, boxes, predictions);
}

const summary = [];
for (const predictions of [false, true]) {
  for (const boxes of [1, 8, 32]) {
    const reps = Array.from({ length: 7 }, () => run(500, boxes, predictions));
    const pick = key => reps.map(row => row[key]).sort((a, b) => a - b)[3];
    summary.push({
      boxes,
      predictions,
      frames: 500,
      repetitions: 7,
      median_p50_ms: pick("p50_ms"),
      median_p95_ms: pick("p95_ms"),
      median_mean_ms: pick("mean_ms"),
    });
  }
}

console.log(JSON.stringify({
  wasm_bytes: wasm.byteLength,
  node: process.version,
  profile: "video 416x416 10 fps",
  includes: "configure excluded; each sample is one update() call with boxes already written",
  summary,
}, null, 2));
