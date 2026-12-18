// Smoke-test the exact browser ABI against the compiled Rust tracker.
// Usage: node test.mjs [path/to/covryn_web.wasm]
import { readFile } from "node:fs/promises";
import { strict as assert } from "node:assert";

const binary = process.argv[2] ??
  new URL("./target/wasm32-unknown-unknown/release/covryn_web.wasm", import.meta.url);
const { instance, module } = await WebAssembly.instantiate(await readFile(binary), {});
assert.deepEqual(WebAssembly.Module.imports(module), []);
const core = instance.exports;
const view = () => new Float64Array(core.memory.buffer, core.buffer_ptr(), 8 * 256);
const box = (x, score = 0.8, label = 2) => [x, 10, x + 25, 38, score, label];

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

core.reset();
frame(0, [box(10), box(200), box(300, 0.25)], [[1, 0], [2, 0], [0, 0]]);
frame(0.1, [box(201), box(11)], [[2, 1], [1, 1]]);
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
console.log('RGB channel packing, rollback and optional matching passed.');
