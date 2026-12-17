// Exercise the exact frame reader embedded by browser/build.py. No decoder required.
import { strict as assert } from 'node:assert';
import { readFile } from 'node:fs/promises';
import { runInNewContext } from 'node:vm';

const source = await readFile(new URL('./site/frames.js', import.meta.url), 'utf8');
const callbacks = new Map();
let id = 0;
function request(fn) { callbacks.set(++id, fn); return id; }
function cancel(key) { callbacks.delete(key); }
function present(mediaTime) {
  assert.equal(callbacks.size, 1);
  const [key, fn] = callbacks.entries().next().value;
  callbacks.delete(key);
  fn(0, {mediaTime});
}
const frameReader = runInNewContext(source + '\nframeReader', {
  requestAnimationFrame: request, cancelAnimationFrame: cancel,
});

const player = Object.assign(new EventTarget(), {
  requestVideoFrameCallback: request, cancelVideoFrameCallback: cancel,
  currentTime: 0.05, ended: false, readyState: 4,
});
const first = frameReader(player);
const initial = first.next();
present(0);
assert.equal(await initial, 0);
const fresh = first.next();
player.currentTime = 0.2;
present(0);                  // The same image cannot confirm a track.
present(0.5);
assert.equal(await fresh, 0.5);

const waiting = first.next();
player.ended = true;
player.dispatchEvent(new Event('ended'));
assert.equal(await waiting, null);
assert.equal(await first.next(), null);
assert.equal(callbacks.size, 0);

player.ended = false;
const one = frameReader(player);
player.getVideoPlaybackQuality = () => ({totalVideoFrames: 1});
const only = one.next();
player.ended = true;
player.dispatchEvent(new Event('ended'));
assert.equal(await only, 0);
assert.equal(await one.next(), null);
assert.equal(callbacks.size, 0);

player.ended = false;
const nextSource = frameReader(player);
const pending = nextSource.next();
nextSource.cancel();
assert.equal(await pending, null);
assert.equal(callbacks.size, 0);
const broken = frameReader(player);
const err = broken.next();
player.dispatchEvent(new Event('error'));
assert.equal(await err, null);
assert.equal(callbacks.size, 0);

// On legacy players, display count must increase before sampling currentTime.
delete player.requestVideoFrameCallback;
const quality = {totalVideoFrames: 1, droppedVideoFrames: 0};
player.getVideoPlaybackQuality = () => quality;
const legacy = frameReader(player);
const start = legacy.next();
present();
assert.equal(await start, 0.2);
const afterDrop = legacy.next();
player.currentTime = 0.3;
present();
quality.totalVideoFrames++;
quality.droppedVideoFrames++;
present();
quality.totalVideoFrames++;
player.currentTime = 0.6;
present();
assert.equal(await afterDrop, 0.6);
assert.equal(callbacks.size, 0);
console.log('Frame reader passed presentation time, duplicate, EOF, cancellation, error and legacy checks.');
