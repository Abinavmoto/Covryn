// Wait for a presented frame, not just a tick of the playback clock.
// Only one request can be pending. Inference remains serial and can skip frames.
function frameReader(player) {
  const native = typeof player.requestVideoFrameCallback === 'function';
  if (!native && typeof player.getVideoPlaybackQuality !== 'function') {
    throw Error('This browser cannot identify video frames. Try an updated browser or the Python connector.');
  }
  let lastTime = -1, lastCount = 0, cancelled = false, wake;
  function next() {
    if (cancelled || player.ended || player.error) return Promise.resolve(null);
    return new Promise(resolve => {
      let id;
      function finish(time) {
        if (native) player.cancelVideoFrameCallback(id);
        else cancelAnimationFrame(id);
        player.removeEventListener('ended', onEnded);
        player.removeEventListener('error', end);
        wake = undefined;
        resolve(time);
      }
      const end = () => finish(null);
      function onEnded() {
        // A single-frame file can end before its first compositor callback.
        // Its only decoded frame is still available at the start of the clip.
        if (lastTime < 0 && player.readyState >= 2 &&
            player.getVideoPlaybackQuality?.().totalVideoFrames === 1) {
          finish(player.seekable?.length ? player.seekable.start(0) : 0);
        } else end();
      }
      function request() {
        id = native ? player.requestVideoFrameCallback(presented) : requestAnimationFrame(poll);
      }
      function presented(_, metadata) {
        const time = metadata.mediaTime;
        if (Number.isFinite(time) && time > lastTime) {
          lastTime = time;
          finish(time);
        } else request();
      }
      function poll() {
        // Older browsers can signal progress via the displayed-frame count.
        const quality = player.getVideoPlaybackQuality();
        const count = quality.totalVideoFrames - quality.droppedVideoFrames;
        if (count > lastCount && player.readyState >= 2) {
          lastCount = count;
          presented(0, {mediaTime: player.currentTime});
        } else request();
      }
      wake = end;
      player.addEventListener('ended', onEnded);
      player.addEventListener('error', end);
      request();
    });
  }
  return {next, cancel() {cancelled = true; wake?.();}};
}
