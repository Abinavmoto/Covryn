// Two fixed 416 px exports. Keep preprocessing and filtering aligned with Python.
const size = 416;
const ortBase = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
const modelBase = location.protocol === 'file:' || location.hostname === 'htmlpreview.github.io' ? 'https://raw.githubusercontent.com/Abinavmoto/Covryn/gh-pages/' : './';
const inputCanvas = document.createElement('canvas');
inputCanvas.width = inputCanvas.height = size;
const input = inputCanvas.getContext('2d', {willReadFrequently: true});
const runtime = new Promise((resolve, reject) => {
  const script = document.createElement('script');
  script.crossOrigin = 'anonymous';
  script.integrity = 'sha384-6hgW9I+eQKl5CrHLstudPd4L3E2eTYHm+qNKvf4pI+RZnfBJILOHAiaalHV+trgG';
  script.src = ortBase + 'ort.wasm.min.js';
  script.onerror = () => reject(Error('Cannot load ONNX Runtime Web. Check your connection.'));
  script.onload = () => {
    ort.env.wasm.wasmPaths = ortBase;
    ort.env.wasm.numThreads = 1;
    ort.env.logLevel = 'error';
    resolve();
  };
  document.head.appendChild(script);
});

async function loadDetector(key) {
  const config = data.models[key];
  const [response] = await Promise.all([fetch(config.url || modelBase + config.file), runtime]);
  if (!response.ok) throw Error('Model download failed (' + response.status + ').');
  const weights = await response.arrayBuffer();
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', weights));
  if (Array.from(digest, b => b.toString(16).padStart(2, '0')).join('') !== config.sha256) {
    throw Error('Unexpected detector checksum. Reload to retry.');
  }
  return ort.InferenceSession.create(new Uint8Array(weights), {executionProviders: ['wasm']});
}

function preprocess(frame, yolo) {
  const w = frame.width, h = frame.height;
  const rw = Math.max(1, Math.floor(size * w / Math.max(w, h)));
  const rh = Math.max(1, Math.floor(size * h / Math.max(w, h)));
  const left = yolo ? 0 : Math.floor((size - rw) / 2);
  const top = yolo ? 0 : Math.floor((size - rh) / 2);
  input.fillStyle = yolo ? '#727272' : '#000';
  input.fillRect(0, 0, size, size);
  input.drawImage(frame, left, top, rw, rh);
  const pixels = input.getImageData(0, 0, size, size).data;
  const n = size * size, tensor = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const k = 4 * i;
    tensor[i] = yolo ? pixels[k + 2] : (pixels[k] - 103.53) / 57.375;
    tensor[i + n] = yolo ? pixels[k + 1] : (pixels[k + 1] - 116.28) / 57.12;
    tensor[i + 2*n] = yolo ? pixels[k] : (pixels[k + 2] - 123.675) / 58.395;
  }
  return {tensor: new ort.Tensor('float32', tensor, [1, 3, size, size]), w, h, rw, rh, left, top};
}

function edge(raw, start) {
  let max = -Infinity, sum = 0, weighted = 0;
  for (let i = 0; i < 8; i++) max = Math.max(max, raw[start + i]);
  for (let i = 0; i < 8; i++) {
    const p = Math.exp(raw[start + i] - max);
    sum += p;
    weighted += i * p;
  }
  return weighted / sum;
}

function duplicate(a, b) {
  if (a.class_id !== b.class_id) return false;
  const [l,t,r,d] = a.bbox, [x,y,u,v] = b.bbox;
  const cross = Math.max(0, Math.min(r,u)-Math.max(l,x)) * Math.max(0, Math.min(d,v)-Math.max(t,y));
  return cross > .6 * ((r-l)*(d-t) + (u-x)*(v-y) - cross);
}

function decode(outputs, {w,h,rw,rh,left,top}, yolo) {
  const list = Object.values(outputs);
  const candidates = [];
  const X = n => Math.max(0, Math.min(w, (n-left) * w / rw));
  const Y = n => Math.max(0, Math.min(h, (n-top) * h / rh));
  let offset = 0;
  for (const step of [8,16,32]) {
    const side = size/step, count = side * side;
    const head = channels => list.find(t => t.dims[1] === count && t.dims[2] === channels).data;
    const scores = yolo ? list[0].data : head(80);
    const boxes = yolo ? scores : head(32);
    for (let i = 0; i < count; i++) {
      const k = yolo ? (offset + i) * 85 : i * 32;
      const j = yolo ? k + 5 : i * 80;
      if (yolo && scores[k + 4] < .1) continue;
      let label = 0;
      for (let c = 1; c < 80; c++) if (scores[j+c] > scores[j+label]) label = c;
      const score = scores[j+label] * (yolo ? scores[k+4] : 1);
      if (score < .1) continue;
      const x = (i % side) * step, y = Math.floor(i / side) * step;
      let l,t,r,b;
      if (yolo) {
        const cx = x + step * boxes[k], cy = y + step * boxes[k+1];
        const dx = Math.exp(boxes[k+2])*step/2, dy = Math.exp(boxes[k+3])*step/2;
        l=X(cx-dx); t=Y(cy-dy); r=X(cx+dx); b=Y(cy+dy);
      } else {
        const mid = (step-1)/2;
        l=X(x+mid-edge(boxes,k)*step); t=Y(y+mid-edge(boxes,k+8)*step);
        r=X(x+mid+edge(boxes,k+16)*step); b=Y(y+mid+edge(boxes,k+24)*step);
      }
      if (r>l && b>t) candidates.push({class_id:label, confidence:score, bbox:[l,t,r,b]});
    }
    offset += count;
  }
  const keep = [];
  for (const item of candidates.sort((a,b) => b.confidence - a.confidence)) {
    if (!keep.some(other => duplicate(other, item))) keep.push(item);
    if (keep.length === 256) break;
  }
  return keep;
}

function associate(tracker, rows, time, w, h) {
  const scale = size / Math.max(w,h);
  const view = () => new Float64Array(tracker.memory.buffer, tracker.buffer_ptr(), rows.length * 8);
  const inputs = view();
  rows.forEach((row,i) => inputs.set([...row.bbox.map(x => x*scale),row.confidence,row.class_id,0,0],8*i));
  if (tracker.update(time, rows.length) < 0) throw Error('Tracker rejected this frame. Restart the stream.');
  const out = view();
  return rows.map((_,i) => ({detection_index:i, track_id:out[i*8+6] || null, confirmed:Boolean(out[i*8+7])}));
}
