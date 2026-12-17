const $ = id => document.getElementById(id);
const canvas = $('output'), ctx = canvas.getContext('2d');
const frame = document.createElement('canvas');
const incoming = document.createElement('canvas');
const capture = incoming.getContext('2d');
const trackerPromise = WebAssembly.instantiate(Uint8Array.from(atob(data.wasm), c => c.charCodeAt(0)))
  .then(({instance}) => instance.exports);
const models = new Map();
const palette = ['#42e8c3','#ffca60','#72baff','#ff9c89','#cea2ff','#fbec54'];
const percent = value => Math.round(value*100) + '%';
const fixed = x => x.toFixed(1);
let generation = 0, video, current, fileUrl, historyRows = [], latest;
const trusted = ['abinavmoto.github.io','localhost','127.0.0.1','[::1]'].includes(location.hostname)
  || location.protocol === 'file:';

function status(text, ready = false) {
  $('status').textContent = text;
  $('status').classList.toggle('ready', ready);
}
function message(text) {
  $('notice').textContent = text;
  $('notice').hidden = !text;
}
function closeMedia() {
  if (video) {
    video.pause();
    video.srcObject?.getTracks().forEach(t => t.stop());
    video.srcObject = null;
    video.removeAttribute('src');
    video.load();
    video = null;
  }
  if (fileUrl) URL.revokeObjectURL(fileUrl);
  fileUrl = null;
  $('stop').hidden = true;
  $('camera').hidden = false;
}
function stop(reason) {
  generation++;
  closeMedia();
  if (current?.camera) current = null;
  status(reason, true);
}

function render() {
  const limit = Number($('threshold').value) / 100;
  $('percent').textContent = percent(limit);
  if (!latest) return;
  const {detections, associations, frame_size:[w,h]} = latest;
  // Keep the prediction and its source image paired even if video advances.
  canvas.width = w;
  canvas.height = h;
  ctx.drawImage(frame,0,0);
  $('screen').style.setProperty('--aspect', w+'/'+h);
  const colors = new Map(), labels = [], list = document.createDocumentFragment();
  const scale = Math.max(w,h) / (window.innerWidth < 600 ? 665 : 1000);
  ctx.lineWidth = 2.7 * scale;
  ctx.font = 'bold ' + (16 * scale) + 'px Arial';
  const height = 23*scale;
  let total = 0, tracked = 0;
  detections.forEach((row,i) => {
    if (row.confidence < limit) return;
    total++;
    const name = data.classes[row.class_id], link = associations?.[i];
    if (!colors.has(name)) colors.set(name, palette[colors.size % palette.length]);
    const color = colors.get(name), score = percent(row.confidence);
    const [x,y,x2,y2] = row.bbox;
    const id = link?.track_id ? ' #' + link.track_id + (link.confirmed ? '' : '*') : '';
    if (id) tracked++;
    ctx.strokeStyle = color;
    ctx.strokeRect(x,y,x2-x,y2-y);
    const title = name + id + '  ' + score;
    const width = ctx.measureText(title).width + 12*scale;
    const left = Math.max(0, Math.min(w-width, x));
    const options = [y-height,y,y2-height,y2];
    const top = options.find(t => t >= 0 && t+height <= h && !labels.some(
      l => left < l[2] && left+width > l[0] && t < l[3] && t+height > l[1]));
    if (top !== undefined) {
      labels.push([left,top,left+width,top+height]);
      ctx.fillStyle = color;
      ctx.fillRect(left,top,width,height);
      ctx.fillStyle = '#101928';
      ctx.fillText(title,left+6*scale,top+17*scale);
    }
    const li = document.createElement('li');
    li.style.setProperty('--color',color);
    li.innerHTML = '<i></i><span></span><div class="meter"><div></div></div><small></small>';
    li.querySelector('span').textContent = name + id;
    li.querySelector('.meter div').style.width = score;
    li.querySelector('small').textContent = score;
    list.append(li);
  });
  $('count').textContent = total;
  $('ids').textContent = associations ? tracked + ' IDs · * tentative' : colors.size + ' classes';
  $('objects').replaceChildren(list);
  if (!total) $('objects').textContent = 'No visible boxes. Try lowering the threshold.';
}

async function run(source) {
  const token = ++generation;
  closeMedia();
  current = source;
  historyRows = [];
  latest = null;
  $('save').disabled = true;
  $('objects').replaceChildren();
  $('count').textContent = '0';
  $('ids').textContent = $('dimensions').textContent = '';
  $('source').textContent = source.name;
  $('credit').replaceChildren();
  $('timer').textContent = 'Loading…';
  ctx.clearRect(0,0,canvas.width,canvas.height);
  for (const [i,button] of Array.from($('samples').children).entries()) {
    button.setAttribute('aria-pressed', String(source === data.samples[i]));
  }
  if (source.index !== undefined) $('credit').append(credit(source));
  message('');
  const key = $('detector').value;
  status('Loading ' + data.models[key].name);
  const sessionId = crypto.randomUUID();
  try {
    const motion = source.camera || source.file?.type.startsWith('video/');
    const url = source.file ? (fileUrl = URL.createObjectURL(source.file)) : source.src;
    let image;
    if (!motion) {
      image = new Image();
      image.src = url;
      await image.decode();
      if (token !== generation) return;
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      ctx.drawImage(image,0,0);
    }
    if (!models.has(key)) models.set(key, loadDetector(key).catch(e => {models.delete(key); throw e;}));
    const [detector, tracker] = await Promise.all([models.get(key), trackerPromise]);
    if (token !== generation) return;
    tracker.reset();
    if (motion) {
      $('stop').hidden = false;
      $('camera').hidden = true;
      video = document.createElement('video');
      video.muted = video.playsInline = true;
      if (source.camera) {
        status('Waiting for camera permission');
        const stream = await navigator.mediaDevices.getUserMedia({video:true, audio:false});
        if (token !== generation) { stream.getTracks().forEach(t=>t.stop()); return; }
        video.srcObject = stream;
      } else video.src = url;
      await video.play();
      if (token !== generation) return;
    }
    const w = motion ? video.videoWidth : image.naturalWidth;
    const h = motion ? video.videoHeight : image.naturalHeight;
    if (!w || !h || w*h > 32000000) throw Error('Use a valid image or video under 32 megapixels.');
    $('dimensions').textContent = w+' × '+h;
    frame.width = incoming.width = w;
    frame.height = incoming.height = h;
    let previous = -1;
    while (token === generation) {
      if (motion && video.error) throw Error('Video decode failed. Try an MP4 file.');
      if (motion && video.ended) { stop('Video complete'); break; }
      const time = motion ? video.currentTime : 0;
      if (time > previous) {
        capture.drawImage(motion ? video : image, 0,0,w,h);
        const start = performance.now();
        const prep = preprocess(incoming, key === 'yolo');
        const outputs = await detector.run({[detector.inputNames[0]]:prep.tensor});
        if (token !== generation) return;
        const detections = decode(outputs,prep,key === 'yolo');
        const mid = performance.now();
        const associations = motion ? associate(tracker,detections,time,w,h) : undefined;
        const end = performance.now();
        frame.getContext('2d').drawImage(incoming, 0, 0);
        previous = time;
        latest = {schema_version:'covryn.detection-frame.v1',stream_id:'browser',session_id:sessionId,
          frame_id:historyRows.length,timestamp_s:time,frame_size:[w,h],detector:data.models[key].name,
          detections,associations};
        historyRows.push(JSON.stringify(latest));
        $('timer').textContent = fixed(mid-start)+' ms detect' + (motion ? ' · '+fixed(end-mid)+' ms track' : '');
        render();
        $('save').disabled = false;
        status(motion ? 'Tracking · frame '+historyRows.length : 'Detector ready',true);
        if (!motion) break;
        if (historyRows.length >= 600) {stop('600 frames · export ready');break;}
      }
      await new Promise(requestAnimationFrame);
    }
  } catch (error) {
    if (token !== generation) return;
    closeMedia();
    if (source.camera) current = null;
    status('Paused');
    $('timer').textContent = 'Unavailable';
    message(error.message || 'Could not open this source. Select another file or reload.');
  }
}

function credit(photo) {
  const link = document.createElement('a');
  link.href = photo.OriginalLandingURL;
  link.textContent = photo.Title + ' by ' + photo.Author;
  const license = document.createElement('a');
  license.href = photo.License;
  license.textContent = 'CC BY 2.0';
  const span = document.createElement('span');
  span.append(link, ' · ',license,' · detection overlay');
  return span;
}
data.samples.forEach((photo,index) => {
  photo.index = index;
  const button = document.createElement('button');
  const image = new Image();
  image.src = photo.src;
  image.alt = '';
  button.append(image,photo.name);
  button.onclick = () => run(photo);
  $('samples').append(button);
  const p = document.createElement('p');
  p.append(credit(photo));
  $('credits').append(p);
});
$('threshold').oninput = render;
$('detector').onchange = () => run(current || data.samples[0]);
$('open').onclick = () => $('file').click();
$('file').onchange = e => {
  const file = e.target.files[0];
  if (file) run({name:file.name,file});
  e.target.value = '';
};
$('camera').onclick = () => {
  if (!trusted) {
    message('Camera access is off on shared previews. For webcam testing, ');
    const link = document.createElement('a');
    link.href = 'https://github.com/Abinavmoto/Covryn/raw/refs/heads/gh-pages/index.html';
    link.textContent = 'download index.html';
    $('notice').append(link, ' and open it locally.');
    return;
  }
  run({name:'Webcam',camera:true});
};
$('stop').onclick = () => stop('Stopped');
window.addEventListener('pagehide', () => stop('Stopped'));
$('save').onclick = () => {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([historyRows.join('\n')+'\n'],{type:'application/x-ndjson'}));
  link.download = 'covryn-'+$('detector').value+'.jsonl';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
for (const row of data.metrics) {
  const tr = document.createElement('tr');
  for (const value of row) {
    const td = document.createElement('td');
    td.textContent = value;
    tr.append(td);
  }
  $('results').append(tr);
}
$('videoStats').textContent = data.video;
run(data.samples[0]);
