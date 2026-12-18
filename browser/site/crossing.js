const el = id => document.getElementById(id);
const explanation = {
  crossing:['Stable color keeps A on track 1.', 'The two objects cross between samples. Motion favors the closest side. Color favors the object that continued across.'],
  reversal:['Both trackers follow the turn.', 'The objects reverse direction. The boxes have the same positions as in Crossing, but the colors stay on their original sides.'],
  same_color:['Identical colors leave the ambiguity in place.', 'Both objects are cobalt. Color adds no information, so both methods exchange IDs.'],
  missing:['Without samples, both use motion.', 'Here we deliberately hide the samples. Small or obscured boxes can also leave too few visible pixels.'],
  changed_color:['Color can make the wrong match.', 'The objects turn back as their colors swap. The tracker receives exactly the same boxes and color samples as in Crossing. Motion alone gets this case right.']
};
const surface = document.createElement('canvas');
surface.width = surface.height = 416;
const ctx = surface.getContext('2d', {willReadFrequently:true});

// Only unlabelled detector rows and the optional pixel samples reach WASM.
function measure(core, scene, color) {
  core.reset();
  let switches = 0, previous;
  return inputScenes[scene].map((items, frame) => {
    ctx.fillStyle = '#EAEDF5';
    ctx.fillRect(0,0,416,416);
    for (const {bbox:[x,y,r,b],rgb} of items) {
      ctx.fillStyle = 'rgb('+rgb.join(',')+')';
      ctx.fillRect(x,y,r-x,b-y);
    }
    const ordered = items.slice().sort((a,b) => a.x-b.x);
    const rows = ordered.map(({bbox}) => ({bbox,class_id:0,confidence:0.9}));
    if (color && scene !== 'missing') sampleColors(ctx.getImageData(0,0,416,416),rows);
    const links = associate(core,rows,frame/10,416,416);
    const ids = items.map(item => links[ordered.indexOf(item)].track_id);
    if (previous) switches += ids.filter((id,i) => id !== previous[i]).length;
    previous = ids;
    return {ids, switches, items, positions: [1,2].map(id => items[ids.indexOf(id)].x)};
  });
}

let runs, timer, core;
function stop() {
  clearInterval(timer);
  timer = null;
  el('play').textContent = 'Play';
}
function plot(canvas, frames, frame) {
  const w = canvas.clientWidth, total = canvas.clientHeight;
  const band = total > 200 ? 106 : 74;
  const h = total-band;
  const scale = window.devicePixelRatio || 1;
  canvas.width = w*scale;
  canvas.height = total*scale;
  const c = canvas.getContext('2d');
  c.scale(scale,scale);
  const x = i => 40 + (w-78)*i/19;
  const y = p => 14 + (h-54)*(252-p)/88;
  function line(a,b,d,e,color,thickness=1) {
    c.strokeStyle=color; c.lineWidth=thickness;
    c.beginPath();c.moveTo(a,b);c.lineTo(d,e);c.stroke();
  }
  // Zoom in on the same two rectangles. Labels are overlays only.
  const {items,ids} = frames[frame];
  const zoom = Math.min((w-128)/130,(band-24)/80);
  const middle = (band-8)/2;
  c.fillStyle='#F0F5FA';c.fillRect(0,0,w,band-8);
  for (let i=8;i<w;i+=16) {
    for (let j=8;j<band-8;j+=16) {
      c.fillStyle='#D3D3D3';c.fillRect(i,j,1,1);
    }
  }
  for (const [i,item] of items.entries()) {
    const cx = w/2 + (item.x-208)*zoom;
    const side = item.x<208?-1:1;
    const edge = cx + side*20*zoom;
    const left = cx-20*zoom, top = middle-40*zoom;
    c.fillStyle = 'rgb('+item.rgb.join(',')+')';
    c.fillRect(left,top,40*zoom,80*zoom);
    c.strokeStyle='#333D47';c.lineWidth=1;
    c.strokeRect(left,top,40*zoom,80*zoom);
    line(edge,middle,edge+side*12,middle,'#556576');
    c.fillStyle='#333D47';
    c.font='700 15px Lato';
    c.textAlign=side<0?'right':'left';
    c.fillText((i?'B':'A')+'  #'+ids[i],edge+side*16,middle+5);
  }
  c.translate(0,band);
  c.font = '500 12px Lato';
  c.fillStyle = '#F4F8FF';
  c.fillRect(x(9.5),0,x(10.5)-x(9.5),h-30);
  c.fillStyle = '#556576';
  c.textAlign = 'right';
  for (const [p,tag] of [[252,'Right'], [208,'Center'], [164,'Left']]) {
    line(40,y(p),w-34,y(p),'#EAEFF5');
    c.fillText(tag,36,y(p)+4);
  }
  c.textAlign = 'center';
  for (const i of [0,5,10,15,19]) c.fillText(i===0?'Frame 0':String(i),x(i),h-6);
  const colors = ['#2C66DD','#556576'];
  for (const id of [0,1]) {
    c.strokeStyle = colors[id];
    c.lineWidth = 3;
    c.setLineDash(id?[6,4]:[]);
    c.beginPath();
    frames.slice(0,frame+1).forEach((f,i) => c.lineTo(x(i),y(f.positions[id])));
    c.stroke();
    c.setLineDash([]);
  }
  line(x(frame),0,x(frame),h-30,'#7A8A9A');
  const gap = Math.abs(y(items[0].x)-y(items[1].x));
  for (const [i,item] of items.entries()) {
    const px = x(frame), py = y(item.x);
    const dy = (item.x>208?-1:1)*Math.max(0,(30-gap)/2);
    c.fillStyle = 'rgb('+item.rgb.join(',')+')';
    c.strokeStyle = '#333D47'; c.lineWidth=1;
    c.beginPath(); c.arc(px,py,Math.min(6,gap/2-1),0,2*Math.PI);c.fill();c.stroke();
    c.font='700 15px Lato';c.fillStyle='#333D47';
    c.fillText(i?'B':'A',px+17,py+5+dy);
  }
}
function draw() {
  if (!runs) return;
  const frame = Number(el('scrub').value);
  el('position').textContent = 'Frame '+frame+' / 19';
  el('scrub').setAttribute('aria-valuetext',el('position').textContent);
  for (const [i,id] of ['motion','color'].entries()) {
    const frames = runs[i], {switches,ids} = frames[frame];
    plot(el(id),frames,frame);
    const output = el('count-'+id[0]);
    output.dataset.error = String(switches>0);
    output.textContent = switches+' ID switches';
    el('read-'+id[0]).replaceChildren(...ids.map((track,k)=>{
      const span = document.createElement('span');
      span.textContent = (k?'B':'A')+' → Track '+track;
      return span;
    }));
  }
}
function select(scene) {
  stop();
  document.querySelectorAll('[data-scene]').forEach(btn => btn.setAttribute('aria-pressed',btn.dataset.scene===scene));
  runs = [measure(core,scene,false),measure(core,scene,true)];
  el('scrub').value = 19;
  [el('finding').textContent,el('detail').textContent] = explanation[scene];
  draw();
}
el('scrub').oninput = () => {stop();draw();};
el('jump').onclick = () => {stop();el('scrub').value=10;draw();};
el('play').onclick = () => {
  if (timer) return stop();
  const scrub = el('scrub');
  if (+scrub.value===19) scrub.value=0;
  draw();
  el('play').textContent = 'Pause';
  timer = setInterval(() => {
    scrub.stepUp();
    draw();
    if (+scrub.value===19) stop();
  },250);
};
window.addEventListener('resize',draw);
document.fonts.ready.then(draw);
WebAssembly.instantiate(Uint8Array.from(atob(wasm),c=>c.charCodeAt(0))).then(({instance})=>{
  core = instance.exports;
  select('crossing');
  for (const button of document.querySelectorAll('[data-scene]')) button.onclick=()=>select(button.dataset.scene);
  el('play').disabled=el('jump').disabled=el('scrub').disabled=false;
  el('status').textContent='Synthetic · 20 frames · 10 fps';
  el('status').classList.add('ready');
}).catch(() => {el('status').textContent='Unable to run WebAssembly. Reload in a supported browser.';});
