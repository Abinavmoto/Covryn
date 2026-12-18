// Mirror examples/connectors/appearance.py on the decoded, unannotated pixels.
function sampleColors({data, width, height}, rows) {
  const strong = rows.filter(row => row.confidence >= 0.35);
  function median(values) {
    values.sort((a,b) => a-b);
    const n = values.length;
    return Math.floor((values[(n-1)>>1] + values[n>>1]) / 2);
  }
  for (const row of rows) {
    row.appearance_rgb = null;
    const [x1,y1,x2,y2] = row.bbox;
    const left = Math.max(0,x1), top = Math.max(0,y1);
    const right = Math.min(width,x2), bottom = Math.min(height,y2);
    if (right-left < 10 || bottom-top < 10) continue;
    const occluders = strong.filter(other => {
      const [l,t,r,b] = other.bbox;
      return row !== other && l < right && r > left && t < bottom && b > top;
    });
    const red = [], green = [], blue = [];
    for (let i=1; i<=9; i++) {
      const y = Math.floor(top + (bottom-top)*i/10);
      for (let j=1; j<=9; j++) {
        const x = Math.floor(left + (right-left)*j/10);
        if (occluders.some(({bbox:[l,t,r,b]}) => x >= l && x < r && y >= t && y < b)) continue;
        const offset = (y*width+x)*4;
        red.push(data[offset]);
        green.push(data[offset+1]);
        blue.push(data[offset+2]);
      }
    }
    if (red.length >= 9) row.appearance_rgb = [median(red),median(green),median(blue)];
  }
}

function associate(tracker, rows, time, w, h) {
  const scale = 416 / Math.max(w,h);
  const view = () => new Float64Array(tracker.memory.buffer, tracker.buffer_ptr(), rows.length * 8);
  const inputs = view();
  let color = false;
  rows.forEach((row,i) => {
    const rgb = row.appearance_rgb;
    const packed = rgb ? (rgb[0]<<16) | (rgb[1]<<8) | rgb[2] : -1;
    if (rgb) color = true;
    inputs.set([...row.bbox.map(x => x*scale),row.confidence,row.class_id,packed,0],8*i);
  });
  const update = color ? tracker.update_with_appearance : tracker.update;
  if (update(time, rows.length) < 0) throw Error('Tracker rejected this frame. Restart the stream.');
  const out = view();
  return rows.map((_,i) => ({detection_index:i, track_id:out[i*8+6] || null, confirmed:Boolean(out[i*8+7])}));
}
