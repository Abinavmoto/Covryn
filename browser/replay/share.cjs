// Optional. Install @napi-rs/canvas (tested with 0.1.100) and FFmpeg, then run
// node browser/replay/share.cjs. No network access or model weights needed.
const {execFileSync} = require('node:child_process');
const {readFileSync, writeFileSync} = require('node:fs');
const {resolve} = require('node:path');
const {runInNewContext} = require('node:vm');
const {createCanvas, GlobalFonts, loadImage} = require('@napi-rs/canvas');
const trace = require('./traces.json');

async function share() {
  // Reuse the original replay's canvas drawing helpers without its browser controls.
  const canvas = createCanvas(1200, 630);
  const viewer = readFileSync(resolve(__dirname, 'viewer.js'), 'utf8');
  const helpers = viewer.split('function intro(')[0];
  const {box, conveyor, rect, text, line, poly, c, surface, blue, body, faint, dark, white} =
    runInNewContext(helpers + '\n({box, conveyor, rect, text, line, poly, c, surface, blue, body, faint, dark, white})',
                    {document: {getElementById: () => canvas}});
  for (const weight of [700, 900]) {
    const path = resolve(__dirname, 'fonts', 'Lato-' + weight + '.woff2');
    if (!GlobalFonts.registerFromPath(path, 'Lato')) throw Error('Missing font ' + path);
  }
  const lockup = await loadImage(resolve(__dirname, '../identity/covryn-lockup-light.svg'));
  const frames = trace.scenes.short_gaps;
  const runs = [[0, 7], [11, 17], [26, 35]];
  const gaps = runs.slice(1).map(([start], i) => start - runs[i][1] - 1);
  const unchanged = frames.every(({frame, detections}) => {
    const visible = runs.some(([first, last]) => frame >= first && frame <= last);
    return visible ? detections.length === 1 && detections[0].covryn === 1 : !detections.length;
  });
  if (!unchanged || frames.length !== 36 || trace.fps !== 10) {
    throw Error('Short-gap trace changed. Review the card and film before sharing.');
  }
  rect(0, 0, 1200, 630, surface);
  c.drawImage(lockup, 60, 40, 236, 55);
  text('Synthetic replay   /   ' + trace.fps + ' fps', 1136, 79, 28, 700, body, 'right');
  line(64, 119, 1136, 119, faint, 3);
  text('One box. Two gaps. ', 60, 206, 82, 900);
  text('Same ID.', 60 + c.measureText('One box. Two gaps. ').width, 206, 82, 900, blue);
  conveyor(61, 488, 1078, .8);
  runs.forEach(([first, last], i) => {
    const x = 158 + 442 * i;
    box(x, 389, 1.25);
    rect(x - 56, 240, 112, 51, blue, 6);
    text('ID ' + frames[first].detections[0].covryn, x, 276, 32, 900, white, 'center');
    text('Frames ' + first + '–' + last, x, 578, 29, 700, body, 'center');
  });
  gaps.forEach((gap, i) => {
    const x = 379 + 442 * i;
    text(gap + ' missed frames', x, 370, 29, 700, dark, 'center');
    c.setLineDash([11, 8]);
    line(x - 110, 404, x + 108, 404, blue, 4);
    c.setLineDash([]);
    poly([[x + 115,404],[x + 96,394],[x + 96,414]], blue);
  });
  writeFileSync(resolve(__dirname, '../identity/social-preview.png'), canvas.toBuffer('image/png'));

  // The short-gap segment starts at 4.0s. Stop before the next experiment at 14.5s.
  execFileSync('ffmpeg', [
    '-loglevel', 'error', '-y', '-ss', '4', '-t', '10.4', '-i',
    resolve(__dirname, '../paper/Covryn-Tracking.mp4'), '-an', '-filter_complex',
    'fps=10,scale=800:-1:flags=lanczos,split[a][b];' +
    '[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=none:diff_mode=rectangle',
    '-loop', '0', resolve(__dirname, 'conveyor.gif')
  ], {stdio: 'inherit'});
}
share().catch(error => { console.error(error); process.exitCode = 1; });
