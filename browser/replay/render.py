"""Optional video export. Requires Playwright Chromium, NumPy and FFmpeg with libx264."""
from pathlib import Path
import base64
import argparse
import os
import subprocess
import tempfile
import wave

import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2] / 'dist' / 'site'
FPS = 30
SECONDS = 30


def score(path):
    """Generate a quiet original instrumental and sync the two identity cues."""
    rate = 48000
    snd = np.zeros(rate * SECONDS, dtype=np.float64)
    rng = np.random.default_rng(5)

    def tone(t, hz, level, length=0.4, decay=4.2, color=0.10):
        i = round(t*rate)
        x = np.arange(max(0,min(round(length*rate),len(snd)-i)))/rate
        phase = x*hz*np.pi*2
        envelope = (1-np.exp(-x*160))*np.exp(-x*decay/length)*np.minimum(1,(length-x)*50)
        snd[i:i+len(x)] += level * envelope * (np.sin(phase)+color*np.sin(2*phase)+.05*np.sin(3*phase))

    def tick(t, level):
        i = round(t*rate)
        n = min(4200,len(snd)-i)
        if n <= 0: return
        x = np.arange(n)/rate
        noise=np.convolve(rng.normal(size=n),np.ones(9)/9,mode='same')
        snd[i:i+n] += level*(noise+.4*np.sin(x*2*np.pi*1030))*np.exp(-x*100)*np.minimum(1,x*2500)

    for j in range(60):
        t=j*.5
        root=[146.83,110,130.81,98,146.83,110,130.81,98,146.83,110,130.81,98,146.83][(j//4)%13]
        tone(t,root,.11 if j%4==0 else .058,.70)
        if j%4==0:
            tone(t,root*1.5,.055,1.8,3)
            tone(t,root*3,.038,1.5,3)
            tone(t,root*.5,.145,1.05)
        if j%8 in (0,3,5):
            tone(t+.02,root*[2,3,4][[0,3,5].index(j%8)],.067,.67,3.8)
        if t<28.5: tick(t+.25,.035)
    for i in range(36):
        if i not in (8,9,10,18,19,20,21,22,23,24,25): tick(4.35+.235*i,.055)
    for t in (0.05, 4.35+.235*11, 4.35+.235*26,22.5):
        tone(t,587.33,.15,.78);tone(t+.11,880,.12,.65)
    for t in [14.5,17.85]:
        tone(t,392,.15,.68);tone(t+.15,293.66,.17,.74)
    for i,hz in enumerate((440,587.33,659.25,880)):
        tone(27+i*.25,hz,.112,1.3,3.2)
    snd[-rate:] *= np.linspace(1,0,rate)
    with wave.open(str(path),'wb') as out:
        out.setparams((1,2,rate,0,'NONE','not compressed'))
        out.writeframes((snd*24000/max(abs(snd))).astype('<i2').tobytes())


def capture(page, t):
    payload = page.evaluate("""t=>{movie(t);return document.getElementById('scene').toDataURL('image/jpeg',.96).split(',')[1]}""",t)
    return base64.b64decode(payload)


def export(page, path):
    with tempfile.TemporaryDirectory() as tmp:
        audio = Path(tmp) / 'score.wav'
        score(audio)
        options = ['ffmpeg','-loglevel','error','-y','-r',str(FPS),'-f','image2pipe','-vcodec','mjpeg',
                   '-i','pipe:0','-i',str(audio),'-vf','scale=in_range=full:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709,format=yuv420p',
                   '-color_range','tv','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
                   '-c:v','libx264','-pix_fmt','yuv420p','-crf','19',
                   '-preset','fast','-threads','4','-g','60','-c:a','aac','-b:a','96k','-ar','48000',
                   '-ac','2','-movflags','+faststart','-metadata','title=Covryn | The missing box test',str(path)]
        video = subprocess.Popen(options,stdin=subprocess.PIPE)
        key, jpeg = None, None
        for index in range(SECONDS*FPS):
            t = index/FPS
            state = min(t,12.6) if t<14.5 else min(t,20.6) if t<22.5 else 22.5
            if state != key:
                jpeg = capture(page,t)
                key = state
            video.stdin.write(jpeg)
        video.stdin.close()
        if video.wait()!=0: raise RuntimeError('Video encoder failed')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--input', type=Path, default=ROOT/'replay.html',
                        help='Path to the built interactive replay')
    parser.add_argument('--output', type=Path,default=ROOT/'Covryn-Tracking.mp4')
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH'))
        page = browser.new_page(viewport={'width':1280,'height':820})
        page.on('pageerror',lambda error:print(error,flush=True))
        page.goto(args.input.resolve().as_uri())
        page.wait_for_function('window.ready === true',timeout=15000)
        if args.check:
            args.output.mkdir(exist_ok=True,parents=True)
            (args.output/'poster.jpg').write_bytes(capture(page,0))
            for i,t in enumerate([0,4.5,6.5,8.5,12.9,15.1,17.75,17.95,21.3,24]):
                (args.output/('sample%d.jpg'%i)).write_bytes(capture(page,t))
            page.reload()
            page.wait_for_function('window.ready === true')
            page.screenshot(path=str(args.output/'desktop.png'))
            page.set_viewport_size({'width':390,'height':844})
            page.click('[data-mode=expired]')
            page.click('#play')
            page.locator('#scrub').fill('800')
            page.screenshot(path=str(args.output/'mobile.png'),full_page=True)
            print(page.inner_text('#clock'),page.evaluate('document.documentElement.scrollWidth'))
        else:
            export(page,args.output)
        browser.close()


if __name__ == '__main__':
    main()
