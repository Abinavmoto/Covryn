// Replays saved ID assignments. The carton artwork is an illustration.
const $=id=>document.getElementById(id);
const canvas=$('scene'), c=canvas.getContext('2d');
const blue='#2C66DD', deep='#1E52BB', ink='#242424', body='#556576', dark='#333D47';
const cloud='#EAF0FC', pale='#F4F8FF', surface='#FAFCFF', white='#FFFFFF';
const faint='#EAEFF5', steel='#7A8A9A', red='#E53935';
const clamp=(n,l,h)=>Math.min(h,Math.max(l,n));
function rect(x,y,w,h,color,r=0){
  c.fillStyle=color; c.beginPath(); c.roundRect(x,y,w,h,r); c.fill();
}
function line(a,b,x,y,color,w=2){
  c.beginPath(); c.moveTo(a,b); c.lineTo(x,y); c.lineWidth=w;c.strokeStyle=color;c.stroke();
}
function poly(pts,color){
  c.fillStyle=color;c.beginPath();pts.forEach(p=>c.lineTo(...p));c.closePath();c.fill();
}
function text(s,x,y,size,weight=700,color=ink,align='left'){
  c.font=weight+' '+size+'px Lato, sans-serif';c.textAlign=align;c.fillStyle=color;c.fillText(s,x,y);
}
function title(label,heading,note){
  rect(0,0,1600,900,surface);
  c.drawImage(lockup,68,39,238,55.35);
  text(label,1524,82,30,700,deep,'right');
  line(76,120,1524,120,faint,3);
  text(heading,73,209,67,900);
  text(note,76,271,38,500,body);
}
// A folded carton in the same cobalt palette as the paper.
function box(x,y,size,letter='',color=blue){
  c.save();c.translate(x,y);c.scale(size,size);
  poly([[-56,-35],[-33,-54],[57,-54],[34,-35]],steel);
  poly([[34,-35],[57,-54],[57,36],[34,55]],dark);
  rect(-56,-35,90,90,letter==='B'?body:blue);
  poly([[-20,-35],[3,-54],[23,-54],[0,-35]],surface);
  poly([[-20,-35],[0,-35],[0,-15],[-5,-19],[-10,-15],[-15,-19],[-20,-15]],cloud);
  if(letter)text(letter,-11,38,55,900,white,'center');
  else{
    rect(-45,15,58,29,surface);
    for(let i=0;i<12;i++)rect(-40+i*4,20,i%3?2:3,19,dark);
  }
  for(let i of [-1,1])for(let j of [-1,1]){
    line(67*i,65*j,67*i,44*j,color,4);line(69*i,65*j,46*i,65*j,color,4);
  }
  c.restore();
}
function conveyor(x,y,w,phase){
  rect(x,y,w,42,cloud,21);
  for(let i=x+24;i<x+w-14;i+=48){
    rect(i-16,y+5,32,32,white,16);
    rect(i-10,y+11,20,20,steel,10);
    line(i,y+21,i+Math.cos(phase)*7,y+21+Math.sin(phase)*7,surface,3);
  }
  line(x,y,x+w,y,steel,3);
}
function badge(x,y,s,color){
  rect(x-70,y-34,140,68,color,6);text(s,x,y+13,38,900,white,'center');
}
function intro(t){
  title('Rust + Python    /    Open source','Is it still the same box?',
        'A detector finds objects. Covryn follows them across frames by assigning IDs.');
  const y=534;
  conveyor(98,684,1404,t*3);
  box(310,y,1.75);box(1290,y,1.75);
  badge(310,351,'ID 1',blue);badge(1290,351,'ID ?',deep);
  for(let x=460;x<1150;x+=40)rect(x+(t*75)%40,y-3,21,6,blue);
  rect(630,343,340,339,cloud,5);
  rect(650,364,300,32,white);
  for(let i=0;i<7;i++){
    let x=650+i*42;poly([[x,396],[x+19,364],[x+39,364],[x+20,396]],blue);
  }
  text('Hidden',800,525,52,900,deep,'center');
  text('No detection',800,574,34,500,body,'center');
  text('Before',310,810,38,700,body,'center');
  text('After',1290,810,38,700,body,'center');
}
function lane(y,method,seq,f,p,cross){
  const row=seq[f], n=row.switches[method];
  const name=method==='covryn'?'Covryn':'Previous-frame IoU';
  text(name,76,y-20,42,900,method==='covryn'?deep:dark);
  text(n+(n===1?' ID change':' ID changes'),76,y+39,36,700,n?ink:deep);
  conveyor(462,y+76,1056,p*.65);
  if(!row.detections.length){
    let misses=1;
    while(f>=misses&&!seq[f-misses].detections.length)misses++;
    rect(717,y-49,545,88,pale,7);
    text('No detection   ×   '+misses,990,y+10,42,700,body,'center');
    return;
  }
  row.detections.forEach(d=>{
    const next=seq[f+1]?.detections.find(other=>other.gt===d.gt);
    // Never interpolate across a missing sample or an ID switch.
    const delta=next && next[method]===d[method]?clamp(p-f,0,1):0;
    const xValue=d.x+((next?.x??d.x)-d.x)*delta;
    const x=cross?990+(xValue-208)*7.2:550+(xValue-60)*5;
    const changed=d[method]!==seq[0].detections.find(old=>old.gt===d.gt)[method];
    const color=changed?red:blue;
    box(x,y,cross?.82:1,cross?d.gt:'',color);
    const drawLeft=cross?x<990:x>990;
    const label=x+(drawLeft?-1:1)*(cross?148:162);
    badge(label,y,'ID '+d[method],changed?dark:blue);
  });
}
function replay(key,p){
  const seq=trace.scenes[key],f=clamp(Math.floor(p),0,seq.length-1);
  const row=seq[f],cross=key==='crossing',long=key==='expired';
  let heading,note;
  if(cross){
    heading=f>=10?'Both trackers swapped IDs.':'What if two boxes cross?';
    note=f>=10?'A now has ID 2. B has ID 1. Every box was detected.':'Follow A and B. Neither tracker can see these letters.';
  }else if(long){
    heading=f>=24?'Both assigned a new ID.':'What if the gap lasts longer?';
    note='With 16 misses, the next sighting falls outside the 1.5-second recovery window.';
  }else{
    heading=f>=26?'Covryn kept ID 1.':'Can it keep the same ID?';
    note=f>=26?'The overlap tracker used three IDs for one box.':'One box disappears for 3 frames, then 8. Both methods get the same detections.';
  }
  title('Synthetic replay    /    10 fps',heading,note);
  lane(401,'iou',seq,f,p,cross);
  line(76,549,1524,549,faint,3);
  lane(652,'covryn',seq,f,p,cross);
  const unit=1452/seq.length;
  seq.forEach((fr,i)=>{
    const fill=fr.detections.length?blue:steel;
    rect(76+i*unit,806,unit-6,15,i<=f?fill:cloud,2);
    if(i===f)rect(76+i*unit,795,unit-6,37,dark,3);
  });
  text('Frame '+String(f).padStart(2,'0'),76,871,30,700,body);
  text(row.time_s.toFixed(1)+' s',1524,871,30,700,body,'right');
  text(cross?'Letters mark the original objects.':'Blue marks sightings. Grey marks missed detections.',800,871,28,500,body,'center');
}
function invite(){
  title('Browser demo    /    MIT','Try it with two cups.',
        'Move the cups past each other on your webcam. Does each cup keep its ID?');
  c.drawImage(cups,76,330,544,408);
  text('1. Start the webcam.',698,396,50,900);
  text('2. Wait for two steady IDs.',698,489,50,900);
  text('3. Cross the cups.',698,582,50,900);
  text('If an ID changes, export the detections.',698,655,36,500,body);
  text('abinavmoto.github.io/Covryn/',698,730,47,900,deep);
  line(76,777,1524,777,faint,3);
  text('“Hot Chocolate” by Richard King    /    CC BY 2.0    /    YOLOX-Nano detection overlay',76,823,28,500,body);
  text('flickr.com/photos/zombie/2224571280     •     creativecommons.org/licenses/by/2.0/',76,862,26,500,body);
}
const duration=30;
function movie(t){
  if(t<4)intro(t);
  else if(t<14.5)replay('short_gaps',clamp((t-4.35)/.235,0,35));
  else if(t<22.5)replay('crossing',clamp((t-14.95)/.29,0,19));
  else invite();
}
const descriptions={
  movie:['Follow the ID',$('report').textContent],
  short_gaps:['One object, three IDs','The overlap tracker loses the ID after each gap. Covryn reconnects the returning detection to ID 1 both times.'],
  expired:['The recovery limit','After 16 misses the next observation arrives 1.7 seconds after the last. Covryn retains a lost track for up to 1.5 seconds in this test. Both assign a new ID.'],
  crossing:['Two switches at frame 10','Both objects are detected. The same positions also fit two objects reversing direction. Both trackers swap the IDs when the objects pass.']
};
let requestId=0,playing=false,start,at=0,mode='movie';
function span(){return mode==='movie'?duration:trace.scenes[mode].length*.25}
function render(){
  if(mode==='movie')movie(at);else replay(mode,at*4);
  $('scrub').value=at/span()*1000;
  $('clock').textContent=at.toFixed(1)+' / '+span().toFixed(1)+' s';
  $('scrub').setAttribute('aria-valuetext',$('clock').textContent);
}
function frame(now){
  if(!playing)return;
  at=clamp((now-start)/1000,0,span());
  render();
  if(at>=span())pause();else requestId=requestAnimationFrame(frame);
}
function pause(){
  cancelAnimationFrame(requestId);playing=false;
  $('play').textContent=at>=span()?'Replay':'Play';
}
function play(){
  if(at>=span())at=0;
  start=performance.now()-at*1000;playing=true;
  $('play').textContent='Pause';requestId=requestAnimationFrame(frame);
}
$('play').onclick=()=>playing?pause():play();
$('scrub').oninput=e=>{at=Number(e.target.value)/1000*span();pause();render()};
const buttons=document.querySelectorAll('[data-mode]');
buttons.forEach(btn=>btn.onclick=()=>{
  if(!window.ready)return;
  mode=btn.dataset.mode;at=0;pause();
  buttons.forEach(b=>b.setAttribute('aria-pressed',String(b===btn)));
  $('topic').textContent=descriptions[mode][0];$('report').textContent=descriptions[mode][1];
  render();if(!matchMedia('(prefers-reduced-motion: reduce)').matches)play();
});
const lockup=new Image(), cups=new Image();
lockup.src=markArt;cups.src=photo;
Promise.all([lockup.decode(),cups.decode(),...[500,700,900].map(w=>document.fonts.load(w+' 36px Lato'))]).then(()=>{
  render();window.ready=true;$('play').disabled=false;
});
