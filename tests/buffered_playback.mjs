import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
const source=await readFile(new URL('../cellab_ui/comparison_player.js',import.meta.url),'utf8');
const mockGrid='function drawCellGrid(canvas,codes){canvas.rendered=[...codes];}\n';
const {default:render}=await import(`data:text/javascript;base64,${Buffer.from(mockGrid+source).toString('base64')}`);
let now=0,id=0; const frames=new Map();
globalThis.performance={now:()=>now};
globalThis.requestAnimationFrame=callback=>{frames.set(++id,callback);return id;};
globalThis.cancelAnimationFrame=handle=>frames.delete(handle);
globalThis.document={activeElement:null};
const element=value=>({value,style:{},setAttribute(name,val){this[name]=val;}});
const navElements=Object.fromEntries(['prev','next','play','range','number','progress'].map(name=>[`.nav-${name}`,element('')]));
const rates=[1,6,24].map(value=>element(String(value)));
const nav={querySelector:s=>navElements[s],querySelectorAll:()=>rates};
const elements=Object.fromEntries(['player-title','player-status','player-export',
    'grid-exact','grid-cnn','grid-bayes','grid-error-cnn','grid-error-bayes','score-cnn','score-bayes',
    'detail-cnn','detail-bayes'].map(name=>[`.${name}`,element('')]));
const root={querySelector:s=>s==='.trajectory-navigation'?nav:elements[s]};
const parentElement={querySelector:()=>root};
const packet=(start,count)=>{
    const bytes=Buffer.from(Array.from({length:count*2},(_,i)=>(start+Math.floor(i/2))%2));
    return {start,count,frames:{exact:bytes.toString('base64'),cnn:bytes.toString('base64'),bayes:bytes.toString('base64')},rows:[]};
};
const data={frame:200,maximum:200,rate:24,playing:false,ack:0,width:2,height:1,cell_width:1,
            colors:['#000000','#FFFFFF'],states:['A','B'],base_generation:0,has_bayes:true,
            windows:[packet(0,96),packet(192,9)]};
const commands=[];
const context={parentElement,data,setStateValue:(key,value)=>commands.push(value)};
let cleanup=render(context);
navElements['.nav-play'].onclick({preventDefault(){}});
assert.equal(commands.length,1);
function tick(){now+=42;const [key,callback]=frames.entries().next().value;frames.delete(key);callback(now);}
for(let i=0;i<60;i++)tick();
assert.equal(elements['.player-title'].textContent,'Comparație · pasul 60');
assert.equal(commands.length,1,'Local playback must not rerun Python for every frame');
assert.equal(elements['.score-cnn'].textContent,'100.00%');
for(let i=0;i<50;i++)tick();
assert.equal(elements['.player-title'].textContent,'Comparație · pasul 95');
assert.equal(commands.at(-1).request,96);
const latest=root._player.frame;
cleanup();
data.windows=[packet(0,96),packet(96,96)];data.frame=commands.at(-1).frame;data.ack=commands.at(-1).sequence;
cleanup=render(context);
assert.equal(root._player.frame,latest,'Prefetch acknowledgement must not rewind the slideshow');
tick();
assert.equal(elements['.player-title'].textContent,'Comparație · pasul 96');
navElements['.nav-play'].onclick({preventDefault(){}});
tick();tick();
assert.equal(elements['.player-title'].textContent,'Comparație · pasul 96','Pause must stop local animation');
cleanup();
assert.equal(frames.size,0);
console.log('Buffered slideshow: 60 local frames without reruns, prefetch, no rewind, pause and cleanup passed');
