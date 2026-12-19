/* Test trace integration logic without a browser, network, audio, or hardware. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const root = path.join(__dirname, "..");

class Element {
  constructor() {
    this.textContent = "";
    this.children = [];
    this.value = "";
    this.files = [];
    this.classList = {toggle(){}, remove(){}, add(){}};
    this.checked = false;
    this.scrollHeight = 0;
  }
  replaceChildren(...children){this.children=children;}
  append(...children){this.children.push(...children);}
  querySelector(){return this.inner ?? (this.inner = new Element());}
  getContext(){return new Proxy({}, {get:(o,k)=>o[k]??(()=>{})});}
  getBoundingClientRect(){return {width:120,height:48};}
  querySelectorAll(){return this.children;}
  get previousElementSibling(){return this.previous??(this.previous=new Element());}
  get nextElementSibling(){return this.next??(this.next=new Element());}
  after(){}
  addEventListener(){}
  pause(){this.paused=true;}
  removeAttribute(){}
  load(){}
  click(){}
}
const elements = new Map();
const document = {
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  },
  createElement(){return new Element();},
  querySelector(s){return this.getElementById(s);},
  createTextNode(s){return String(s);}
};
const ctx = vm.createContext({
  document, performance, structuredClone, requestAnimationFrame(){}, console,
  Blob, URL, setTimeout, window:{}, devicePixelRatio:1,
});
for (const filename of ["sim.js","trace-replay.js"])
  vm.runInContext(fs.readFileSync(path.join(root,"web",filename),"utf8"),ctx,{filename});

async function load(name) {
  const content = fs.readFileSync(path.join(root, "examples", name), "utf8");
  const element = document.getElementById("tracefile");
  await element.onchange({target:{files:[{name,size:content.length,text:()=>Promise.resolve(content)}]}});
  return JSON.parse(content);
}

(async()=>{
  const s = await load("success.json");
  assert.match(document.getElementById("trace-source").textContent,/Python controller replay/);
  for(let i=0;i<3;i++)document.getElementById("step").onclick();
  assert.equal(document.getElementById("modetext").textContent,"Audio-only input");
  assert.match(document.getElementById("actionbox").textContent,/handoff_audio_only/);
  for(let i=0;i<3;i++)document.getElementById("step").onclick();
  assert.equal(document.getElementById("runstatus").textContent,"COMPLETE");
  assert.equal(document.getElementById("logcount").textContent,s.events.length+" events");
  document.getElementById("reset").onclick();
  assert.equal(document.getElementById("stagecount").textContent,"Stage 1 / 7");
  const f = await load("uncertain.json");
  for(let i=0;i<4;i++)document.getElementById("step").onclick();
  assert.equal(document.getElementById("runstatus").textContent,"ABORTED");
  assert.equal(document.getElementById("logcount").textContent,f.events.length+" events");
  const early = {...s, result:"aborted", events:s.events.filter(e=>e.stage<=2).concat({
    t_seconds:1,kind:"guard",phase:"aborted",stage:2,title:"Trial aborted",details:"Budget exhausted"
  })};
  await document.getElementById("tracefile").onchange({target:{files:[{
    size:1000,text:()=>Promise.resolve(JSON.stringify(early))
  }]}});
  for(let i=0;i<2;i++)document.getElementById("step").onclick();
  assert.equal(document.getElementById("runstatus").textContent,"ABORTED");
  assert.equal(document.getElementById("modetext").textContent,"Audiovisual input");
  assert.equal(document.getElementById("step").disabled,true);
  console.log("Trace replay: success, abort, modality handoff, reset and event counts verified.");
  for (const filename of ["wav-dsp.js","recorded-replay.js"])
    vm.runInContext(fs.readFileSync(path.join(root,"web",filename),"utf8"),ctx,{filename});
  const b=Buffer.alloc(44+48000*2);b.write('RIFF');b.writeUInt32LE(b.length-8,4);b.write('WAVEfmt ',8);b.writeUInt32LE(16,16);b.writeUInt16LE(1,20);b.writeUInt16LE(1,22);b.writeUInt32LE(48000,24);b.writeUInt32LE(96000,28);b.writeUInt16LE(2,32);b.writeUInt16LE(16,34);b.write('data',36);b.writeUInt32LE(96000,40);
  ctx.testFile=new Blob([b]);ctx.testFile.name='test.wav';
  await vm.runInContext('loadClip(testFile,{segments:[{start_s:0,end_s:.5,label:"no_contact"},{start_s:.5,end_s:1,label:"seated_idle"}]})',ctx);
  assert.equal(document.getElementById("statetitle").textContent,"No contact");
  assert.equal(document.getElementById("step").disabled,true);
  document.getElementById("replay-media").currentTime=.75;
  vm.runInContext('renderWave(0)',ctx);
  assert.equal(document.getElementById("statetitle").textContent,"Seated / idle");
  assert.equal(document.getElementById("confidence").textContent,"Not inferred");
  document.getElementById("exit-replay").onclick();
  assert.equal(document.getElementById("modetext").textContent,"Audiovisual input");
  assert.equal(document.getElementById("step").disabled,false);
  console.log("Recorded replay: clip loading, media clock annotation, mock controller disabled, mode exit verified.");
})().catch(e=>{console.error(e);process.exitCode=1});
