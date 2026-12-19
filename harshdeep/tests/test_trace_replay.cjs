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
  getContext(){return {};}
  click(){}
}
const elements = new Map();
const document = {
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  },
  createElement(){return new Element();},
  createTextNode(s){return String(s);}
};
const ctx = vm.createContext({
  document, performance, structuredClone, requestAnimationFrame(){}, console,
  Blob, URL, setTimeout, window:{},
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
})().catch(e=>{console.error(e);process.exitCode=1});
