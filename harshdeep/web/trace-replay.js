"use strict";
// Replay the real offline controller trace. Never dispatch robot or model commands.
let importedTrace = null;
const originalAdvance = advance, originalReset = reset, originalSync = sync;
const originalScenario = $("scenario").onchange, originalExport = $("export").onclick;
const originalPlay = $("play").onclick;
const finalStage = () => importedTrace ? Math.max(...importedTrace.events.map(e=>e.stage)) : 6;

function validateTrace(value) {
  if (!value || value.schema_version !== 1 || value.simulation !== true ||
      value.source !== "python_offline_controller" ||
      !["complete", "aborted"].includes(value.result) ||
      !Array.isArray(value.events) || !value.events.length || value.events.length > 10000 ||
      value.events.some(e => !Number.isInteger(e.stage) || e.stage < 0 || e.stage > 6 ||
        typeof e.t_seconds !== "number" || !Number.isFinite(e.t_seconds) ||
        !["system","audio","model","rua","guard"].includes(e.kind) ||
        typeof e.title !== "string" || typeof e.details !== "string")) {
    throw new Error("Expected a version 1 offline Python controller trace.");
  }
  return value;
}
function replayLog() {
  $("trace").replaceChildren();
  const terminal = index >= finalStage();
  logs = importedTrace.events.filter(e => terminal || e.stage <= index);
  for (const e of logs) {
    const row=document.createElement("div"); row.className="logline";
    const t=document.createElement("span"); t.className="time"; t.textContent=e.t_seconds.toFixed(2)+"s";
    const k=document.createElement("span"); k.className="kind "+e.kind; k.textContent=e.kind.toUpperCase();
    const wrap=document.createElement("div"), a=document.createElement("div"), b=document.createElement("div");
    a.textContent=e.title; b.className="eventbody"; b.textContent=e.details;
    wrap.append(a,b); row.append(t,k,wrap); $("trace").append(row);
  }
  $("trace").scrollTop=$("trace").scrollHeight;
  $("logcount").textContent=logs.length+" event"+(logs.length===1?"":"s");
}
sync = function() {
  originalSync();
  if (!importedTrace) return;
  const event = importedTrace.events.filter(e=>e.stage===index && e.kind==="model").at(-1);
  if (!stopped) {
    $("actionbox").textContent=event ? event.title+" · "+event.details : "No model action at this stage";
    $("confidence").textContent=event?.confidence || "Not measured";
    $("estimate").textContent="Scripted state";
  }
  const terminal = index >= finalStage();
  if (terminal && !stopped) {
    running=false;
    $("step").disabled=true;
    $("play").textContent="↻ Replay";
    $("runstatus").textContent=importedTrace.result==="aborted"?"ABORTED":"COMPLETE";
    if(importedTrace.result==="aborted") {
      const reason=importedTrace.events.filter(e=>e.phase==="aborted").at(-1);
      $("statetitle").textContent="Controller aborted";
      $("statedesc").textContent=reason?.details || "Mock trial aborted.";
      $("guardtitle").textContent="Abort / hold";
      $("guardtext").textContent="No physical success claimed.";
      $("guardicon").textContent="!";
      $("guardicon").classList.add("wait");
      $("actionbox").textContent="abort()";
    }
  }
  const src = $("trace-source");
  src.textContent="Python controller replay · "+importedTrace.result+" · "+importedTrace.events.length+" events";
};
reset = function() {
  originalReset();
  if (importedTrace) { replayLog(); sync(); }
};
$("reset").onclick=()=>reset();
advance = function(i,log=true) {
  if (!importedTrace) return originalAdvance(i,log);
  originalAdvance(Math.min(i,finalStage()),false);
  if(index>=finalStage() && importedTrace.result==="aborted" && index===6) {
    // A failed verification is not a seated-key visualization.
    target={key:[...stages[5].key],grip:[...stages[5].grip]};
  }
  replayLog();
  sync();
};
$("play").onclick=()=>{
  if(!importedTrace)return originalPlay();
  if(stopped||index>=finalStage())reset();
  if(finalStage()===0)return;
  if(running){running=false;sync();return}
  running=true;lastStep=performance.now();
  if(index===0)advance(1);else sync();
};
$("prev").onclick=()=>{if(importedTrace)advance(index-1,false);else{advance(index-1,false);record("system","Replay moved backward","No physical action sent")}};
$("scenario").onchange = e => {
  importedTrace=null; $("trace-source").textContent="Standalone scripted mode · load controller JSON to replay actual mock events";
  originalScenario(e);
};
$("loadtrace").onclick=()=>$("tracefile").click();
$("tracefile").onchange=async e=>{
  const file=e.target.files[0]; if(!file)return;
  try {
    if(file.size>4*1024*1024)throw new Error("Trace exceeds 4 MiB");
    importedTrace=validateTrace(JSON.parse(await file.text()));
    scenario=importedTrace.scenario==="uncertain"?"uncertain":"success";
    $("scenario").value=scenario;
    reset();
    // The visible scene is still illustrative, not a measured joint trajectory.
  } catch(err){$("trace-source").textContent="Trace not loaded: "+err.message}
  e.target.value="";
};
$("export").onclick=()=>{
  if(!importedTrace)return originalExport();
  const url=URL.createObjectURL(new Blob([JSON.stringify(importedTrace,null,2)],{type:"application/json"}));
  const a=document.createElement("a");a.href=url;a.download="astra_offline_controller_trace.json";a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
};
