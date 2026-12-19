"use strict";
// The playhead is the only replay clock. Visual labels are reference annotations,
// never acoustic inference or robot/model input. Raw files remain on this device.
const media=$("replay-media"), picker=$("recordingselect"), statusReplay=$("replay-status");
const scriptedWave=renderWave;
const controlsReplay=["play","step","prev","reset","stop","loadtrace","scenario","sound","export"];
const numbers=["centroid","hf","db"], metricNames=numbers.map(id=>$(id).previousElementSibling);
const oldNames=metricNames.map(e=>e.textContent), audioNote=document.querySelector(".audio-body .note"), oldNote=audioNote.textContent;
const waveCaption=document.querySelector(".wavebox span"), oldCaption=waveCaption.textContent;
const specWrap=document.createElement("div");specWrap.className="spec-wrap";specWrap.hidden=true;
specWrap.innerHTML='<canvas id="replay-spectrum" aria-label="Measured spectrogram of previous two seconds"></canvas><span>Trailing 2 s · 0–12 kHz (or Nyquist) · relative spectral power</span>';
document.querySelector(".wavebox").after(specWrap);
const spec=specWrap.querySelector("canvas"), sc=spec.getContext("2d");
let recording=null, selectedClips=[], selectedFiles=new Map(), urlReplay=null, generation=0, lastLabel=null, lastDraw=-1;
const labelNames={no_contact:"No contact",preinsertion_contact:"Contact before insertion",insertion_transition:"Insertion transition",seated_manipulation:"Seated / manipulation",seated_idle:"Seated / idle",withdrawal:"Withdrawal",unannotated:"Unannotated interval"};
const visualStages={no_contact:2,preinsertion_contact:4,insertion_transition:5,seated_manipulation:6,seated_idle:6,withdrawal:2};
function validateManifest(m){
  if(m?.schema_version!==1||!Array.isArray(m.clips)||!m.clips.length||m.clips.length>1000)throw Error("Invalid replay manifest");
  for(const c of m.clips)if(typeof c.wav!=="string"||!/^[-\w.]+\.wav$/i.test(c.wav)||!Array.isArray(c.segments)||c.segments.some(s=>!Number.isFinite(s.start_s)||!Number.isFinite(s.end_s)||s.end_s<=s.start_s||typeof s.label!=="string"))throw Error("Invalid clip metadata");
  return m.clips;
}
function setMetricsNames(active){["Measured centroid","Measured 5–12 kHz","RMS (digital)"] .forEach((v,i)=>metricNames[i].textContent=active?v:oldNames[i]);audioNote.textContent=active?"Measured from replay PCM; 300–12 kHz magnitude centroid, band-energy fraction and trailing 250 ms RMS. Not calibrated sound pressure or a state classifier.":oldNote;waveCaption.textContent=active?"Actual PCM amplitude · trailing 2 s · fixed full scale":oldCaption;specWrap.hidden=!active;}
function replayMode(label,t){
  const name=labelNames[label]||label; index=visualStages[label]??index;
  // Direct, schematic scene state only; no mocked policy command/event is emitted.
  pose={key:[...stages[index].key],grip:[...stages[index].grip]};target=structuredClone(pose);startPose=structuredClone(pose);transitionStart=performance.now();transitionMs=1;
  $("workflow").querySelectorAll(".phase").forEach((e,i)=>{e.classList.toggle("current",i===index);e.classList.remove("done")});
  $("modebox").classList.remove("blind");$("modetext").textContent="Recorded audio file";$("camsignal").classList.add("off");$("camsignal").querySelector("b").textContent="N/A";
  $("camsignal").nextElementSibling.querySelector("b").textContent="FILE";
  $("modedetail").textContent="No live camera or microphone. Scene uses offline labels.";$("modeoverlay").textContent="RECORDING REPLAY · NOT INFERENCE";$("modeoverlay").classList.remove("vision-off");
  $("sceneaction").textContent=name;$("statetitle").textContent=name;$("statedesc").textContent="Approximate visual annotation from the reference video. Unannotated intervals hold the last illustrative scene.";$("estimate").textContent=name;$("confidence").textContent="Not inferred";$("actionbox").textContent="Playback only — no Astra action";$("guardtitle").textContent="No motion commands";$("guardtext").textContent="The scene is an illustration, not a measured robot trajectory or a verification of insertion.";$("guardicon").textContent="!";
  $("stagecount").textContent="Replay mode";$("audiostatus").textContent="Measured recording";$("trace-source").textContent="Local recording + approximate visual annotation; no model or controller inference";
  if(lastLabel!==label){record("audio","Reference annotation",`${t.toFixed(2)} s in media: ${name}`);lastLabel=label;}
}
async function loadClip(file,clip){
  const token=++generation;media.pause();statusReplay.textContent="Reading PCM…";
  try{
    if(file.size>100*1024*1024)throw Error("WAV exceeds 100 MiB");
    const pcm=WavDSP.parse(await file.arrayBuffer());if(token!==generation)return;
    importedTrace=null;scenario="success";$("scenario").value=scenario;running=false;stopped=false;originalReset();
    controlsReplay.forEach(id=>$(id).disabled=true);$("sound").checked=false;$("exit-replay").disabled=false;
    if(urlReplay)URL.revokeObjectURL(urlReplay);urlReplay=URL.createObjectURL(file);media.src=urlReplay;media.playbackRate=1;
    recording={...pcm,clip,spectra:new Map()};lastLabel=null;lastDraw=-1;setMetricsNames(true);$("trace").replaceChildren();logs=[];epoch=performance.now();
    $("replay-info").textContent=`${file.name} · ${pcm.duration.toFixed(2)} s · ${pcm.rate/1000} kHz mono PCM16 · ${clip.segments.length} annotated intervals`;
    statusReplay.textContent="Ready — press audio Play";replayMode(WavDSP.annotation(clip.segments,0),0);
  }catch(e){if(token===generation)statusReplay.textContent="Error: "+e.message;}
}
$("loadrecordings").onclick=()=>$("recordingfolder").click();$("loadwav").onclick=()=>$("singlewav").click();
$("recordingfolder").onchange=async e=>{
  const files=new Map(Array.from(e.target.files,f=>[f.name,f]));e.target.value="";
  try{if(!files.has("replay_manifest.json"))throw Error("Select the prepared replay folder");const clips=validateManifest(JSON.parse(await files.get("replay_manifest.json").text()));if(clips.some(c=>!files.has(c.wav)))throw Error("Missing WAV files from manifest");selectedClips=clips;selectedFiles=files;
    picker.replaceChildren(...clips.map((c,i)=>Object.assign(document.createElement("option"),{value:String(i),textContent:`Recording ${c.clip_id} · ${c.decoded_duration_s?.toFixed(1)??"?"} s`})));picker.disabled=false;await loadClip(files.get(clips[0].wav),clips[0]);
  }catch(err){statusReplay.textContent="Error: "+err.message;}
};
picker.onchange=()=>{const c=selectedClips[Number(picker.value)];if(c)loadClip(selectedFiles.get(c.wav),c);};
$("singlewav").onchange=e=>{const f=e.target.files[0];e.target.value="";if(f){picker.disabled=true;loadClip(f,{segments:[],candidate_transients_s:[]});}};
$("exit-replay").onclick=()=>{generation++;if(urlReplay)URL.revokeObjectURL(urlReplay);media.pause();media.removeAttribute("src");media.load();recording=null;urlReplay=null;setMetricsNames(false);controlsReplay.forEach(id=>$(id).disabled=false);$("exit-replay").disabled=true;$("camsignal").nextElementSibling.querySelector("b").textContent="ON";$("trace-source").textContent="Standalone scripted mode — load controller JSON to replay mock events";statusReplay.textContent="Replay exited";$("replay-info").textContent="Load a recording or return to the scripted simulator.";originalReset();};
function drawMeasured(t){
  const {samples,rate}=recording, end=Math.min(samples.length,Math.floor(t*rate)), begin=end-2*rate;
  const {w,h,d}=dimensions(wave);wc.fillStyle="#0d1722";wc.fillRect(0,0,w,h);wc.strokeStyle="#324758";wc.beginPath();wc.moveTo(0,h/2);wc.lineTo(w,h/2);wc.stroke();wc.beginPath();
  for(let x=0;x<w;x++){const a=Math.max(0,Math.floor(begin+x/w*rate*2)),b=Math.min(end,Math.ceil(begin+(x+1)/w*rate*2));if(a>=b)continue;let low=0,high=0;for(let i=a;i<b;i++){low=Math.min(low,samples[i]);high=Math.max(high,samples[i]);}wc.moveTo(x,h/2-high*h*.46);wc.lineTo(x,h/2-low*h*.46);}
  wc.strokeStyle="#75e4d6";wc.stroke();
  // Small fixed-time FFT history; no future samples enter a window.
  const power=WavDSP.spectrum(samples,end), m=WavDSP.metrics(samples,rate,end,power);
  for(const [id,value,unit] of [["centroid",m.centroid===null?null:m.centroid/1000,"kHz"],["hf",m.hf,"%"],["db",m.db,"dBFS"]])$(id).textContent=value===null?"—":value.toFixed(2)+" "+unit;
  const sz=dimensions(spec), cols=60, rows=64, fmax=Math.min(12000,rate/2);sc.fillStyle="#0d1722";sc.fillRect(0,0,sz.w,sz.h);
  const hop=Math.round(rate/30);for(let x=0;x<cols;x++){const e=Math.floor(Math.min(end,begin+(x+1)/cols*2*rate)/hop)*hop;if(e<=0)continue;let p=recording.spectra.get(e);if(!p){p=WavDSP.spectrum(samples,e);recording.spectra.set(e,p);if(recording.spectra.size>180)recording.spectra.delete(recording.spectra.keys().next().value);}for(let y=0;y<rows;y++){const bin=Math.min(p.length-1,Math.round(y/(rows-1)*fmax*2048/rate));const level=Math.min(1,Math.max(0,(10*Math.log10(p[bin]+1e-15)+100)/80));sc.fillStyle=`rgb(${Math.round(level*180)},${Math.round(level*230)},${Math.round(25+level*190)})`;sc.fillRect(x*sz.w/cols,(rows-1-y)*sz.h/rows,Math.ceil(sz.w/cols),Math.ceil(sz.h/rows));}}
}
media.addEventListener("seeked",()=>{lastDraw=-1;});media.addEventListener("ended",()=>{lastDraw=-1;});
renderWave=function(now){if(!recording)return scriptedWave(now);const t=Math.min(recording.duration,media.currentTime||0);if(lastDraw<0||Math.abs(t-lastDraw)>=.095){lastDraw=t;replayMode(WavDSP.annotation(recording.clip.segments,t),t);drawMeasured(t);}$("runstatus").textContent=media.ended?"REPLAY ENDED":media.paused?"REPLAY PAUSED":"REPLAYING";};
