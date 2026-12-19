"use strict";
// Raw PCM measurements without browser microphone processing or normalization.
const WavDSP = (() => {
  function parse(buffer) {
    const v = new DataView(buffer), str = p => String.fromCharCode(...new Uint8Array(buffer,p,4));
    if(v.byteLength<44 || str(0)!=="RIFF" || str(8)!=="WAVE") throw Error("Expected RIFF/WAVE");
    let fmt, data;
    for(let p=12;p+8<=v.byteLength;) {
      const id=str(p), size=v.getUint32(p+4,true), a=p+8;
      if(a+size>v.byteLength) throw Error("Truncated WAV chunk");
      if(id==="fmt " && size>=16) fmt={type:v.getUint16(a,true),channels:v.getUint16(a+2,true),rate:v.getUint32(a+4,true),bits:v.getUint16(a+14,true)};
      if(id==="data") data={a,size};
      p=a+size+(size%2);
    }
    if(!fmt || !data || fmt.type!==1 || fmt.channels!==1 || fmt.bits!==16 || fmt.rate<8000 || fmt.rate>48000 || data.size%2 || !data.size) throw Error("Use nonempty mono PCM16 WAV at 8-48 kHz");
    const samples=new Float32Array(data.size/2);
    for(let i=0;i<samples.length;i++) samples[i]=v.getInt16(data.a+2*i,true)/32768;
    return {samples,rate:fmt.rate,duration:samples.length/fmt.rate};
  }
  function spectrum(samples,end,n=2048) {
    const re=new Float64Array(n), im=new Float64Array(n);
    let bits=Math.log2(n);
    for(let i=0;i<n;i++) {let j=0;for(let k=0;k<bits;k++)j=(j<<1)|((i>>k)&1);re[j]=(samples[end-n+i]||0)*(.5-.5*Math.cos(2*Math.PI*i/(n-1)));}
    for(let len=2;len<=n;len*=2) for(let base=0;base<n;base+=len) for(let j=0;j<len/2;j++) {
      const a=base+j,b=a+len/2,c=Math.cos(-2*Math.PI*j/len),s=Math.sin(-2*Math.PI*j/len),r=re[b]*c-im[b]*s,q=re[b]*s+im[b]*c;
      re[b]=re[a]-r;im[b]=im[a]-q;re[a]+=r;im[a]+=q;
    }
    return Float64Array.from(re.slice(0,n/2+1),(v,i)=>(v*v+im[i]*im[i])/(n*n));
  }
  function metrics(samples,rate,end,power) {
    let sum=0,count=0;for(let i=Math.max(0,end-Math.round(rate*.25));i<end;i++){sum+=samples[i]**2;count++;}
    let total=0,hf=0,weighted=0,mag=0;
    for(let i=1;i<power.length;i++) {const f=i*rate/((power.length-1)*2);if(f<300||f>12000)continue;total+=power[i];if(f>=5000)hf+=power[i];const m=Math.sqrt(power[i]);mag+=m;weighted+=m*f;}
    return {db:count && sum>0?10*Math.log10(sum/count):null,centroid:mag?weighted/mag:null,hf:rate>=24000&&total?100*hf/total:null};
  }
  function annotation(segments,t) {return segments.find(s=>s.start_s<=t && t<s.end_s)?.label||"unannotated";}
  return {parse,spectrum,metrics,annotation};
})();
if(typeof module!=="undefined") module.exports=WavDSP;
