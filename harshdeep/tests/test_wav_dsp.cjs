const assert=require('node:assert/strict');
const D=require('../web/wav-dsp.js');
const rate=48000, count=rate/2;
function wav(f) {
  const b=Buffer.alloc(44+count*2);b.write('RIFF');b.writeUInt32LE(b.length-8,4);b.write('WAVEfmt ',8);b.writeUInt32LE(16,16);b.writeUInt16LE(1,20);b.writeUInt16LE(1,22);b.writeUInt32LE(rate,24);b.writeUInt32LE(rate*2,28);b.writeUInt16LE(2,32);b.writeUInt16LE(16,34);b.write('data',36);b.writeUInt32LE(count*2,40);
  for(let i=0;i<count;i++)b.writeInt16LE(Math.round(.4*32767*Math.sin(2*Math.PI*f*i/rate)),44+i*2);
  return D.parse(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength));
}
for(const f of [1000,8000]) {
  const p=wav(f), m=D.metrics(p.samples,p.rate,count,D.spectrum(p.samples,count));
  assert.equal(p.duration,.5);assert.ok(Math.abs(m.centroid-f)<60);assert.ok(Math.abs(m.db+10.97)<.1);assert.ok(f===1000?m.hf<1:m.hf>99);
}
assert.equal(D.annotation([{start_s:1,end_s:2,label:'contact'}],1.5),'contact');
assert.equal(D.annotation([{start_s:1,end_s:2,label:'contact'}],2),'unannotated');
assert.throws(()=>D.parse(new ArrayBuffer(5)));
console.log('WAV parsing, FFT, band energy, RMS and annotation checks passed');
