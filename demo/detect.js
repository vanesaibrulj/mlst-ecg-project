"use strict";
// MLII in mV at 360 Hz. The detector never reads a reference annotation.
function smooth(x,r){
  const y=new Float64Array(x.length);
  let sum=0;
  for(let i=-r;i<x.length;i++){
    if(i+r<x.length) sum+=x[i+r];
    if(i>r) sum-=x[i-r-1];
    if(i>=0) y[i]=sum/(Math.min(i+r+1,x.length)-Math.max(0,i-r));
  }
  return y;
}
function detect(x){
  const a=smooth(x,2),base=smooth(x,36);
  const energy=smooth(a.map((v,i)=>i<4?0:(v-a[i-4])**2),12);
  const thresholds=[];
  for(let i=0;i<x.length;i+=1800){
    const w=energy.slice(Math.max(0,i-1800),i+3600).sort();
    thresholds.push(Math.max(.00035, w[Math.floor(w.length*.97)]*.24,w[Math.floor(w.length*.5)]*6));
  }
  const peaks=[];
  for(let i=28;i<x.length-28;i++){
    if(energy[i]<thresholds[Math.floor(i/1800)]||energy[i]<=energy[i-1]||energy[i]<energy[i+1]) continue;
    let p=i;
    for(let j=i-20;j<=i+20;j++) if(Math.abs(a[j]-base[j])>Math.abs(a[p]-base[p]))p=j;
    if(Math.abs(a[p]-base[p])<.09) continue;
    const last=peaks.at(-1);
    if(last && p-last.p<86){
      if(energy[i]>last.power) peaks.pop(); else continue;
    }
    peaks.push({p,power:energy[i]});
  }
  return peaks.map(v=>v.p);
}
function features(x,peaks){
  const rows=[],history=[];
  for(let i=1;i<peaks.length-1;i++){
    const p=peaks[i];
    if(p<90||p+144>x.length)continue;
    const before=(p-peaks[i-1])/360,after=(peaks[i+1]-p)/360;
    const avg=history.length?history.reduce((a,b)=>a+b)/history.length:before;
    history.push(before);
    if(history.length>20) history.shift();
    const f=[before,after,before/avg,after/avg];
    let mean=0;
    for(let j=p-90;j<p+144;j++)mean+=x[j]/234;
    for(let j=p-90;j<p+144;j+=6){
      let block=0;
      for(let k=0;k<6;k++)block+=x[j+k]/6;
      f.push(block-mean);
    }
    rows.push({p,f});
  }
  return rows;
}
function predict(f,forest){
  const scores=[0,0,0,0];
  for(const tree of forest){
    let node=tree[0];
    while(node.length===5)node=tree[Math.fround(f[node[0]])<=node[1]?node[2]:node[3]];
    node.forEach((v,i)=>scores[i]+=v);
  }
  return 'NSVF'[scores.indexOf(Math.max(...scores))];
}
if(typeof module!=='undefined'){
  module.exports={detect,features,predict};
  if(require.main===module){
    const fs=require('fs'),forest=process.argv[2]?JSON.parse(fs.readFileSync(process.argv[2])):null;
    const x=new Float32Array(Uint8Array.from(fs.readFileSync(0)).buffer);
    const peaks=detect(x),rows=features(x,peaks);
    console.log(JSON.stringify({peaks,rows:forest?rows.map(({p,f})=>[p,predict(f,forest)]):rows}));
  }
}

function csvSignal(text){
  const lines=text.trim().split(/\r?\n/);
  if(/^(mlii|mv|ecg|signal)$/i.test(lines[0].trim()))lines.shift();
  if(lines.some(s=>!/^[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?$/i.test(s.trim())))
    throw Error("Use one numeric column in mV. Optional header: MLII, ECG, signal or mV.");
  return Float32Array.from(lines,Number);
}
function wfdbSignal(header,bytes,name){
  const lines=header.split(/\r?\n/).filter(l=>l.trim()&&!l.trim().startsWith('#')).map(l=>l.trim().split(/\s+/));
  const [,channels,rate,count]=lines[0]||[];
  const ch=lines.slice(1).findIndex(l=>l.at(-1)==='MLII');
  if(ch<0||ch>1||channels!=='2'||rate!=='360'||lines.length!==3||
    lines.slice(1).some(l=>l[0]!==name||l[1]!=='212')||bytes.length!==3*Number(count))
    throw Error("Expected a matching two-channel MIT-BIH format 212 pair with MLII at 360 Hz.");
  const line=lines[ch+1],gain=Number(line[2]),base=Number(line[4]);
  if(!(gain>0)||!Number.isFinite(base))throw Error("Unsupported WFDB calibration.");
  return Float32Array.from({length:+count},(_,i)=>{
    const j=3*i;
    let v=ch?bytes[j+2]+((bytes[j+1]>>4)<<8):bytes[j]+((bytes[j+1]&15)<<8);
    if(v>=2048)v-=4096;
    return v===-2048?NaN:(v-base)/gain;
  });
}
function validateSignal(x){
  if(x.length<3600||x.length>720000)throw Error("Use 10 seconds to 33 minutes of MLII at 360 Hz.");
  if(x.some(v=>!Number.isFinite(v)||Math.abs(v)>20))throw Error("Missing or out-of-range values. Check the signal and mV units.");
  if(!x.some(v=>Math.abs(v-x[0])>.1))throw Error("No usable variation in this signal.");
}
if(typeof module!=="undefined") Object.assign(module.exports,{csvSignal,wfdbSignal,validateSignal});
