const fs=require('fs'),assert=require('assert/strict');
const {csvSignal,wfdbSignal,validateSignal,detect,features,predict}=require('./detect.js');
const x=csvSignal(fs.readFileSync(__dirname+'/sample.csv','utf8'));
const model=require('./forest.json');
validateSignal(x);
assert.equal(x.length,21600);
assert.throws(()=>csvSignal('time,MLII\n0,1'));
assert.throws(()=>csvSignal('MLII\nNaN'));
assert.throws(()=>validateSignal(new Float32Array(4000)));
assert.throws(()=>validateSignal(x.slice(0,100)));
assert.throws(()=>wfdbSignal('200 2 250 100',[], '200.dat'));
const peaks=detect(x), rows=features(x,peaks);
assert(rows.every(({f})=>f.length===43&&f.every(Number.isFinite)));
const labels=rows.map(({f})=>predict(f,model)).join('');
assert.equal(peaks.length,87);assert.equal(rows.length,85);assert.equal(labels.split("V").length-1,32);
console.log(peaks.length,rows.length,labels);
if(process.argv[2]){
  const prefix=process.argv[2]+'/200';
  const binary=wfdbSignal(fs.readFileSync(prefix+'.hea','utf8'),fs.readFileSync(prefix+'.dat'),'200.dat');
  assert.deepEqual(x,binary.slice(0,x.length));
  console.log('All 21,600 sample values agree with the WFDB pair.');
}
