const { inspect, decide } = require("../docs/input-guard.js");
const assert = require("node:assert/strict");
function pixels(fn) {
  const a=new Uint8ClampedArray(224*224*4);
  for(let i=0;i<a.length;i+=4) a.set(fn(i/4),i);
  return a;
}
const grayDoc=pixels(i=>i%20?[255,255,255,255]:[20,20,20,255]);
assert.equal(inspect(grayDoc,224,224).ok,false,"Reject grayscale document");
const coloredDoc=pixels(i=>i%10?[255,255,255,255]:[100,50,20,255]);
assert.equal(inspect(coloredDoc,224,224).ok,false,"Reject predominantly white document with a little colour");
const uniform=pixels(()=>[180,85,30,255]);
assert.equal(inspect(uniform,224,224).ok,false,"Reject uniform coloured image");
const transparent=pixels(i=>i%2?[190,90,35,255]:[0,0,0,0]);
assert.equal(inspect(transparent,224,224).ok,false,"Reject excessive transparency");
const textured=pixels(i=>i%3?[135,45,20,255]:[220,170,90,255]);
assert.equal(inspect(textured,224,224).ok,true,"Accept colour and visible detail for inference");
assert.equal(inspect(textured,30,30).ok,false,"Reject tiny image");
assert.equal(decide([.1,.1,.65,.1,.05]).accepted,true);
assert.equal(decide([.25,.2,.2,.2,.15]).accepted,false);
assert.throws(()=>decide([.2,.2,.2,.2,NaN]));
console.log("9 browser guard assertions passed");
