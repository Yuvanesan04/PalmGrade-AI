const labels = ["Immature","Partially Ripe","Fully Ripe","Overripe","Decayed"];
const el = id => document.getElementById(id);
const sampleButtons = [...document.querySelectorAll("[data-src][data-expected]")];
let session, stream, busy = false;

async function getSession() {
  if (typeof ort === "undefined") throw Error("Model runtime unavailable. Check your internet connection and try again.");
  if (!session) {
    ort.env.wasm.numThreads=1;
    ort.env.wasm.wasmPaths="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/";
    session=await ort.InferenceSession.create("./model.onnx",{executionProviders:["wasm"]});
  }
  return session;
}
function status(message) { el("status").textContent=message; }
function setBusy(value) {
  busy=value;
  [el("file"),el("camera"),el("capture"),el("clear"),...sampleButtons].forEach(control=>{control.disabled=value;});
}
function resetOutput() {
  el("prediction").hidden=true;
  el("warning").hidden=true;
  el("comparison").hidden=true;
  el("rejection").hidden=true;
  el("bars").replaceChildren();
}
function showPreview(blob,description) {
  const preview=el("preview");
  if (preview.src.startsWith("blob:")) URL.revokeObjectURL(preview.src);
  preview.src=URL.createObjectURL(blob);
  preview.hidden=false; el("empty").hidden=true;
  el("input-label").textContent=description;
  el("input-label").hidden=false;
}
function clearPreview() {
  const preview=el("preview");
  if (preview.src.startsWith("blob:")) URL.revokeObjectURL(preview.src);
  preview.removeAttribute("src");preview.hidden=true;
  el("empty").hidden=false;el("input-label").hidden=true;
}
function clearInput() {
  if (busy) return;
  stopCamera();resetOutput();clearPreview();
  el("file").value="";
  sampleButtons.forEach(b=>b.setAttribute("aria-pressed","false"));
  status("Waiting for an image.");
}
function reject(reason, detail="Model not run. No ripeness grade or confidence score issued.", title="Image not suitable for grading") {
  resetOutput();el("reject-title").textContent=title;
  el("reject-reason").textContent=reason;el("reject-detail").textContent=detail;
  el("rejection").hidden=false;status("Input rejected.");
}
async function classify(loadBlob, description, expected=null, activeButton=null) {
  if (busy) return;
  stopCamera();resetOutput();clearPreview();setBusy(true);
  sampleButtons.forEach(b=>b.setAttribute("aria-pressed",b===activeButton?"true":"false"));
  if (activeButton) el("file").value="";
  status("Checking image…");
  try {
    const blob=await loadBlob();
    if (blob.size>15*1024*1024) return reject("Image exceeds 15 MB.");
    if (blob.type && !["image/jpeg","image/png"].includes(blob.type))
      return reject("Choose a JPEG or PNG image.");
    let bitmap;
    try { bitmap=await createImageBitmap(blob); }
    catch (_) { return reject("The file is not a readable image. Choose a valid JPEG or PNG."); }
    const width=bitmap.width,height=bitmap.height;
    if (width*height>25000000) {bitmap.close();return reject("Image exceeds 25 megapixels.");}
    showPreview(blob,description);
    const canvas=document.createElement("canvas");canvas.width=canvas.height=224;
    const ctx=canvas.getContext("2d",{willReadFrequently:true});
    ctx.imageSmoothingQuality="high";ctx.drawImage(bitmap,0,0,224,224);bitmap.close();
    const rgba=ctx.getImageData(0,0,224,224).data;
    const quality=PalmGradeGuard.inspect(rgba,width,height);
    if (!quality.ok) return reject(quality.reason);
    const rgb=new Float32Array(224*224*3);
    for(let i=0,j=0;i<rgba.length;i+=4) {rgb[j++]=rgba[i];rgb[j++]=rgba[i+1];rgb[j++]=rgba[i+2];}
    status("Loading model and classifying…");
    const model=await getSession();
    const feeds={[model.inputNames[0]]:new ort.Tensor("float32",rgb,[1,224,224,3])};
    await model.run(feeds);
    const start=performance.now();
    const output=await model.run(feeds);
    const elapsed=performance.now()-start;
    const probs=Array.from(output[model.outputNames[0]].data);
    const decision=PalmGradeGuard.decide(probs);
    const best=decision.index, accepted=decision.accepted;
    el("result-label").textContent=accepted?"PREDICTED RIPENESS":"GRADE WITHHELD";
    el("category").textContent=accepted?labels[best]:"No reliable grade";
    el("score-label").textContent=accepted?"Confidence":"Highest model score";
    el("confidence").textContent=(100*decision.score).toFixed(1)+"%";
    el("latency").textContent=elapsed.toFixed(1)+" ms";
    el("warning").hidden=accepted;
    el("prob-heading").textContent=accepted?"Class probabilities":"Raw class probabilities (not an accepted grade)";
    if (expected) {
      const comparison=el("comparison");
      comparison.textContent="Dataset label: "+expected+". "+(!accepted?"No accepted prediction.":labels[best]===expected?"Prediction matches the label.":"Prediction differs from the label.");
      comparison.className="sample-comparison "+(accepted&&labels[best]===expected?"match":"review");
      comparison.hidden=false;
    }
    probs.forEach((p,i)=>{
      const row=document.createElement("div");row.className="barrow";
      const name=document.createElement("span");name.textContent=labels[i];
      const track=document.createElement("div");track.className="track";
      const fill=document.createElement("div");fill.className="fill";fill.style.width=(100*p)+"%";track.append(fill);
      const value=document.createElement("span");value.textContent=(100*p).toFixed(1)+"%";row.append(name,track,value);
      el("bars").append(row);
    });
    status(accepted?"Classification complete.":"Inference complete — low confidence; no grade issued.");
    el("prediction").hidden=false;
  } catch(error) {
    reject("Unable to process the image. "+error.message,"No ripeness grade issued.","Classification unavailable");
  } finally {setBusy(false);}
}
el("file").addEventListener("change",e=>{
  const file=e.target.files[0];if(file)classify(()=>file,"Uploaded image: "+file.name);
});
sampleButtons.forEach(button=>button.addEventListener("click",()=>{
  const name=button.dataset.expected;
  classify(async()=>{
    const response=await fetch(button.dataset.src);
    if(!response.ok)throw Error("Sample image could not be loaded.");
    return response.blob();
  },"Sample image: "+name,name,button);
}));
el("clear").addEventListener("click",clearInput);
function stopCamera() {
  if(stream)stream.getTracks().forEach(t=>t.stop());
  stream=null;el("video").srcObject=null;el("video").hidden=true;
  el("capture").hidden=true;el("stop").hidden=true;el("camera").hidden=false;
}
el("camera").addEventListener("click",async()=>{
  if(busy)return;
  try {
    if(!navigator.mediaDevices)throw Error("Camera is unavailable in this browser.");
    stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:"environment"},audio:false});
    el("video").srcObject=stream;el("video").hidden=false;el("capture").hidden=false;
    el("stop").hidden=false;el("camera").hidden=true;
  } catch(error){status("Camera unavailable. You can upload an image. "+error.message);}
});
el("capture").addEventListener("click",()=>{
  const video=el("video");if(!video.videoWidth){status("Camera is still starting.");return;}
  const canvas=document.createElement("canvas");canvas.width=video.videoWidth;canvas.height=video.videoHeight;
  canvas.getContext("2d").drawImage(video,0,0);canvas.toBlob(blob=>{
    stopCamera();el("file").value="";if(blob)classify(()=>blob,"Camera capture");
  },"image/jpeg",.92);
});
el("stop").addEventListener("click",stopCamera);
fetch("./metrics.json").then(r=>{if(!r.ok)throw Error();return r.json();}).then(m=>{
  el("model").textContent=m.model+" · Test accuracy "+(100*m.accuracy).toFixed(2)+"% · Macro F1 "+m.macro_f1.toFixed(3)+
    " · "+m.parameters.toLocaleString()+" parameters. Browser inference uses ONNX Runtime Web.";
}).catch(()=>{el("model").textContent="Evaluation information unavailable.";});
