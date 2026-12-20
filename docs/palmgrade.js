const labels = ["Immature","Partially Ripe","Fully Ripe","Overripe","Decayed"];
const el = id => document.getElementById(id);
let session, stream, busy = false;
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/";

async function getSession() {
  if (!session) session = await ort.InferenceSession.create("./model.onnx", {executionProviders:["wasm"]});
  return session;
}
function status(message) { el("status").textContent = message; }
async function classify(blob) {
  if (busy) return;
  busy = true;
  el("prediction").hidden = true;
  try {
    if (blob.size > 15*1024*1024) throw Error("Image exceeds 15 MB.");
    const bitmap = await createImageBitmap(blob);
    if (bitmap.width*bitmap.height > 25000000) { bitmap.close(); throw Error("Image exceeds 25 megapixels."); }
    const preview = el("preview");
    if (preview.src.startsWith("blob:")) URL.revokeObjectURL(preview.src);
    preview.src = URL.createObjectURL(blob); preview.hidden = false; el("empty").hidden = true;
    const canvas = document.createElement("canvas"); canvas.width = canvas.height = 224;
    const ctx = canvas.getContext("2d", {willReadFrequently:true});
    ctx.imageSmoothingQuality = "high"; ctx.drawImage(bitmap,0,0,224,224); bitmap.close();
    const rgba = ctx.getImageData(0,0,224,224).data;
    const rgb = new Float32Array(224*224*3);
    for(let i=0,j=0;i<rgba.length;i+=4) {rgb[j++]=rgba[i];rgb[j++]=rgba[i+1];rgb[j++]=rgba[i+2];}
    status("Loading model and classifying…");
    const model = await getSession();
    const feeds = {[model.inputNames[0]]:new ort.Tensor("float32",rgb,[1,224,224,3])};
    await model.run(feeds);
    const start=performance.now();
    const output=await model.run(feeds);
    const elapsed=performance.now()-start;
    const probs=Array.from(output[model.outputNames[0]].data);
    const best=probs.indexOf(Math.max(...probs));
    el("category").textContent=labels[best]; el("confidence").textContent=(100*probs[best]).toFixed(1)+"%";
    el("latency").textContent=elapsed.toFixed(1)+" ms"; el("warning").hidden=probs[best]>=.6;
    el("bars").replaceChildren();
    probs.forEach((p,i)=>{
      const row=document.createElement("div"); row.className="barrow";
      const name=document.createElement("span"); name.textContent=labels[i];
      const track=document.createElement("div"); track.className="track";
      const fill=document.createElement("div"); fill.className="fill"; fill.style.width=(100*p)+"%"; track.append(fill);
      const value=document.createElement("span"); value.textContent=(100*p).toFixed(1)+"%"; row.append(name,track,value);
      el("bars").append(row);
    });
    status("Classification complete."); el("prediction").hidden=false;
  } catch(error) { status("Unable to classify image. "+error.message); }
  finally { busy=false; }
}
el("file").addEventListener("change",e=>{if(e.target.files[0]) classify(e.target.files[0]);});
function stopCamera() {
  if(stream) stream.getTracks().forEach(t=>t.stop());
  stream=null; el("video").hidden=true; el("capture").hidden=true; el("stop").hidden=true; el("camera").hidden=false;
}
el("camera").addEventListener("click",async()=>{
  try {
    if(!navigator.mediaDevices) throw Error("Camera is unavailable in this browser.");
    stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:"environment"},audio:false});
    el("video").srcObject=stream; el("video").hidden=false; el("capture").hidden=false;
    el("stop").hidden=false; el("camera").hidden=true;
  } catch(error) { status("Camera unavailable. You can upload an image. "+error.message); }
});
el("capture").addEventListener("click",()=>{
  const video=el("video"); if(!video.videoWidth) {status("Camera is still starting.");return;}
  const canvas=document.createElement("canvas"); canvas.width=video.videoWidth;canvas.height=video.videoHeight;
  canvas.getContext("2d").drawImage(video,0,0); canvas.toBlob(blob=>{stopCamera();if(blob) classify(blob);},"image/jpeg",.92);
});
el("stop").addEventListener("click",stopCamera);
fetch("./metrics.json").then(r=>{if(!r.ok) throw Error(); return r.json();}).then(m=>{
  el("model").textContent=m.model+" · Test accuracy "+(100*m.accuracy).toFixed(2)+"% · Macro F1 "+m.macro_f1.toFixed(3)+
    " · "+m.parameters.toLocaleString()+" parameters. Browser inference uses ONNX Runtime Web.";
}).catch(()=>{el("model").textContent="Evaluation information unavailable.";});
