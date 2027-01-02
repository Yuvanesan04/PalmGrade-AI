const labels=["Immature","Partially Ripe","Fully Ripe","Overripe","Decayed"];
const el=id=>document.getElementById(id);
let graderPromise,validatorPromise,stream,busy=false,latestReport=null;
function resetReport(){latestReport=null;el("prediction").hidden=true;if(el("report-status")) el("report-status").textContent="";}
function status(message){el("status").textContent=message;}
function configureRuntime(){
  if(typeof ort==="undefined") throw Error("ONNX Runtime could not load.");
  ort.env.wasm.numThreads=1;
  ort.env.wasm.wasmPaths="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/";
}
async function getGrader(){
  configureRuntime();
  if(!graderPromise) graderPromise=ort.InferenceSession.create("./model.onnx",{executionProviders:["wasm"]}).catch(e=>{graderPromise=null;throw e;});
  return graderPromise;
}
async function getValidator(){
  configureRuntime();
  if(!validatorPromise) validatorPromise=(async()=>{
    const response=await fetch("./validator.json",{cache:"no-store"});
    if(!response.ok) throw Error("Validator configuration unavailable.");
    const config=await response.json();
    if(!Number.isFinite(config.threshold)||config.threshold<0||config.threshold>1||!/^[a-f0-9]{64}$/.test(config.validator_sha256)) throw Error("Invalid validator configuration.");
    const model=await fetch("./validator.onnx?sha="+config.validator_sha256);
    if(!model.ok) throw Error("Validator unavailable.");
    const bytes=await model.arrayBuffer();
    const digest=await crypto.subtle.digest("SHA-256",bytes);
    const hex=Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,"0")).join("");
    if(hex!==config.validator_sha256) throw Error("Validator checksum mismatch.");
    const session=await ort.InferenceSession.create(bytes,{executionProviders:["wasm"]});
    return {session,threshold:config.threshold};
  })().catch(e=>{validatorPromise=null;throw e;});
  return validatorPromise;
}
async function classify(blob,source="Uploaded image"){
  if(busy) return;
  busy=true; resetReport();
  try{
    if(blob.size>15*1024*1024) throw Error("Image exceeds 15 MB.");
    const bitmap=await createImageBitmap(blob);
    if(bitmap.width*bitmap.height>25000000){bitmap.close();throw Error("Image exceeds 25 megapixels.");}
    const preview=el("preview");
    if(preview.src.startsWith("blob:")) URL.revokeObjectURL(preview.src);
    preview.src=URL.createObjectURL(blob);preview.hidden=false;el("empty").hidden=true;
    const canvas=document.createElement("canvas");canvas.width=canvas.height=224;
    const ctx=canvas.getContext("2d",{willReadFrequently:true});
    ctx.imageSmoothingQuality="high";ctx.drawImage(bitmap,0,0,224,224);bitmap.close();
    const rgba=ctx.getImageData(0,0,224,224).data,rgb=new Float32Array(224*224*3);
    for(let i=0,j=0;i<rgba.length;i+=4){rgb[j++]=rgba[i];rgb[j++]=rgba[i+1];rgb[j++]=rgba[i+2];}
    const tensor=new ort.Tensor("float32",rgb,[1,224,224,3]);
    status("Checking whether this is an oil palm bunch…");
    const validator=await getValidator(), v=validator.session;
    const output=await v.run({[v.inputNames[0]]:tensor});
    const score=Number(output[v.outputNames[0]].data[0]);
    if(!Number.isFinite(score)||score<0||score>1) throw Error("Invalid validator output.");
    if(score<validator.threshold){status("Image rejected or uncertain. No ripeness grade is available.");return;}
    const model=await getGrader();
    const feeds={[model.inputNames[0]]:tensor};
    const start=performance.now(), graded=await model.run(feeds),elapsed=performance.now()-start;
    const probs=Array.from(graded[model.outputNames[0]].data);
    if(probs.length!==5||!probs.every(Number.isFinite)) throw Error("Invalid grader output.");
    if(Math.max(...probs)<0.60){status("Grade confidence is low. No ripeness grade is available.");return;}
    const best=probs.indexOf(Math.max(...probs));
    el("category").textContent=labels[best];el("confidence").textContent=(100*probs[best]).toFixed(1)+"%";
    el("latency").textContent=elapsed.toFixed(1)+" ms";el("warning").hidden=probs[best]>=.6;
    el("bars").replaceChildren();
    probs.forEach((p,i)=>{
      const row=document.createElement("div");row.className="barrow";
      const name=document.createElement("span");name.textContent=labels[i];
      const track=document.createElement("div");track.className="track";
      const fill=document.createElement("div");fill.className="fill";fill.style.width=(100*p)+"%";track.append(fill);
      const value=document.createElement("span");value.textContent=(100*p).toFixed(1)+"%";row.append(name,track,value);el("bars").append(row);
    });
    latestReport={blob,source,labels:[...labels],probabilities:probs,category:labels[best],confidence:probs[best],elapsed,timestamp:new Date().toISOString().replace("T"," ").slice(0,19)+" UTC"};
    status("Validation passed. Classification complete.");el("prediction").hidden=false;
  }catch(error){status("Classification unavailable. "+error.message);}
  finally{busy=false;}
}
function clearSelection(){
  document.querySelectorAll("[data-src]").forEach(b=>b.setAttribute("aria-pressed","false"));
}
document.querySelectorAll("[data-src]").forEach(button=>button.addEventListener("click",async()=>{
  if(busy) return;
  resetReport();clearSelection();button.setAttribute("aria-pressed","true");
  try{
    const response=await fetch(button.dataset.src);
    if(!response.ok) throw Error("Example unavailable.");
    await classify(await response.blob(),"Dataset demonstration: "+button.dataset.expected);
  }catch(e){resetReport();status(e.message);}
}));
el("clear").addEventListener("click",()=>{
  if(busy) return;
  clearSelection();el("file").value="";resetReport();
  const preview=el("preview");
  if(preview.src.startsWith("blob:")) URL.revokeObjectURL(preview.src);
  preview.removeAttribute("src");preview.hidden=true;el("empty").hidden=false;
  stopCamera();status("Waiting for an image.");
});
el("file").addEventListener("change",e=>{if(e.target.files[0]){clearSelection();classify(e.target.files[0],"Uploaded image");}});
document.querySelectorAll("[data-example]").forEach(button=>button.addEventListener("click",async()=>{
  if(busy) return;
  try{
    resetReport();clearSelection();
    const response=await fetch("./examples/"+button.dataset.example+".jpg");
    if(!response.ok) throw Error("Example unavailable.");
    await classify(await response.blob(),"Dataset training example: "+labels[Number(button.dataset.example)]);
  }catch(e){resetReport();status(e.message);}
}));
function stopCamera(){
  if(stream) stream.getTracks().forEach(t=>t.stop());
  stream=null;el("video").hidden=true;el("capture").hidden=true;el("stop").hidden=true;el("camera").hidden=false;
}
el("camera").addEventListener("click",async()=>{
  try{
    if(!navigator.mediaDevices) throw Error("Camera is unavailable in this browser.");
    stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:"environment"},audio:false});
    el("video").srcObject=stream;el("video").hidden=false;el("capture").hidden=false;el("stop").hidden=false;el("camera").hidden=true;
  }catch(error){status("Camera unavailable. You can upload an image. "+error.message);}
});
el("capture").addEventListener("click",()=>{
  const video=el("video");if(!video.videoWidth){status("Camera is still starting.");return;}
  const canvas=document.createElement("canvas");canvas.width=video.videoWidth;canvas.height=video.videoHeight;
  canvas.getContext("2d").drawImage(video,0,0);canvas.toBlob(blob=>{stopCamera();if(blob) classify(blob,"Camera capture");},"image/jpeg",.92);
});
el("stop").addEventListener("click",stopCamera);
// Compatibility for cached older pages: the current dashboard links to the full evaluation.
if(el("model")) el("model").textContent="See the technical evaluation in the project repository.";
if(el("pipeline")) el("pipeline").textContent="";


// Download only a successful result from this exact input. No image upload or server-side generation.
if(el("download-report")) el("download-report").addEventListener("click",async()=>{
  const report=latestReport,button=el("download-report"),message=el("report-status");
  if(!report||busy) return;
  button.disabled=true;message.textContent="Preparing PDF…";
  try{await PalmGradeReport.download(report);if(latestReport===report) message.textContent="PDF download requested.";}
  catch(error){if(latestReport===report) message.textContent="PDF could not be created. "+error.message;}
  finally{button.disabled=false;}
});
