// Client-side PDF builder. No server request, external library or hidden prediction.
(() => {
  "use strict";
  const encoder = new TextEncoder();
  const bytes = text => encoder.encode(text);
  const escape = value => String(value).replace(/[^\x20-\x7e]/g, "?").replace(/[\\()]/g, "\\$&");
  const fmt = n => Number(n).toFixed(2);
  function buildPdf(result, jpeg) {
    const {labels, probabilities, category, confidence, elapsed, source, timestamp} = result;
    if (labels.length !== 5 || probabilities.length !== 5 || !probabilities.every(p => Number.isFinite(p) && p >= 0 && p <= 1)
        || !Number.isFinite(elapsed) || !Number.isFinite(confidence)) throw Error("Invalid prediction report data.");
    const ops = [];
    const text = (x,y,size,value,bold=false) => ops.push(`BT /${bold?"F2":"F1"} ${size} Tf 1 0 0 1 ${fmt(x)} ${fmt(y)} Tm (${escape(value)}) Tj ET`);
    const rect = (x,y,w,h,color) => ops.push(`${color} rg ${fmt(x)} ${fmt(y)} ${fmt(w)} ${fmt(h)} re f`);
    const green = "0.10 0.32 0.22", ink = "0.12 0.21 0.17", muted = "0.31 0.38 0.34";
    rect(0,758,595,84,green);
    ops.push("1 1 1 rg");
    text(38,800,23,"PalmGrade AI",true);
    text(38,779,11,"Oil palm fruit ripeness - prediction report");
    ops.push(ink+" rg"); text(38,735,10,"Generated: "+timestamp);
    ops.push(muted+" rg"); text(38,719,10,"Input: "+source.slice(0,85));
    // Preserve aspect ratio; constrain the source image to a fixed area.
    const scale = Math.min(245/jpeg.width,203/jpeg.height);
    const w=jpeg.width*scale,h=jpeg.height*scale;
    rect(38,484,251,221,"0.94 0.96 0.94");
    ops.push(`q ${fmt(w)} 0 0 ${fmt(h)} ${fmt(38+(251-w)/2)} ${fmt(484+(221-h)/2)} cm /Img Do Q`);
    rect(304,484,253,221,"0.94 0.96 0.94");
    ops.push(muted+" rg"); text(319,680,10,"PREDICTED RIPENESS",true);
    ops.push(green+" rg"); text(319,652,category.length>15?20:24,category,true);
    ops.push(muted+" rg"); text(319,615,11,"Confidence");
    ops.push(ink+" rg"); text(319,591,20,(100*confidence).toFixed(1)+"%",true);
    ops.push(muted+" rg"); text(319,557,11,"Grader inference time");
    ops.push(ink+" rg"); text(319,533,18,elapsed.toFixed(1)+" ms",true);
    ops.push(ink+" rg"); text(38,456,15,"Class probabilities",true);
    labels.forEach((label,i)=>{
      const y=421-i*44,p=probabilities[i];
      ops.push(ink+" rg");text(38,y,11,label);
      rect(175,y-2,300,9,"0.88 0.92 0.88");
      rect(175,y-2,300*p,9,i===labels.indexOf(category)?green:"0.32 0.55 0.39");
      ops.push(ink+" rg");text(487,y,11,(100*p).toFixed(1)+"%");
    });
    rect(38,142,519,74,"0.95 0.96 0.95");
    ops.push(ink+" rg");text(50,194,10,"Model: ResNet50 (after MobileNetV2 input validation)",true);
    text(50,177,10,"Grader time excludes validation, model loading and image preparation.");
    text(50,160,10,"Scores are model estimates; review uncertain grades manually.");
    if(source.startsWith("Dataset")) {ops.push(muted+" rg");text(38,121,9,"Dataset image: Kamal et al. (2024), Mendeley Data v1, CC BY 4.0.");}
    ops.push(muted+" rg");text(38,46,9,"PalmGrade AI | IMJ41203 | Generated locally in the browser");
    const content=bytes(ops.join("\n")+"\n");
    const stream=(data,dict="")=>[bytes(`<< /Length ${data.length} ${dict} >>\nstream\n`),data,bytes("\nendstream")];
    const objects=[
      [bytes("<< /Type /Catalog /Pages 2 0 R >>")],
      [bytes("<< /Type /Pages /Kids [3 0 R] /Count 1 >>")],
      [bytes("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> /XObject << /Img 7 0 R >> >> /Contents 6 0 R >>")],
      [bytes("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")],
      [bytes("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")],
      stream(content),
      stream(jpeg.data,`/Type /XObject /Subtype /Image /Width ${jpeg.width} /Height ${jpeg.height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode`)
    ];
    const parts=[bytes("%PDF-1.4\n"),new Uint8Array([37,226,227,207,211,10])], offsets=[0];
    let len=parts.reduce((n,p)=>n+p.length,0);
    function add(part){parts.push(part);len+=part.length;}
    objects.forEach((object,i)=>{
      offsets.push(len);add(bytes(`${i+1} 0 obj\n`));object.forEach(add);add(bytes("\nendobj\n"));
    });
    const xref=len;
    add(bytes(`xref\n0 ${offsets.length}\n0000000000 65535 f \n`+
      offsets.slice(1).map(offset=>String(offset).padStart(10,"0")+" 00000 n \n").join("")+
      `trailer\n<< /Size ${offsets.length} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`));
    return new Blob(parts,{type:"application/pdf"});
  }
  async function download(result) {
    const bitmap=await createImageBitmap(result.blob);
    const maxSide=1000,scale=Math.min(1,maxSide/Math.max(bitmap.width,bitmap.height));
    const canvas=document.createElement("canvas");
    canvas.width=Math.max(1,Math.round(bitmap.width*scale));
    canvas.height=Math.max(1,Math.round(bitmap.height*scale));
    const context=canvas.getContext("2d",{alpha:false});
    try {context.fillStyle="#fff";context.fillRect(0,0,canvas.width,canvas.height);context.drawImage(bitmap,0,0,canvas.width,canvas.height);}
    finally {bitmap.close();}
    const jpg=await new Promise((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(Error("Image export failed.")),"image/jpeg",.9));
    const pdf=buildPdf(result,{width:canvas.width,height:canvas.height,data:new Uint8Array(await jpg.arrayBuffer())});
    const url=URL.createObjectURL(pdf), link=document.createElement("a");
    link.href=url;link.download="PalmGrade_Prediction_"+new Date().toISOString().replace(/[:.]/g,"-")+".pdf";
    document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),60000);
  }
  globalThis.PalmGradeReport=Object.freeze({buildPdf,download});
})();
