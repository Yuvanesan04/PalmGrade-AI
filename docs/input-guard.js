/* Basic image-quality screening. Not a trained out-of-distribution detector. */
(function (root) {
  "use strict";
  const MIN_DIMENSION = 64;
  const MIN_CONFIDENCE = 0.60;
  function inspect(rgba, width, height) {
    if (width < MIN_DIMENSION || height < MIN_DIMENSION)
      return {ok:false, reason:"Image is too small. Use a clear photo at least 64 × 64 pixels."};
    const count = rgba.length / 4;
    if (!count) return {ok:false, reason:"Image has no readable pixels."};
    let chromatic = 0, white = 0, opaque = 0, sum = 0, squares = 0;
    for (let i=0; i<rgba.length; i+=4) {
      const a = rgba[i+3]/255;
      if (a >= .9) opaque++;
      const r=rgba[i]*a+255*(1-a), g=rgba[i+1]*a+255*(1-a), b=rgba[i+2]*a+255*(1-a);
      const lo=Math.min(r,g,b), hi=Math.max(r,g,b);
      if (hi-lo >= 18) chromatic++;
      if (lo >= 235) white++;
      const y=.299*r+.587*g+.114*b; sum+=y; squares+=y*y;
    }
    const colorFraction=chromatic/count, whiteFraction=white/count;
    const luminanceStd=Math.sqrt(Math.max(0,squares/count-(sum/count)**2));
    const stats={colorFraction,whiteFraction,luminanceStd,opaqueFraction:opaque/count};
    if (stats.opaqueFraction < .80)
      return {ok:false, stats, reason:"Image contains too much transparency. Upload an opaque colour photograph."};
    if (colorFraction < .04 || (whiteFraction >= .75 && colorFraction < .20))
      return {ok:false, stats, reason:"The image appears monochrome or document-like. Upload a colour photograph of an oil palm fruit bunch, not a diagram, chart or screenshot."};
    if (luminanceStd < 6)
      return {ok:false, stats, reason:"The image has very little visible detail. Upload a clear photograph of a fruit bunch."};
    return {ok:true, stats};
  }
  function decide(probabilities) {
    if (probabilities.length !== 5 || probabilities.some(p=>!Number.isFinite(p)||p<0||p>1)
        || Math.abs(probabilities.reduce((a,b)=>a+b,0)-1) > .01)
      throw Error("The model returned invalid class scores.");
    const score=Math.max(...probabilities), index=probabilities.indexOf(score);
    return {accepted:score>=MIN_CONFIDENCE,index,score};
  }
  const api={inspect,decide,MIN_DIMENSION,MIN_CONFIDENCE};
  if (typeof module==="object" && module.exports) module.exports=api;
  else root.PalmGradeGuard=api;
})(typeof globalThis!=="undefined"?globalThis:this);
