const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const atmosphere = document.querySelector(".observatory-atmosphere");
const stage = document.querySelector(".specimen-stage");
let specimen = null, frame = 0, pointer = null;
const clamp = n => Math.max(-1, Math.min(1, n));

// Move only the decorative specimen. Its original slot keeps the hero layout stable.
const slot = document.querySelector(".specimen-stage-slot");
let travelling = false, travelFrame = 0, travelTime = 0, smoothScroll = 0, anchor = null, travelDistance = 1;
const unit = n => Math.max(0, Math.min(1, n));
function measureTravel() {
  if (!slot || !stage) return;
  const rect = slot.getBoundingClientRect();
  anchor = {x: rect.left, y: rect.top + scrollY, width: rect.width, height: rect.height};
  travelDistance = Math.max(1, Math.min(620, innerHeight * .72, document.documentElement.scrollHeight - innerHeight));
  if (travelling) {
    stage.style.setProperty("--travel-width", rect.width + "px");
    stage.style.setProperty("--travel-height", rect.height + "px");
  }
}
function drawTravel(time) {
  travelFrame = 0;
  if (!travelling || !anchor) return;
  const dt = travelTime ? Math.min(40, time - travelTime) : 16;
  travelTime = time;
  smoothScroll += (scrollY - smoothScroll) * (1 - Math.exp(-dt / 120));
  if (Math.abs(scrollY - smoothScroll) < .2) smoothScroll = scrollY;
  const p = unit(smoothScroll / travelDistance);
  const ease = p * p * (3 - 2 * p);
  const gutter = Math.max(0, (innerWidth - Math.min(1120, innerWidth * .92)) / 2);
  const endScale = Math.min(.55, Math.max(.22, (gutter >= 90 ? gutter - 16 : 76) / anchor.width));
  const scale = 1 + .20 * Math.sin(Math.PI * p) - (1 - endScale) * ease;
  const endWidth = anchor.width * endScale;
  const right = gutter >= 90 ? Math.max(8, (gutter - endWidth) / 2) : 8;
  const endX = innerWidth - endWidth - right;
  const endY = Math.max(8, innerHeight - anchor.height * endScale - 18);
  const startY = Math.max(8, anchor.y - smoothScroll);
  stage.style.setProperty("--travel-x", (anchor.x + (endX - anchor.x) * ease).toFixed(2) + "px");
  stage.style.setProperty("--travel-y", (startY + (endY - startY) * ease).toFixed(2) + "px");
  stage.style.setProperty("--travel-scale", scale.toFixed(4));
  stage.style.setProperty("--travel-opacity", (gutter < 90 ? 1 - .22 * ease : 1).toFixed(3));
  if (smoothScroll !== scrollY) travelFrame = requestAnimationFrame(drawTravel);
  else travelTime = 0;
}
function scheduleTravel() {
  if (travelling && !travelFrame) travelFrame = requestAnimationFrame(drawTravel);
}
function setTravelMode() {
  if (!stage || !slot) return;
  if (reduced.matches) {
    travelling = false;
    if (travelFrame) cancelAnimationFrame(travelFrame);
    travelFrame = 0;
    travelTime = 0;
    stage.classList.remove("is-travelling");
    stage.removeAttribute("style");
    slot.append(stage);
  } else if (!travelling) {
    measureTravel();
    smoothScroll = scrollY;
    travelling = true;
    document.body.append(stage);
    stage.classList.add("is-travelling");
    measureTravel();
    scheduleTravel();
  }
}
setTravelMode();
if (slot && stage) {
  const layoutObserver = new ResizeObserver(() => { measureTravel(); scheduleTravel(); });
  layoutObserver.observe(slot);
  layoutObserver.observe(document.body);
  window.addEventListener("scroll", scheduleTravel, {passive: true});
  window.addEventListener("resize", () => { measureTravel(); scheduleTravel(); }, {passive: true});
  reduced.addEventListener("change", setTravelMode);
}

function update() {
  frame = 0;
  if (reduced.matches) return;
  const x = pointer ? clamp(pointer.x / innerWidth * 2 - 1) : 0;
  const y = pointer ? clamp(pointer.y / innerHeight * 2 - 1) : 0;
  for (const [layer, amount] of [["far", 5], ["near", 13], ["light", 8]]) {
    atmosphere.style.setProperty("--" + layer + "-x", (x * amount).toFixed(1) + "px");
    atmosphere.style.setProperty("--" + layer + "-y", (y * amount * .55).toFixed(1) + "px");
  }
  specimen?.setScroll(Math.max(0, Math.min(1, scrollY / 320)));
}
function schedule() {
  if (!reduced.matches && !frame) frame = requestAnimationFrame(update);
}
window.addEventListener("pointermove", event => {
  if (event.pointerType !== "mouse" || reduced.matches) return;
  pointer = {x: event.clientX, y: event.clientY};
  schedule();
}, {passive: true});
function clearPointer() { pointer = null; schedule(); }
document.documentElement.addEventListener("pointerleave", clearPointer);
window.addEventListener("blur", clearPointer);
window.addEventListener("scroll", schedule, {passive: true});
window.addEventListener("resize", schedule, {passive: true});
reduced.addEventListener("change", () => {
  if (frame) cancelAnimationFrame(frame);
  frame = 0;
  pointer = null;
  atmosphere.removeAttribute("style");
  if (!reduced.matches) schedule();
});
schedule();

// The illustration remains visible if WebGL or the optional Three.js CDN fails.
if (stage && "WebGLRenderingContext" in window) {
  import("./ffb-scene.js?v=4").then(({mountSpecimen}) => {
    specimen = mountSpecimen(stage.querySelector("canvas"), stage, reduced);
    schedule();
  }).catch(() => stage.classList.remove("is-ready"));
}

const upload = document.querySelector(".upload");
const file = document.getElementById("file");
if (upload && file) {
  upload.addEventListener("keydown", event => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      file.click();
    }
  });
  for (const type of ["dragenter", "dragover"]) upload.addEventListener(type, event => {
    event.preventDefault();
    upload.classList.add("is-dragging");
  });
  for (const type of ["dragleave", "drop"]) upload.addEventListener(type, event => {
    event.preventDefault();
    upload.classList.remove("is-dragging");
  });
  upload.addEventListener("drop", event => {
    const files = event.dataTransfer?.files;
    if (!files?.length) return;
    try {
      const transfer = new DataTransfer();
      transfer.items.add(files[0]);
      file.files = transfer.files;
      file.dispatchEvent(new Event("change", {bubbles: true}));
    } catch { /* Native file picker remains available. */ }
  });
}
const preview = document.getElementById("preview");
if (preview) new MutationObserver(() => {
  preview.classList.remove("is-revealing");
  if (preview.hasAttribute("src") && !reduced.matches) {
    // Restart only the decorative fade when the selected image changes.
    requestAnimationFrame(() => preview.classList.add("is-revealing"));
  }
}).observe(preview, {attributes: true, attributeFilter: ["src"]});
