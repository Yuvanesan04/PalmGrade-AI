/* Pointer and scroll affect scenery only. The dashboard cards stay still. */
(() => {
  const scene = document.querySelector(".palm-backdrop");
  const hero = document.querySelector(".palm-art");
  if (!scene || !hero) return;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let frame = 0, pointer = null;
  const clamp = (n, min, max) => Math.max(min, Math.min(max, n));

  function update() {
    frame = 0;
    if (reduced.matches) return;
    const scroll = clamp(window.scrollY / 260, 0, 1);
    hero.style.setProperty("--hero-scroll-angle", (scroll * 26).toFixed(2) + "deg");
    hero.style.setProperty("--hero-scroll-scale", (1 + scroll * .16).toFixed(3));
    scene.style.setProperty("--scene-scroll", (-scroll * 18).toFixed(1) + "px");
    if (pointer) {
      const x = clamp(pointer.x / innerWidth * 2 - 1, -1, 1);
      const y = clamp(pointer.y / innerHeight * 2 - 1, -1, 1);
      scene.style.setProperty("--scene-x", (x * 12).toFixed(1) + "px");
      scene.style.setProperty("--scene-y", (y * 8).toFixed(1) + "px");
      scene.style.setProperty("--glow-x", (pointer.x - 110).toFixed(1) + "px");
      scene.style.setProperty("--glow-y", (pointer.y - 110).toFixed(1) + "px");
      scene.classList.add("pointer-present");
    }
  }
  function schedule() {
    if (!reduced.matches && !frame) frame = requestAnimationFrame(update);
  }
  function clearPointer() {
    pointer = null;
    scene.classList.remove("pointer-present");
    scene.style.removeProperty("--scene-x");
    scene.style.removeProperty("--scene-y");
  }
  window.addEventListener("pointermove", event => {
    if (event.pointerType !== "mouse" || reduced.matches) return;
    pointer = {x: event.clientX, y: event.clientY};
    schedule();
  }, {passive: true});
  document.documentElement.addEventListener("pointerleave", clearPointer);
  window.addEventListener("blur", clearPointer);
  window.addEventListener("scroll", schedule, {passive: true});
  window.addEventListener("resize", schedule, {passive: true});
  reduced.addEventListener("change", () => {
    if (frame) cancelAnimationFrame(frame);
    frame = 0;
    clearPointer();
    schedule();
  });
  schedule();
})();
