/* Native dropdown motion. Cards remain stationary. */
(() => {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  // Keep native details/summary semantics and keyboard activation.
  for (const details of document.querySelectorAll(".examples")) {
    const summary = details.querySelector("summary");
    const grid = details.querySelector(".example-grid");
    if (!summary || !grid) continue;
    let timer = 0;
    function finishClose() {
      clearTimeout(timer);
      timer = 0;
      details.open = false;
      details.classList.remove("is-closing");
      grid.inert = false;
    }
    summary.addEventListener("click", event => {
      if (details.classList.contains("is-closing")) {
        event.preventDefault();
        clearTimeout(timer);
        details.classList.remove("is-closing");
        grid.inert = false;
      } else if (details.open && !reduced.matches) {
        event.preventDefault();
        details.classList.add("is-closing");
        grid.inert = true;
        timer = setTimeout(finishClose, 220);
      }
    });
    grid.addEventListener("animationend", event => {
      if (event.animationName === "dropdown-out" && details.classList.contains("is-closing")) finishClose();
    });
    reduced.addEventListener("change", () => {
      if (reduced.matches && details.classList.contains("is-closing")) finishClose();
    });
    details.addEventListener("toggle", () => {
      if (!details.open) {
        clearTimeout(timer);
        details.classList.remove("is-closing");
        grid.inert = false;
      }
    });
  }
})();
