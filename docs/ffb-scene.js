// Procedural oil-palm specimen. Loaded only when WebGL and the CDN are available.
import * as THREE from "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js";

export function mountSpecimen(canvas, stage, reduced) {
  const renderer = new THREE.WebGLRenderer({canvas, alpha: true, antialias: true, powerPreference: "low-power"});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.setClearColor(0x000000, 0);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.28;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(33, 1, .1, 40);
  camera.position.set(0, .12, 7.4);
  camera.lookAt(0, .04, 0);
  const bunch = new THREE.Group();
  scene.add(bunch);
  let seed = 729;
  const random = () => ((seed = (1664525 * seed + 1013904223) >>> 0) / 4294967296);
  const dummy = new THREE.Object3D();
  const dark = new THREE.Color("#30151c"), red = new THREE.Color("#a83918"), amber = new THREE.Color("#e88326");
  const count = 210;
  const fruitGeometry = new THREE.SphereGeometry(1, 14, 10);
  const fruitMaterial = new THREE.MeshPhysicalMaterial({roughness: .26, metalness: .04, clearcoat: .65, clearcoatRoughness: .22});
  const fruits = new THREE.InstancedMesh(fruitGeometry, fruitMaterial, count);
  const bractGeometry = new THREE.ConeGeometry(1, 1, 5);
  const bractMaterial = new THREE.MeshStandardMaterial({color: "#513323", roughness: .88});
  const bracts = new THREE.InstancedMesh(bractGeometry, bractMaterial, count);
  const up = new THREE.Vector3(0, 1, 0);
  for (let i = 0; i < count; i++) {
    const t = (i + .5) / count;
    const angle = i * 2.39996323;
    const y = 1.15 - t * 2.42;
    const uneven = 1 + .08 * Math.sin(angle * 3 + t * 5) + .05 * Math.cos(angle * 5 - t * 3);
    const radius = Math.pow(Math.sin(Math.PI * (.12 + .83 * t)), .58) * (1 - .12 * t) * uneven;
    const radial = new THREE.Vector3(Math.cos(angle), .12, Math.sin(angle)).normalize();
    const x = Math.cos(angle) * radius, z = Math.sin(angle) * radius;
    dummy.position.set(x + (random() - .5) * .05, y + (random() - .5) * .11, z + (random() - .5) * .05);
    dummy.rotation.set((random() - .5) * .5, angle, (random() - .5) * .48);
    const size = .15 + random() * .045;
    dummy.scale.set(size, size * (1.28 + random() * .25), size * .95);
    dummy.updateMatrix();
    fruits.setMatrixAt(i, dummy.matrix);
    const color = t < .34 ? amber.clone().lerp(red, t / .34) : red.clone().lerp(dark, (t - .34) / .66);
    color.multiplyScalar(.78 + random() * .35);
    fruits.setColorAt(i, color);
    dummy.position.set(x * 1.02, y - .13, z * 1.02);
    dummy.quaternion.setFromUnitVectors(up, radial.clone().multiplyScalar(.55).add(new THREE.Vector3(0, -.8, 0)).normalize());
    dummy.scale.set(.035 + random() * .022, .27 + random() * .23, .035);
    dummy.updateMatrix();
    bracts.setMatrixAt(i, dummy.matrix);
  }
  bunch.add(bracts, fruits);
  const stalk = new THREE.Mesh(new THREE.CylinderGeometry(.14, .25, .52, 7),
    new THREE.MeshStandardMaterial({color: "#694a2c", roughness: .9}));
  stalk.position.set(-.10, 1.37, 0);
  stalk.rotation.z = .42;
  bunch.add(stalk);
  scene.add(new THREE.AmbientLight("#a7d9b2", 1.2));
  function light(color, intensity, x, y, z) {
    const l = new THREE.DirectionalLight(color, intensity);
    l.position.set(x, y, z);
    scene.add(l);
  }
  light("#ffd08a", 3.2, 3, 4, 4);
  light("#80bd98", 1.4, -4, 1, 3);
  light("#ff9b44", 2.1, 1, 2, -4);
  let scroll = 0, start = performance.now(), frame = 0, visible = true, disposed = false;
  function render(now = performance.now()) {
    frame = 0;
    if (disposed || !visible || document.hidden) return;
    bunch.rotation.y = -.45 + (reduced.matches ? 0 : (now - start) * .00024 + scroll * .55);
    bunch.rotation.x = -.10 + (reduced.matches ? 0 : scroll * .12);
    bunch.scale.setScalar(1 + (reduced.matches ? 0 : scroll * .10));
    renderer.render(scene, camera);
    stage.classList.add("is-ready");
    if (!reduced.matches) frame = requestAnimationFrame(render);
  }
  function request() {
    if (!frame && visible && !document.hidden && !disposed) frame = requestAnimationFrame(render);
  }
  function resize() {
    const width = stage.clientWidth, height = stage.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    request();
  }
  const resizeObserver = new ResizeObserver(resize);
  resizeObserver.observe(stage);
  const intersection = new IntersectionObserver(entries => {
    visible = entries[0].isIntersecting;
    if (visible) request();
    else if (frame) { cancelAnimationFrame(frame); frame = 0; }
  });
  intersection.observe(stage);
  function modeChange() {
    if (frame) cancelAnimationFrame(frame);
    frame = 0;
    request();
  }
  reduced.addEventListener("change", modeChange);
  document.addEventListener("visibilitychange", modeChange);
  canvas.addEventListener("webglcontextlost", () => {
    disposed = true;
    if (frame) cancelAnimationFrame(frame);
    stage.classList.remove("is-ready");
  });
  resize();
  return {setScroll(value) { scroll = value; if (reduced.matches) request(); }};
}
