import * as THREE from 'three';
import { Quinjet } from './quinjet.js';
import { FlightDirector } from './flight.js';
import { buildEnvironment } from './environment.js';
import { CameraRig } from './cameras.js';

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 0.1, 2000);
camera.position.set(24, 12, 30);

const env = buildEnvironment(scene, renderer);
const jet = new Quinjet();
scene.add(jet.root);

const flight = new FlightDirector(jet);
const rig = new CameraRig(camera, renderer.domElement, jet);
rig.setMode('orbit');

// ---------------------------------------------------------------- UI wiring
const $ = (id) => document.getElementById(id);
const modeButtons = [...document.querySelectorAll('#modes button')];
const camRow = $('cams');
const sliders = { tilt: $('tilt'), throttle: $('throttle') };
const dragging = { tilt: false, throttle: false };

for (const [key, preset] of Object.entries(CameraRig.presets)) {
  const btn = document.createElement('button');
  btn.textContent = preset.label;
  btn.dataset.cam = key;
  btn.addEventListener('click', () => {
    rig.setMode(key);
    syncCamButtons();
  });
  camRow.appendChild(btn);
}

function syncCamButtons() {
  for (const btn of camRow.children) btn.classList.toggle('active', btn.dataset.cam === rig.mode);
}
syncCamButtons();

for (const btn of modeButtons) {
  btn.addEventListener('click', () => {
    flight.setMode(btn.dataset.mode);
    flight.autoDemo = false;
    $('btnDemo').classList.remove('active');
  });
}

$('btnVtol').addEventListener('click', () => flight.toggleVtol());
$('btnGear').addEventListener('click', () => flight.toggleGear());
$('btnRamp').addEventListener('click', () => flight.toggleRamp());
$('btnCloak').addEventListener('click', () => flight.toggleCloak());
$('btnNight').addEventListener('click', () => {
  env.setNight(!env.state.night);
  $('btnNight').classList.toggle('active', env.state.night);
});
$('btnDemo').addEventListener('click', () => {
  flight.autoDemo = !flight.autoDemo;
  flight.demoTimer = 0;
  $('btnDemo').classList.toggle('active', flight.autoDemo);
});

for (const [key, el] of Object.entries(sliders)) {
  el.addEventListener('pointerdown', () => (dragging[key] = true));
  window.addEventListener('pointerup', () => (dragging[key] = false));
  el.addEventListener('input', () => {
    flight.overrides[key] = Number(el.value) / 100;
    flight.autoDemo = false;
    $('btnDemo').classList.remove('active');
  });
}

window.addEventListener('keydown', (e) => {
  if (e.repeat) return;
  const camKeys = Object.keys(CameraRig.presets);
  const num = Number(e.key);
  if (num >= 1 && num <= camKeys.length) {
    rig.setMode(camKeys[num - 1]);
    syncCamButtons();
    return;
  }
  switch (e.key.toLowerCase()) {
    case 'v': flight.toggleVtol(); break;
    case 'g': flight.toggleGear(); break;
    case 'r': flight.toggleRamp(); break;
    case 'c': flight.toggleCloak(); break;
    case 'h': flight.setMode('HOVER'); break;
    case 'f': flight.setMode('CRUISE'); break;
    case 'l': flight.setMode('PARKED'); break;
    case 'n':
      env.setNight(!env.state.night);
      $('btnNight').classList.toggle('active', env.state.night);
      break;
    case 'p':
      flight.autoDemo = !flight.autoDemo;
      flight.demoTimer = 0;
      $('btnDemo').classList.toggle('active', flight.autoDemo);
      break;
    default:
      break;
  }
});

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// --------------------------------------------------------------- HUD readout
const tele = {
  badge: $('modeBadge'),
  tilt: $('tTilt'),
  speed: $('tSpeed'),
  alt: $('tAlt'),
  hdg: $('tHdg'),
  thr: $('tThr'),
  gear: $('tGear'),
  ramp: $('tRamp'),
  cloak: $('tCloak'),
  arc: $('tArc'),
  fps: $('tFps'),
};

let fpsAccum = 0;
let fpsFrames = 0;
let uiAccum = 0;

function updateUi(delta) {
  uiAccum += delta;
  fpsAccum += delta;
  fpsFrames += 1;
  if (uiAccum < 0.12) return;
  uiAccum = 0;

  const s = jet.state;
  tele.badge.textContent = s.mode;
  tele.badge.classList.toggle('transition', s.mode === 'TRANSITION');
  tele.tilt.textContent = `${Math.round(s.tilt * 90)}°`;
  tele.speed.textContent = `${Math.round(s.speed)} kt`;
  tele.alt.textContent = `${Math.round(s.altitude)} ft`;
  tele.hdg.textContent = String(Math.round(s.heading)).padStart(3, '0');
  tele.thr.textContent = `${Math.round(s.throttle * 100)}%`;
  tele.gear.textContent = s.gear > 0.98 ? 'DOWN' : s.gear < 0.02 ? 'UP' : 'TRANSIT';
  tele.ramp.textContent = s.ramp > 0.98 ? 'OPEN' : s.ramp < 0.02 ? 'CLOSED' : 'MOVING';
  tele.cloak.textContent = s.cloak > 0.5 ? 'ACTIVE' : 'OFF';
  tele.arc.textContent = `${(s.reactor * 1.21).toFixed(2)} GW`;
  if (fpsAccum > 0.5) {
    tele.fps.textContent = Math.round(fpsFrames / fpsAccum);
    fpsAccum = 0;
    fpsFrames = 0;
  }

  for (const btn of modeButtons) btn.classList.toggle('active', btn.dataset.mode === flight.mode);
  $('btnGear').classList.toggle('active', s.gear > 0.5);
  $('btnRamp').classList.toggle('active', s.ramp > 0.5);
  $('btnCloak').classList.toggle('active', s.cloak > 0.5);
  $('btnVtol').classList.toggle('active', s.mode === 'TRANSITION');

  if (!dragging.tilt) sliders.tilt.value = String(Math.round(s.tilt * 100));
  if (!dragging.throttle) sliders.throttle.value = String(Math.round(s.throttle * 100));
  $('tiltVal').textContent = `${Math.round(s.tilt * 90)}°`;
  $('thrVal').textContent = `${Math.round(s.throttle * 100)}%`;
}

// --------------------------------------------------------------------- Loop
const clock = new THREE.Clock();

function animate() {
  const delta = Math.min(clock.getDelta(), 0.05);
  flight.update(delta);
  jet.update(delta);
  env.update(delta, flight.altitude);
  rig.update(delta);
  updateUi(delta);
  renderer.render(scene, camera);
}
renderer.setAnimationLoop(animate);

// Give the first frame a chance to compile shaders before revealing the scene.
requestAnimationFrame(() => {
  const loading = document.getElementById('loading');
  loading.style.opacity = '0';
  setTimeout(() => loading.remove(), 700);
});

// Handy for poking at the model from the console.
window.quinjet = { jet, flight, rig, env, scene, renderer, camera, THREE };
