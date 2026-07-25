import * as THREE from 'three';

/**
 * Every texture in the demo is drawn procedurally on a canvas, so the whole
 * thing stays a single self-contained package with no binary assets.
 */

function canvas(size, draw) {
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  draw(ctx, size);
  return c;
}

function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/** Radar-absorbent panelling: tonal plates, recessed panel lines, rivet rows. */
function panelCanvas(size, base, opts = {}) {
  const { cells = 9, rivets = true, wear = 0.5 } = opts;
  return canvas(size, (ctx) => {
    const rand = rng(opts.seed ?? 1337);
    ctx.fillStyle = base;
    ctx.fillRect(0, 0, size, size);

    // Tonal plates.
    const step = size / cells;
    for (let x = 0; x < cells; x++) {
      for (let y = 0; y < cells; y++) {
        const shade = (rand() - 0.5) * 26 * wear;
        ctx.fillStyle = `rgba(${shade > 0 ? 255 : 0},${shade > 0 ? 255 : 0},${shade > 0 ? 255 : 0},${Math.abs(shade) / 255})`;
        ctx.fillRect(x * step, y * step, step, step);
      }
    }

    // Panel lines.
    ctx.strokeStyle = 'rgba(0,0,0,0.55)';
    ctx.lineWidth = Math.max(1, size / 512);
    for (let i = 0; i <= cells; i++) {
      const p = i * step;
      ctx.beginPath();
      ctx.moveTo(p, 0);
      ctx.lineTo(p, size);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, p);
      ctx.lineTo(size, p);
      ctx.stroke();
    }

    // Sub-panels: a few larger access hatches with a lighter seal line.
    for (let i = 0; i < cells * 2; i++) {
      const x = Math.floor(rand() * cells) * step;
      const y = Math.floor(rand() * cells) * step;
      const w = step * (1 + Math.floor(rand() * 2));
      const h = step * (1 + Math.floor(rand() * 2));
      ctx.strokeStyle = 'rgba(0,0,0,0.4)';
      ctx.strokeRect(x + step * 0.18, y + step * 0.18, w - step * 0.36, h - step * 0.36);
    }

    if (rivets) {
      ctx.fillStyle = 'rgba(0,0,0,0.32)';
      const spacing = step / 7;
      for (let i = 0; i <= cells; i++) {
        for (let p = spacing; p < size; p += spacing) {
          ctx.fillRect(i * step - 0.5, p, 1.4, 1.4);
          ctx.fillRect(p, i * step - 0.5, 1.4, 1.4);
        }
      }
    }
  });
}

function makeTexture(c, repeat = 1) {
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeat, repeat);
  tex.anisotropy = 8;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** Grayscale copy of the panel map, reused as a bump map for panel-line relief. */
function bumpFrom(c) {
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = 4;
  return tex;
}

export function createMaterials() {
  const hullCanvas = panelCanvas(1024, '#565d66', { cells: 10, seed: 7 });
  const hullMap = makeTexture(hullCanvas);
  const hullBump = bumpFrom(hullCanvas);

  const darkCanvas = panelCanvas(512, '#3a4048', { cells: 7, seed: 21, wear: 0.35 });
  const darkMap = makeTexture(darkCanvas);

  const hull = new THREE.MeshStandardMaterial({
    color: 0xb4bcc6,
    map: hullMap,
    bumpMap: hullBump,
    bumpScale: 0.35,
    metalness: 0.82,
    roughness: 0.46,
    flatShading: true,
  });

  const hullSmooth = hull.clone();
  hullSmooth.flatShading = false;

  const hullDark = new THREE.MeshStandardMaterial({
    color: 0x8c949e,
    map: darkMap,
    metalness: 0.85,
    roughness: 0.38,
    flatShading: true,
  });

  const trim = new THREE.MeshStandardMaterial({
    color: 0x424a53,
    metalness: 0.9,
    roughness: 0.32,
    flatShading: true,
  });

  const rubber = new THREE.MeshStandardMaterial({ color: 0x14171a, metalness: 0.1, roughness: 0.9 });
  const steel = new THREE.MeshStandardMaterial({ color: 0xb9c0c8, metalness: 1, roughness: 0.22 });
  const chrome = new THREE.MeshStandardMaterial({ color: 0xdfe5ea, metalness: 1, roughness: 0.08 });

  // Tinted canopy glass. Deliberately NOT using `transmission`: it forces an
  // extra full-scene render pass every frame, and a clearcoated transparent
  // material reads the same on a dark armoured canopy for a fraction of the
  // cost.
  const glass = new THREE.MeshPhysicalMaterial({
    color: 0x121d27,
    metalness: 0.15,
    roughness: 0.06,
    clearcoat: 1,
    clearcoatRoughness: 0.04,
    transparent: true,
    opacity: 0.42,
    side: THREE.DoubleSide,
    envMapIntensity: 2.2,
  });

  const cabin = new THREE.MeshStandardMaterial({ color: 0x4b535d, metalness: 0.35, roughness: 0.72 });
  const seatFabric = new THREE.MeshStandardMaterial({ color: 0x33383f, metalness: 0.05, roughness: 0.95 });
  const harness = new THREE.MeshStandardMaterial({ color: 0x4a4f38, metalness: 0.05, roughness: 0.95 });
  const panelPlastic = new THREE.MeshStandardMaterial({ color: 0x2b3037, metalness: 0.2, roughness: 0.65 });

  const engineHot = new THREE.MeshStandardMaterial({
    color: 0x2a2d31,
    metalness: 1,
    roughness: 0.28,
    emissive: 0x140703,
    flatShading: true,
  });

  const emissive = (hex, intensity = 3) =>
    new THREE.MeshStandardMaterial({
      color: 0x000000,
      emissive: hex,
      emissiveIntensity: intensity,
      roughness: 1,
      metalness: 0,
    });

  return {
    hull,
    hullSmooth,
    hullDark,
    trim,
    rubber,
    steel,
    chrome,
    glass,
    cabin,
    seatFabric,
    harness,
    panelPlastic,
    engineHot,
    navRed: emissive(0xff2a2a, 4),
    navGreen: emissive(0x2fff62, 4),
    navWhite: emissive(0xffffff, 5),
    cabinLight: emissive(0x7fc8ff, 1.6),
    bayLight: emissive(0xff5b3a, 2.2),
    thrustCore: emissive(0x9fd8ff, 6),
    emissive,
  };
}

/** Additive, soft-edged plume sprite for the engine exhaust cones. */
export function plumeTexture() {
  const c = canvas(256, (ctx, size) => {
    const g = ctx.createLinearGradient(0, 0, 0, size);
    g.addColorStop(0, 'rgba(210,240,255,0.95)');
    g.addColorStop(0.25, 'rgba(120,190,255,0.6)');
    g.addColorStop(0.7, 'rgba(60,120,220,0.18)');
    g.addColorStop(1, 'rgba(20,40,90,0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, size, size);
    // Soften the edges across the cone circumference.
    const edge = ctx.createLinearGradient(0, 0, size, 0);
    edge.addColorStop(0, 'rgba(0,0,0,1)');
    edge.addColorStop(0.5, 'rgba(0,0,0,0)');
    edge.addColorStop(1, 'rgba(0,0,0,1)');
    ctx.globalCompositeOperation = 'destination-out';
    ctx.fillStyle = edge;
    ctx.fillRect(0, 0, size, size);
  });
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** Soft radial glow used for nav lights and the exhaust bloom. */
export function glowTexture() {
  const c = canvas(128, (ctx, size) => {
    const g = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
    g.addColorStop(0, 'rgba(255,255,255,1)');
    g.addColorStop(0.25, 'rgba(255,255,255,0.55)');
    g.addColorStop(1, 'rgba(255,255,255,0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, size, size);
  });
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** The Avengers "A" roundel, stencilled on the tail fins and the wing gloves. */
export function insigniaTexture() {
  const c = canvas(256, (ctx, size) => {
    ctx.clearRect(0, 0, size, size);
    const cx = size / 2;
    const cy = size / 2;
    ctx.strokeStyle = '#d8dde2';
    ctx.lineWidth = size * 0.055;
    ctx.beginPath();
    ctx.arc(cx, cy, size * 0.36, Math.PI * 0.22, Math.PI * 2.6);
    ctx.stroke();

    // The "A" with the arrow crossbar.
    ctx.lineWidth = size * 0.075;
    ctx.lineCap = 'butt';
    ctx.beginPath();
    ctx.moveTo(cx - size * 0.19, cy + size * 0.26);
    ctx.lineTo(cx, cy - size * 0.3);
    ctx.lineTo(cx + size * 0.19, cy + size * 0.26);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(cx - size * 0.13, cy + size * 0.05);
    ctx.lineTo(cx + size * 0.3, cy + size * 0.05);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(cx + size * 0.3, cy + size * 0.05);
    ctx.lineTo(cx + size * 0.19, cy - size * 0.05);
    ctx.lineTo(cx + size * 0.19, cy + size * 0.15);
    ctx.closePath();
    ctx.fillStyle = '#d8dde2';
    ctx.fill();
  });
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** Stencilled serial / warning text, e.g. "QUINJET 03" or "RESCUE". */
export function stencilTexture(text, opts = {}) {
  const { color = '#c8ced4', width = 512, height = 128, font = 'bold 78px "Arial Narrow", Arial, sans-serif' } = opts;
  const c = document.createElement('canvas');
  c.width = width;
  c.height = height;
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, width, height);
  ctx.font = font;
  ctx.fillStyle = color;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, width / 2, height / 2 + 4);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** Metal floor grating for the cockpit deck and the cargo bay. */
export function gratingTexture(repeat = 6) {
  const c = canvas(256, (ctx, size) => {
    ctx.fillStyle = '#20242a';
    ctx.fillRect(0, 0, size, size);
    ctx.strokeStyle = '#3b424a';
    ctx.lineWidth = 6;
    for (let i = 0; i < 6; i++) {
      const p = (i / 6) * size;
      ctx.strokeRect(p + 4, 4, size / 6 - 8, size - 8);
    }
    ctx.fillStyle = 'rgba(0,0,0,0.5)';
    for (let x = 12; x < size; x += 24) {
      for (let y = 12; y < size; y += 24) {
        ctx.beginPath();
        ctx.arc(x, y, 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  });
  return makeTexture(c, repeat);
}
