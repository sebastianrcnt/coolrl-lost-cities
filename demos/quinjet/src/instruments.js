import * as THREE from 'three';

/**
 * Live glass-cockpit displays. Every MFD is a 2D canvas redrawn at ~15 Hz and
 * uploaded as a CanvasTexture, so the panel actually reacts to the flight
 * state instead of being a static picture of a screen.
 */

const GREEN = '#4dff9b';
const CYAN = '#63d6ff';
const AMBER = '#ffb43c';
const RED = '#ff5555';
const DIM = '#2a4a44';

function frame(ctx, w, h, title) {
  ctx.fillStyle = '#04110f';
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = DIM;
  ctx.lineWidth = 4;
  ctx.strokeRect(6, 6, w - 12, h - 12);
  if (title) {
    ctx.fillStyle = CYAN;
    ctx.font = 'bold 22px "Courier New", monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(title, 18, 14);
  }
}

/** Primary flight display: horizon, pitch ladder, speed and altitude tapes. */
function drawPFD(ctx, w, h, s) {
  const cx = w / 2;
  const cy = h / 2 + 10;
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, w, h);
  ctx.clip();

  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(-s.roll);
  const pitchPx = s.pitch * 420;
  ctx.translate(0, pitchPx);

  ctx.fillStyle = '#1d5c92';
  ctx.fillRect(-w, -h * 2, w * 2, h * 2);
  ctx.fillStyle = '#6b4a1f';
  ctx.fillRect(-w, 0, w * 2, h * 2);
  ctx.strokeStyle = '#e9f4ff';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(-w, 0);
  ctx.lineTo(w, 0);
  ctx.stroke();

  ctx.font = '16px "Courier New", monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  for (let deg = -30; deg <= 30; deg += 5) {
    if (deg === 0) continue;
    const y = -deg * (420 * Math.PI) / 180;
    const half = deg % 10 === 0 ? 52 : 26;
    ctx.strokeStyle = '#d5e6f5';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(-half, y);
    ctx.lineTo(half, y);
    ctx.stroke();
    if (deg % 10 === 0) {
      ctx.fillStyle = '#d5e6f5';
      ctx.fillText(String(Math.abs(deg)), -half - 18, y);
      ctx.fillText(String(Math.abs(deg)), half + 18, y);
    }
  }
  ctx.restore();

  // Fixed aircraft symbol.
  ctx.strokeStyle = AMBER;
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.moveTo(cx - 70, cy);
  ctx.lineTo(cx - 26, cy);
  ctx.moveTo(cx + 26, cy);
  ctx.lineTo(cx + 70, cy);
  ctx.moveTo(cx, cy - 8);
  ctx.lineTo(cx, cy + 8);
  ctx.stroke();
  ctx.restore();

  // Speed / altitude tapes.
  const tape = (x, value, label, step) => {
    ctx.fillStyle = 'rgba(0,0,0,0.55)';
    ctx.fillRect(x, 40, 96, h - 80);
    ctx.strokeStyle = DIM;
    ctx.lineWidth = 2;
    ctx.strokeRect(x, 40, 96, h - 80);
    ctx.font = '18px "Courier New", monospace';
    ctx.textAlign = 'center';
    for (let i = -4; i <= 4; i++) {
      const v = Math.round((value + i * step) / step) * step;
      const y = cy - ((v - value) / step) * 42;
      if (y < 50 || y > h - 50) continue;
      ctx.fillStyle = '#9fd7c9';
      ctx.fillText(String(v), x + 48, y);
    }
    ctx.fillStyle = GREEN;
    ctx.fillRect(x, cy - 17, 96, 34);
    ctx.fillStyle = '#04110f';
    ctx.font = 'bold 24px "Courier New", monospace';
    ctx.fillText(String(Math.round(value)), x + 48, cy);
    ctx.fillStyle = CYAN;
    ctx.font = '17px "Courier New", monospace';
    ctx.fillText(label, x + 48, 26);
  };
  tape(18, s.speed, 'KIAS', 20);
  tape(w - 114, s.altitude, 'ALT FT', 100);

  // Heading strip.
  ctx.fillStyle = 'rgba(0,0,0,0.6)';
  ctx.fillRect(120, h - 46, w - 240, 36);
  ctx.fillStyle = GREEN;
  ctx.font = 'bold 22px "Courier New", monospace';
  ctx.textAlign = 'center';
  ctx.fillText(`HDG ${String(Math.round(s.heading)).padStart(3, '0')}`, w / 2, h - 28);

  ctx.fillStyle = s.mode === 'HOVER' ? AMBER : GREEN;
  ctx.font = 'bold 20px "Courier New", monospace';
  ctx.textAlign = 'left';
  ctx.fillText(s.mode, 20, h - 30);
}

/** Tactical / navigation display with a sweeping radar. */
function drawNAV(ctx, w, h, s) {
  frame(ctx, w, h, 'TAC / NAV');
  const cx = w / 2;
  const cy = h / 2 + 14;
  const r = Math.min(w, h) * 0.38;

  ctx.strokeStyle = DIM;
  ctx.lineWidth = 2;
  for (let i = 1; i <= 3; i++) {
    ctx.beginPath();
    ctx.arc(cx, cy, (r * i) / 3, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.moveTo(cx - r, cy);
  ctx.lineTo(cx + r, cy);
  ctx.moveTo(cx, cy - r);
  ctx.lineTo(cx, cy + r);
  ctx.stroke();

  // Sweep.
  const a = s.time * 1.6;
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(a);
  const g = ctx.createLinearGradient(0, 0, r, 0);
  g.addColorStop(0, 'rgba(77,255,155,0.45)');
  g.addColorStop(1, 'rgba(77,255,155,0)');
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.arc(0, 0, r, -0.5, 0);
  ctx.closePath();
  ctx.fill();
  ctx.restore();

  // Contacts.
  const contacts = [
    [0.55, 0.9, 'F-22'],
    [0.32, 2.4, 'UNK'],
    [0.78, 4.1, 'HELO'],
    [0.45, 5.3, 'SHIELD'],
  ];
  ctx.font = '15px "Courier New", monospace';
  for (const [rad, ang, tag] of contacts) {
    const x = cx + Math.cos(ang + s.time * 0.05) * r * rad;
    const y = cy + Math.sin(ang + s.time * 0.05) * r * rad;
    ctx.fillStyle = tag === 'UNK' ? AMBER : GREEN;
    ctx.fillRect(x - 4, y - 4, 8, 8);
    ctx.fillText(tag, x + 10, y + 5);
  }

  ctx.fillStyle = CYAN;
  ctx.textAlign = 'left';
  ctx.font = '17px "Courier New", monospace';
  ctx.fillText(`RNG 40NM`, 18, h - 46);
  ctx.fillText(`GS ${Math.round(s.speed * 1.15)}`, 18, h - 24);
  ctx.textAlign = 'right';
  ctx.fillText(`TGT ${contacts.length}`, w - 18, h - 24);
}

/** Engine page: tilt angle, fan speed, nozzle temperature. */
function drawENG(ctx, w, h, s) {
  frame(ctx, w, h, 'ENGINE');
  const cx = w / 2;
  const cy = h * 0.46;
  const r = Math.min(w, h) * 0.3;

  // Tilt arc from 0 (cruise) to 90 (hover).
  ctx.strokeStyle = DIM;
  ctx.lineWidth = 16;
  ctx.beginPath();
  ctx.arc(cx, cy, r, Math.PI, Math.PI * 1.5);
  ctx.stroke();

  const t = s.tilt; // 0..1
  ctx.strokeStyle = t > 0.05 && t < 0.95 ? AMBER : GREEN;
  ctx.lineWidth = 16;
  ctx.beginPath();
  ctx.arc(cx, cy, r, Math.PI, Math.PI + (Math.PI / 2) * t);
  ctx.stroke();

  ctx.fillStyle = '#e6fff4';
  ctx.font = 'bold 40px "Courier New", monospace';
  ctx.textAlign = 'center';
  ctx.fillText(`${Math.round(t * 90)}°`, cx, cy + 14);
  ctx.fillStyle = CYAN;
  ctx.font = '17px "Courier New", monospace';
  ctx.fillText('NACELLE TILT', cx, cy + 44);

  // N1 bars per engine.
  const bar = (x, label, value, color) => {
    const bw = 44;
    const bh = h * 0.3;
    const y = h - 40;
    ctx.strokeStyle = DIM;
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y - bh, bw, bh);
    ctx.fillStyle = color;
    ctx.fillRect(x + 3, y - bh * value + 3, bw - 6, bh * value - 6);
    ctx.fillStyle = '#bfe8dc';
    ctx.font = '15px "Courier New", monospace';
    ctx.textAlign = 'center';
    ctx.fillText(label, x + bw / 2, y + 18);
    ctx.fillText(`${Math.round(value * 100)}`, x + bw / 2, y - bh - 8);
  };
  const n1 = 0.28 + s.throttle * 0.7;
  bar(w * 0.12, 'L', n1, GREEN);
  bar(w * 0.12 + 62, 'R', n1 * 0.99, GREEN);
  bar(w - w * 0.12 - 106, 'AUX', 0.2 + s.throttle * 0.4, CYAN);
  bar(w - w * 0.12 - 44, 'ARC', s.reactor, s.reactor > 0.9 ? AMBER : GREEN);
}

/** Systems page: configuration, hydraulics, fuel, caution stack. */
function drawSYS(ctx, w, h, s) {
  frame(ctx, w, h, 'SYSTEMS');
  ctx.font = '20px "Courier New", monospace';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';

  const rows = [
    ['GEAR', s.gear > 0.98 ? 'DOWN' : s.gear < 0.02 ? 'UP' : 'TRANS', s.gear > 0.02 && s.gear < 0.98],
    ['RAMP', s.ramp > 0.98 ? 'OPEN' : s.ramp < 0.02 ? 'CLOSED' : 'MOVING', s.ramp > 0.02],
    ['MODE', s.mode, s.mode === 'TRANSITION'],
    ['CLOAK', s.cloak ? 'ACTIVE' : 'OFF', s.cloak],
    ['HYD  A', '3050 PSI', false],
    ['HYD  B', '3010 PSI', false],
    ['FUEL', `${Math.round(s.fuel * 100)}%`, s.fuel < 0.2],
    ['ARC RX', `${(s.reactor * 1.21).toFixed(2)} GW`, false],
  ];
  rows.forEach(([label, value, warn], i) => {
    const y = 62 + i * 34;
    ctx.fillStyle = '#8fd8c6';
    ctx.fillText(label, 24, y);
    ctx.fillStyle = warn ? AMBER : GREEN;
    ctx.textAlign = 'right';
    ctx.fillText(value, w - 24, y);
    ctx.textAlign = 'left';
  });

  if (s.mode === 'TRANSITION') {
    ctx.fillStyle = RED;
    ctx.font = 'bold 22px "Courier New", monospace';
    ctx.textAlign = 'center';
    ctx.fillText('VTOL TRANSITION', w / 2, h - 26);
  }
}

const PAGES = { PFD: drawPFD, NAV: drawNAV, ENG: drawENG, SYS: drawSYS };

export class ScreenBank {
  constructor() {
    this.screens = [];
    this.accum = 0;
  }

  /** @returns {THREE.MeshBasicMaterial} an unlit material showing the page. */
  createScreen(page, width = 512, height = 384) {
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    const material = new THREE.MeshBasicMaterial({ map: texture, toneMapped: false });
    const screen = { canvas, ctx, texture, page, width, height };
    this.screens.push(screen);
    return material;
  }

  update(delta, state) {
    this.accum += delta;
    if (this.accum < 1 / 15) return;
    this.accum = 0;
    for (const s of this.screens) {
      PAGES[s.page](s.ctx, s.width, s.height, state);
      s.texture.needsUpdate = true;
    }
  }
}

/** Head-up display symbology projected on the combiner glass. */
export function createHudTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 512;
  const ctx = canvas.getContext('2d');
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;

  const draw = (s) => {
    ctx.clearRect(0, 0, 512, 512);
    ctx.strokeStyle = '#6dff9f';
    ctx.fillStyle = '#6dff9f';
    ctx.lineWidth = 3;
    ctx.font = '22px "Courier New", monospace';
    ctx.textBaseline = 'middle';

    // Boresight.
    ctx.beginPath();
    ctx.arc(256, 256, 14, 0, Math.PI * 2);
    ctx.moveTo(226, 256);
    ctx.lineTo(242, 256);
    ctx.moveTo(270, 256);
    ctx.lineTo(286, 256);
    ctx.stroke();

    // Flight path marker, driven by pitch/roll.
    const fx = 256 + Math.sin(s.roll) * 60;
    const fy = 256 + s.pitch * 300;
    ctx.beginPath();
    ctx.arc(fx, fy, 10, 0, Math.PI * 2);
    ctx.moveTo(fx - 24, fy);
    ctx.lineTo(fx - 10, fy);
    ctx.moveTo(fx + 10, fy);
    ctx.lineTo(fx + 24, fy);
    ctx.moveTo(fx, fy - 10);
    ctx.lineTo(fx, fy - 22);
    ctx.stroke();

    ctx.textAlign = 'right';
    ctx.fillText(String(Math.round(s.speed)), 150, 256);
    ctx.textAlign = 'left';
    ctx.fillText(String(Math.round(s.altitude)), 362, 256);
    ctx.textAlign = 'center';
    ctx.fillText(String(Math.round(s.heading)).padStart(3, '0'), 256, 90);
    ctx.fillText(s.mode, 256, 420);
    if (s.tilt > 0.02) ctx.fillText(`TILT ${Math.round(s.tilt * 90)}`, 256, 452);
    texture.needsUpdate = true;
  };

  return { texture, draw };
}
