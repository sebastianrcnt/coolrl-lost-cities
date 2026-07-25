import * as THREE from 'three';
import { loftRings, transformed, chamferBox } from '../geometry.js';
import { gratingTexture, stencilTexture } from '../materials.js';
import { stationAt, apertureHalfWidth } from './fuselage.js';
import { createHudTexture } from '../instruments.js';

/**
 * Flight deck: canopy shell, frames, and a fully modelled two-seat cockpit
 * (seats, pedestal, main panel with live MFDs, yokes, pedals, overhead panel).
 *
 * Deck plane sits at y = -0.15, crew stations face +Z.
 */

const DECK_Y = -0.15;

// (z, half width, centre height, section height)
const CANOPY_STATIONS = [
  { z: 8.75, w: 0.35, cy: 0.3, h: 0.22 },
  { z: 8.3, w: 0.68, cy: 0.42, h: 0.42 },
  { z: 7.7, w: 1.05, cy: 0.6, h: 0.62 },
  { z: 6.9, w: 1.35, cy: 0.82, h: 0.76 },
  { z: 6.0, w: 1.52, cy: 1.0, h: 0.8 },
  { z: 5.0, w: 1.58, cy: 1.12, h: 0.76 },
  { z: 4.3, w: 1.5, cy: 1.18, h: 0.62 },
];

function canopyRing(s) {
  const bottom = s.cy - s.h / 2;
  const top = s.cy + s.h / 2;
  return [
    [s.w, bottom, s.z],
    [s.w * 0.93, s.cy + s.h * 0.06, s.z],
    [s.w * 0.48, top, s.z],
    [-s.w * 0.48, top, s.z],
    [-s.w * 0.93, s.cy + s.h * 0.06, s.z],
    [-s.w, bottom, s.z],
  ];
}

/** Box strut between two points -- used for canopy frames and small structure. */
export function bar(a, b, thickness, material) {
  const from = new THREE.Vector3(...a);
  const to = new THREE.Vector3(...b);
  const dir = new THREE.Vector3().subVectors(to, from);
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(thickness, thickness, dir.length()), material);
  mesh.position.copy(from).addScaledVector(dir, 0.5);
  mesh.lookAt(to);
  return mesh;
}

export function buildCanopy(mats) {
  const group = new THREE.Group();
  group.name = 'canopy';

  const rings = CANOPY_STATIONS.map(canopyRing);
  const glass = new THREE.Mesh(loftRings(rings, { capStart: false, capEnd: false }), mats.glass);
  glass.renderOrder = 2;
  group.add(glass);

  // Longitudinal frames along the two hard edges of the canopy.
  for (const idx of [1, 2]) {
    for (let i = 0; i < rings.length - 1; i++) {
      for (const mirror of [idx, rings[0].length - 1 - idx]) {
        group.add(bar(rings[i][mirror], rings[i + 1][mirror], 0.075, mats.trim));
      }
    }
  }

  // Lateral hoops at three stations.
  for (const idx of [1, 3, 5]) {
    const r = rings[idx];
    for (let i = 0; i < r.length - 1; i++) {
      group.add(bar(r[i], r[i + 1], 0.07, mats.trim));
    }
  }

  // Windshield centre post.
  for (let i = 0; i < 3; i++) {
    const a = rings[i];
    const b = rings[i + 1];
    const top = (r) => [0, r[2][1], r[2][2]];
    group.add(bar(top(a), top(b), 0.07, mats.trim));
  }

  // Sill rails where the glass meets the hull.
  for (const side of [1, -1]) {
    const idx = side > 0 ? 0 : 5;
    for (let i = 0; i < rings.length - 1; i++) {
      group.add(bar(rings[i][idx], rings[i + 1][idx], 0.09, mats.hullDark));
    }
  }

  return group;
}

function buildSeat(mats) {
  const seat = new THREE.Group();

  const rail = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.08, 0.9), mats.trim);
  rail.position.y = 0.04;
  seat.add(rail);

  const pedestal = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.3, 0.3), mats.trim);
  pedestal.position.y = 0.2;
  seat.add(pedestal);

  const pan = new THREE.Mesh(transformed(chamferBox(0.58, 0.14, 0.56, 0.06), { position: [0, 0.4, 0.06] }), mats.seatFabric);
  seat.add(pan);

  const back = new THREE.Mesh(
    transformed(chamferBox(0.56, 0.72, 0.16, 0.06), { position: [0, 0.79, -0.3], rotation: [-0.12, 0, 0] }),
    mats.seatFabric,
  );
  seat.add(back);

  // Side bolsters and headrest.
  for (const side of [-1, 1]) {
    const bolster = new THREE.Mesh(
      transformed(chamferBox(0.1, 0.6, 0.2, 0.04), { position: [side * 0.3, 0.75, -0.24], rotation: [-0.12, 0, 0] }),
      mats.seatFabric,
    );
    seat.add(bolster);

    const armrest = new THREE.Mesh(
      transformed(chamferBox(0.1, 0.08, 0.42, 0.03), { position: [side * 0.34, 0.62, 0.02] }),
      mats.panelPlastic,
    );
    seat.add(armrest);
  }

  const headrest = new THREE.Mesh(
    transformed(chamferBox(0.36, 0.24, 0.16, 0.05), { position: [0, 1.24, -0.36] }),
    mats.seatFabric,
  );
  seat.add(headrest);

  // Four-point harness.
  for (const side of [-1, 1]) {
    const shoulder = new THREE.Mesh(new THREE.BoxGeometry(0.09, 0.78, 0.03), mats.harness);
    shoulder.position.set(side * 0.16, 0.8, -0.16);
    shoulder.rotation.x = -0.16;
    shoulder.rotation.z = side * 0.06;
    seat.add(shoulder);

    const lap = new THREE.Mesh(new THREE.BoxGeometry(0.4, 0.07, 0.03), mats.harness);
    lap.position.set(side * 0.18, 0.48, 0.16);
    lap.rotation.z = side * 0.5;
    seat.add(lap);
  }
  const buckle = new THREE.Mesh(new THREE.BoxGeometry(0.13, 0.11, 0.05), mats.steel);
  buckle.position.set(0, 0.5, 0.14);
  seat.add(buckle);

  // Ejection handle between the pilot's knees.
  const handle = new THREE.Mesh(new THREE.TorusGeometry(0.07, 0.018, 8, 16, Math.PI), mats.emissive(0xffcc22, 1.2));
  handle.position.set(0, 0.5, 0.3);
  handle.rotation.x = Math.PI / 2;
  seat.add(handle);

  return seat;
}

/** Grid of toggle switches / buttons, used on the pedestal and overhead. */
function switchGrid(mats, cols, rows, spacing = 0.09, opts = {}) {
  const group = new THREE.Group();
  const { guarded = false } = opts;
  const bodyGeom = new THREE.BoxGeometry(spacing * 0.55, spacing * 0.55, 0.015);
  const toggleGeom = new THREE.CylinderGeometry(0.008, 0.008, 0.045, 6);
  for (let c = 0; c < cols; c++) {
    for (let r = 0; r < rows; r++) {
      const x = (c - (cols - 1) / 2) * spacing;
      const y = (r - (rows - 1) / 2) * spacing;
      const body = new THREE.Mesh(bodyGeom, mats.panelPlastic);
      body.position.set(x, y, 0.01);
      group.add(body);

      const toggle = new THREE.Mesh(toggleGeom, mats.steel);
      toggle.position.set(x, y, 0.035);
      toggle.rotation.x = Math.PI / 2 + ((c + r) % 3 === 0 ? 0.4 : -0.4);
      group.add(toggle);

      if (guarded && (c + r) % 4 === 0) {
        const guardMat = mats.emissive(0xd23a2a, 0.6);
        const guard = new THREE.Mesh(new THREE.BoxGeometry(spacing * 0.6, 0.012, 0.05), guardMat);
        guard.position.set(x, y + spacing * 0.28, 0.04);
        group.add(guard);
      }
    }
  }
  return group;
}

function buildYoke(mats) {
  const yoke = new THREE.Group();

  const column = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.06, 0.62, 12), mats.trim);
  column.position.y = 0.31;
  column.rotation.x = -0.22;
  yoke.add(column);

  const roll = new THREE.Group();
  roll.position.set(0, 0.6, -0.07);
  yoke.add(roll);

  const hub = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.12, 0.08), mats.panelPlastic);
  roll.add(hub);

  const crossbar = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 0.46, 10), mats.panelPlastic);
  crossbar.rotation.z = Math.PI / 2;
  roll.add(crossbar);

  for (const side of [-1, 1]) {
    const grip = new THREE.Mesh(new THREE.CylinderGeometry(0.042, 0.038, 0.2, 12), mats.rubber);
    grip.position.set(side * 0.26, -0.05, 0.02);
    grip.rotation.z = side * 0.12;
    roll.add(grip);

    const trigger = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.05, 0.02), mats.emissive(0xd23a2a, 0.8));
    trigger.position.set(side * 0.26, 0.06, 0.05);
    roll.add(trigger);
  }

  yoke.userData = { roll, column };
  return yoke;
}

export function buildCockpitInterior(mats, screens) {
  const group = new THREE.Group();
  group.name = 'cockpit';
  const hud = createHudTexture();

  // ---- Deck, walls, bulkhead ---------------------------------------------
  const deckMat = new THREE.MeshStandardMaterial({ map: gratingTexture(4), metalness: 0.6, roughness: 0.7 });
  const deck = new THREE.Mesh(new THREE.BoxGeometry(2.8, 0.08, 4.4), deckMat);
  deck.position.set(0, DECK_Y - 0.04, 6.4);
  deck.receiveShadow = true;
  group.add(deck);

  // The tub walls follow the canopy aperture in the hull top deck, so the
  // flight deck is a closed box that the open roof looks straight down into.
  const WALL_STATIONS = [4.3, 5.0, 5.7, 6.4, 7.1, 7.6, 8.0];
  for (const side of [-1, 1]) {
    const rings = WALL_STATIONS.map((z) => {
      const outer = side * apertureHalfWidth(z);
      const inner = outer - side * 0.07;
      const top = stationAt(z).yt + 0.02;
      return [
        [outer, top, z],
        [inner, top, z],
        [inner, DECK_Y - 0.06, z],
        [outer, DECK_Y - 0.06, z],
      ];
    });
    const wall = new THREE.Mesh(loftRings(rings, { uvScale: 0.4 }), mats.cabin);
    group.add(wall);

    // Side console with circuit-breaker rows.
    const console3d = new THREE.Mesh(
      transformed(chamferBox(0.34, 0.3, 1.9, 0.05), { position: [side * 1.13, DECK_Y + 0.32, 6.2], rotation: [0, 0, side * 0.16] }),
      mats.panelPlastic,
    );
    group.add(console3d);

    const breakers = switchGrid(mats, 3, 8, 0.085);
    breakers.position.set(side * 1.16, DECK_Y + 0.62, 5.9);
    breakers.rotation.y = side * -Math.PI / 2;
    group.add(breakers);

    // Grab handle by the entry.
    const handle = new THREE.Mesh(new THREE.TorusGeometry(0.09, 0.016, 8, 16, Math.PI), mats.steel);
    handle.position.set(side * 1.32, DECK_Y + 0.86, 4.85);
    handle.rotation.set(0, side * Math.PI / 2, Math.PI / 2);
    group.add(handle);
  }

  const bulkhead = new THREE.Mesh(new THREE.BoxGeometry(2.95, 1.3, 0.1), mats.cabin);
  bulkhead.position.set(0, DECK_Y + 0.65, 4.24);
  group.add(bulkhead);
  const hatch = new THREE.Mesh(new THREE.BoxGeometry(0.8, 1.25, 0.08), mats.panelPlastic);
  hatch.position.set(0, DECK_Y + 0.62, 4.18);
  group.add(hatch);

  // ---- Crew stations ------------------------------------------------------
  const seats = [];
  for (const side of [-1, 1]) {
    const seat = buildSeat(mats);
    seat.position.set(side * 0.6, DECK_Y, 5.45);
    group.add(seat);
    seats.push(seat);
  }

  // ---- Centre pedestal + throttle quadrant --------------------------------
  const pedestal = new THREE.Mesh(
    transformed(chamferBox(0.46, 0.55, 1.5, 0.05), { position: [0, DECK_Y + 0.28, 6.25], rotation: [0.1, 0, 0] }),
    mats.panelPlastic,
  );
  group.add(pedestal);

  const pedestalScreen = new THREE.Mesh(new THREE.PlaneGeometry(0.34, 0.5), screens.createScreen('SYS', 384, 512));
  pedestalScreen.rotation.x = -Math.PI / 2 + 0.12;
  pedestalScreen.position.set(0, DECK_Y + 0.585, 6.02);
  group.add(pedestalScreen);

  const pedestalSwitches = switchGrid(mats, 4, 3, 0.09);
  pedestalSwitches.rotation.x = -Math.PI / 2 + 0.12;
  pedestalSwitches.position.set(0, DECK_Y + 0.55, 6.72);
  group.add(pedestalSwitches);

  // Two throttle levers; they slide with the throttle setting.
  const throttles = [];
  for (const side of [-1, 1]) {
    const lever = new THREE.Group();
    lever.position.set(side * 0.13, DECK_Y + 0.5, 5.92);
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.026, 0.3, 8), mats.steel);
    shaft.position.y = 0.15;
    lever.add(shaft);
    const knob = new THREE.Mesh(new THREE.SphereGeometry(0.055, 14, 10), mats.rubber);
    knob.position.y = 0.31;
    knob.scale.set(1, 1.25, 1.1);
    lever.add(knob);
    group.add(lever);
    throttles.push(lever);
  }

  // Dedicated VTOL tilt lever, outboard of the throttles.
  const tiltLever = new THREE.Group();
  tiltLever.position.set(0.3, DECK_Y + 0.5, 6.3);
  const tiltShaft = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.024, 0.34, 8), mats.steel);
  tiltShaft.position.y = 0.17;
  tiltLever.add(tiltShaft);
  const tiltKnob = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.06, 0.1), mats.emissive(0xd2a02a, 0.9));
  tiltKnob.position.y = 0.35;
  tiltLever.add(tiltKnob);
  group.add(tiltLever);

  const quadrantLabel = new THREE.Mesh(
    new THREE.PlaneGeometry(0.36, 0.09),
    new THREE.MeshBasicMaterial({ map: stencilTexture('VTOL', { color: '#ffcf5a' }), transparent: true, toneMapped: false }),
  );
  quadrantLabel.rotation.x = -Math.PI / 2 + 0.12;
  quadrantLabel.position.set(0.3, DECK_Y + 0.54, 6.52);
  group.add(quadrantLabel);

  // ---- Main instrument panel ---------------------------------------------
  const panel = new THREE.Group();
  panel.position.set(0, DECK_Y + 0.57, 7.14);
  panel.rotation.x = 0.34;
  group.add(panel);

  const panelBody = new THREE.Mesh(chamferBox(2.2, 0.9, 0.14, 0.05), mats.panelPlastic);
  panel.add(panelBody);

  // The bezel plate sits behind the display: its front face lands at -0.075,
  // so the screen at -0.082 reads as an inset panel rather than being buried.
  const mfd = (page, x, y, w, h) => {
    const bezel = new THREE.Mesh(chamferBox(w + 0.07, h + 0.07, 0.05, 0.02), mats.trim);
    bezel.position.set(x, y, -0.05);
    panel.add(bezel);

    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), screens.createScreen(page));
    mesh.position.set(x, y, -0.082);
    mesh.rotation.y = Math.PI;
    panel.add(mesh);
    return mesh;
  };

  mfd('PFD', -0.7, 0.13, 0.56, 0.42);
  mfd('NAV', -0.03, 0.13, 0.52, 0.42);
  mfd('PFD', 0.64, 0.13, 0.56, 0.42);
  mfd('ENG', -0.38, -0.31, 0.46, 0.32);
  mfd('SYS', 0.28, -0.31, 0.46, 0.32);

  // Bezel knobs down the sides of each display.
  for (const x of [-1.0, 1.0]) {
    for (let i = 0; i < 4; i++) {
      const knob = new THREE.Mesh(new THREE.CylinderGeometry(0.028, 0.028, 0.04, 10), mats.steel);
      knob.rotation.x = Math.PI / 2;
      knob.position.set(x, 0.3 - i * 0.17, -0.08);
      panel.add(knob);
    }
  }

  // Master caution / warning lamps above the centre display.
  const cautionLamps = [];
  const lampLabels = ['MASTER', 'VTOL', 'GEAR', 'BAY'];
  lampLabels.forEach((label, i) => {
    const lampMat = mats.emissive(i === 0 ? 0xff3020 : 0xffaa22, 0.15);
    const lamp = new THREE.Mesh(new THREE.BoxGeometry(0.17, 0.08, 0.03), lampMat);
    lamp.position.set(-0.28 + i * 0.19, 0.4, -0.09);
    panel.add(lamp);
    cautionLamps.push({ mesh: lamp, label });
  });

  // Glare shield with standby instruments tucked underneath.
  const glare = new THREE.Mesh(
    transformed(chamferBox(2.25, 0.11, 0.42, 0.05), { position: [0, DECK_Y + 1.03, 6.95], rotation: [0.26, 0, 0] }),
    mats.panelPlastic,
  );
  group.add(glare);

  for (const side of [-1, 1]) {
    const standby = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.07, 0.04, 16), mats.trim);
    standby.rotation.set(Math.PI / 2 + 0.34, 0, 0);
    standby.position.set(side * 0.86, DECK_Y + 0.92, 7.02);
    group.add(standby);
  }

  // Kick panel closing the gap between the panel bottom and the deck.
  const kick = new THREE.Mesh(
    transformed(chamferBox(2.2, 0.3, 0.1, 0.04), { position: [0, DECK_Y + 0.1, 7.02], rotation: [-0.3, 0, 0] }),
    mats.panelPlastic,
  );
  group.add(kick);

  // ---- HUD combiners ------------------------------------------------------
  const hudMat = new THREE.MeshBasicMaterial({
    map: hud.texture,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide,
    toneMapped: false,
  });
  for (const side of [-1, 1]) {
    const combiner = new THREE.Mesh(new THREE.PlaneGeometry(0.46, 0.34), hudMat);
    combiner.position.set(side * 0.6, DECK_Y + 1.16, 6.78);
    combiner.rotation.y = Math.PI;
    combiner.rotation.x = 0.22;
    group.add(combiner);

    const projector = new THREE.Mesh(new THREE.BoxGeometry(0.2, 0.12, 0.26), mats.trim);
    projector.position.set(side * 0.6, DECK_Y + 1.06, 7.0);
    group.add(projector);

    const frameL = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.36, 0.03), mats.trim);
    frameL.position.set(side * 0.6 - 0.24, DECK_Y + 1.16, 6.8);
    const frameR = frameL.clone();
    frameR.position.x = side * 0.6 + 0.24;
    group.add(frameL, frameR);
  }

  // ---- Yokes and rudder pedals -------------------------------------------
  const yokes = [];
  for (const side of [-1, 1]) {
    const yoke = buildYoke(mats);
    yoke.position.set(side * 0.6, DECK_Y + 0.12, 6.5);
    group.add(yoke);
    yokes.push(yoke);
  }

  const pedals = [];
  for (const side of [-1, 1]) {
    for (const foot of [-1, 1]) {
      const pedal = new THREE.Group();
      pedal.position.set(side * 0.6 + foot * 0.15, DECK_Y + 0.1, 6.88);
      const plate = new THREE.Mesh(new THREE.BoxGeometry(0.13, 0.22, 0.04), mats.panelPlastic);
      plate.rotation.x = 0.5;
      pedal.add(plate);
      const armGeom = new THREE.BoxGeometry(0.04, 0.04, 0.3);
      const arm = new THREE.Mesh(armGeom, mats.trim);
      arm.position.set(0, -0.08, 0.12);
      pedal.add(arm);
      group.add(pedal);
      pedals.push({ pedal, side, foot });
    }
  }

  // ---- Overhead panel -----------------------------------------------------
  const overhead = new THREE.Group();
  overhead.position.set(0, DECK_Y + 1.37, 5.6);
  // Thin axis of the box is Z, so +PI/2 turns the panel face-down; the extra
  // tilt drops its forward edge toward the crew.
  overhead.rotation.x = Math.PI / 2 - 0.3;
  group.add(overhead);

  const overheadBody = new THREE.Mesh(chamferBox(1.6, 0.8, 0.09, 0.05), mats.panelPlastic);
  overhead.add(overheadBody);

  const overheadSwitches = switchGrid(mats, 8, 4, 0.115, { guarded: true });
  overheadSwitches.position.z = 0.055;
  overhead.add(overheadSwitches);

  // ---- Cabin lighting -----------------------------------------------------
  for (const side of [-1, 1]) {
    const strip = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.05, 1.9), mats.cabinLight);
    strip.position.set(side * 1.12, DECK_Y + 1.1, 5.9);
    group.add(strip);
  }
  const cockpitLight = new THREE.PointLight(0xaad4ff, 9, 9, 2);
  cockpitLight.position.set(0, DECK_Y + 1.15, 6.3);
  group.add(cockpitLight);

  const panelGlow = new THREE.PointLight(0x66ffcc, 1.3, 2.6, 2);
  panelGlow.position.set(0, DECK_Y + 0.62, 6.95);
  group.add(panelGlow);

  group.userData = { seats, yokes, pedals, throttles, tiltLever, hud, cautionLamps, deckY: DECK_Y };
  return group;
}
