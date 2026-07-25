import * as THREE from 'three';
import {
  chineRing,
  loftRings,
  lerpStation,
  chamferBox,
  transformed,
  TOP_DECK_INNER,
  CANOPY_APERTURE_EDGE,
} from '../geometry.js';
import { insigniaTexture, stencilTexture, gratingTexture } from '../materials.js';

/**
 * Fuselage stations, nose (+Z) to tail (-Z).
 *   w  / yc : chine hard point (widest part of the hull)
 *   wt / yt : top deck half width and height
 *   wb / yb : belly half width and height
 */
const STATIONS = [
  { z: 9.4, w: 0.16, wt: 0.1, wb: 0.13, yt: 0.02, yc: -0.08, yb: -0.2 },
  { z: 8.8, w: 0.78, wt: 0.46, wb: 0.6, yt: 0.3, yc: -0.16, yb: -0.62 },
  { z: 7.7, w: 1.55, wt: 1.0, wb: 1.24, yt: 0.58, yc: -0.2, yb: -1.0 },
  { z: 6.3, w: 2.2, wt: 1.5, wb: 1.82, yt: 0.8, yc: -0.15, yb: -1.26 },
  { z: 4.4, w: 2.7, wt: 1.95, wb: 2.26, yt: 0.98, yc: -0.08, yb: -1.42 },
  { z: 2.0, w: 2.96, wt: 2.2, wb: 2.5, yt: 1.08, yc: -0.02, yb: -1.5 },
  { z: -1.0, w: 3.02, wt: 2.3, wb: 2.56, yt: 1.12, yc: 0.0, yb: -1.52 },
  { z: -4.0, w: 2.92, wt: 2.26, wb: 2.5, yt: 1.12, yc: 0.0, yb: -1.48 },
  { z: -6.5, w: 2.62, wt: 2.06, wb: 2.3, yt: 1.1, yc: 0.0, yb: -1.42 },
  { z: -8.6, w: 2.36, wt: 1.9, wb: 2.1, yt: 1.04, yc: -0.04, yb: -1.32 },
  { z: -9.8, w: 2.28, wt: 1.84, wb: 2.04, yt: 1.0, yc: -0.05, yb: -1.28 },
];

/** Sample the station table at an arbitrary z (used by canopy + bay fitting). */
export function stationAt(z) {
  const zs = STATIONS;
  if (z >= zs[0].z) return zs[0];
  if (z <= zs[zs.length - 1].z) return zs[zs.length - 1];
  for (let i = 0; i < zs.length - 1; i++) {
    if (z <= zs[i].z && z >= zs[i + 1].z) {
      const t = (zs[i].z - z) / (zs[i].z - zs[i + 1].z);
      return lerpStation(zs[i], zs[i + 1], t);
    }
  }
  return zs[0];
}

/** Subdivide the station list so the loft reads as a smooth skin, not a barrel. */
function densifyStations(steps = 3) {
  const out = [];
  for (let i = 0; i < STATIONS.length - 1; i++) {
    for (let s = 0; s < steps; s++) {
      const t = s / steps;
      // Ease toward the nose so the sharp taper keeps its facets.
      const st = lerpStation(STATIONS[i], STATIONS[i + 1], t);
      st.z = STATIONS[i].z + (STATIONS[i + 1].z - STATIONS[i].z) * t;
      out.push(st);
    }
  }
  out.push(STATIONS[STATIONS.length - 1]);
  return out;
}

/** Fore/aft limits of the open flight-deck aperture in the top deck. */
export const CANOPY_APERTURE = { aft: 4.55, fwd: 8.05 };

/** Half width of the aperture at a given station. */
export function apertureHalfWidth(z) {
  return stationAt(z).wt * TOP_DECK_INNER;
}

export function buildFuselage(mats) {
  const group = new THREE.Group();
  group.name = 'fuselage';

  const stations = densifyStations();
  const rings = stations.map((s) => chineRing(s.z, s));
  const hullGeom = loftRings(rings, {
    capStart: true,
    capEnd: false,
    uvScale: 0.16,
    // Cut the flight-deck aperture out of the top deck. A face spans two
    // stations, so both ends have to fall inside the opening.
    skipEdge: (i, edge) =>
      edge === CANOPY_APERTURE_EDGE &&
      Math.min(stations[i].z, stations[i + 1].z) >= CANOPY_APERTURE.aft &&
      Math.max(stations[i].z, stations[i + 1].z) <= CANOPY_APERTURE.fwd,
  });
  const hull = new THREE.Mesh(hullGeom, mats.hull);
  hull.castShadow = true;
  hull.receiveShadow = true;
  group.add(hull);

  // ---- Nose: radome cap, chin sensor turret, pitot boom -------------------
  const radome = new THREE.Mesh(
    transformed(chamferBox(0.9, 0.5, 1.5, 0.14), { position: [0, -0.12, 8.6], rotation: [0.12, 0, 0] }),
    mats.hullDark,
  );
  group.add(radome);

  const turretPivot = new THREE.Group();
  turretPivot.position.set(0, -0.95, 7.35);
  const turretBall = new THREE.Mesh(new THREE.SphereGeometry(0.42, 24, 18), mats.hullDark);
  turretBall.scale.set(1, 0.9, 1.05);
  turretPivot.add(turretBall);
  const lens = new THREE.Mesh(new THREE.CircleGeometry(0.21, 20), mats.glass);
  lens.position.set(0, -0.06, 0.4);
  turretPivot.add(lens);
  const lensRing = new THREE.Mesh(new THREE.TorusGeometry(0.22, 0.035, 8, 22), mats.trim);
  lensRing.position.copy(lens.position);
  turretPivot.add(lensRing);
  const turretBase = new THREE.Mesh(new THREE.CylinderGeometry(0.4, 0.46, 0.22, 16), mats.trim);
  turretBase.position.y = 0.3;
  turretPivot.add(turretBase);
  group.add(turretPivot);
  group.userData.turret = turretPivot;

  const boom = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.02, 1.5, 10), mats.steel);
  boom.rotation.x = Math.PI / 2;
  boom.position.set(0, -0.02, 10.0);
  group.add(boom);

  // ---- Dorsal spine, intakes and greebles --------------------------------
  const spine = new THREE.Mesh(
    loftRings(
      [
        [
          [0.5, 1.06, 4.0],
          [0.5, 1.35, 4.0],
          [-0.5, 1.35, 4.0],
          [-0.5, 1.06, 4.0],
        ],
        [
          [0.85, 1.1, 1.0],
          [0.8, 1.55, 1.0],
          [-0.8, 1.55, 1.0],
          [-0.85, 1.1, 1.0],
        ],
        [
          [0.95, 1.12, -3.0],
          [0.9, 1.62, -3.0],
          [-0.9, 1.62, -3.0],
          [-0.95, 1.12, -3.0],
        ],
        [
          [0.8, 1.1, -6.4],
          [0.72, 1.42, -6.4],
          [-0.72, 1.42, -6.4],
          [-0.8, 1.1, -6.4],
        ],
      ],
      { uvScale: 0.3 },
    ),
    mats.hull,
  );
  spine.castShadow = true;
  group.add(spine);

  // Dorsal auxiliary intakes either side of the spine.
  for (const side of [-1, 1]) {
    const intake = new THREE.Mesh(
      transformed(chamferBox(0.8, 0.42, 2.2, 0.08), { position: [side * 1.7, 1.2, -2.2], rotation: [0.06, 0, side * -0.04] }),
      mats.hullDark,
    );
    group.add(intake);
    const grill = new THREE.Mesh(new THREE.PlaneGeometry(0.62, 1.7), mats.trim);
    grill.rotation.x = -Math.PI / 2 + 0.06;
    grill.position.set(side * 1.7, 1.42, -2.2);
    group.add(grill);
  }

  // Chine strakes: thin blades running along the hard point, they catch the
  // rim light and sell the stealth-faceted read.
  for (const side of [-1, 1]) {
    const strake = new THREE.Mesh(
      loftRings(
        [
          [
            [side * 1.62, -0.16, 7.6],
            [side * 1.72, -0.24, 7.6],
            [side * 1.62, -0.32, 7.6],
          ],
          [
            [side * 2.98, -0.02, 1.0],
            [side * 3.2, -0.12, 1.0],
            [side * 2.98, -0.22, 1.0],
          ],
          [
            [side * 2.9, 0.0, -4.0],
            [side * 3.1, -0.1, -4.0],
            [side * 2.9, -0.2, -4.0],
          ],
          [
            [side * 2.36, -0.04, -8.6],
            [side * 2.48, -0.12, -8.6],
            [side * 2.36, -0.2, -8.6],
          ],
        ],
        { uvScale: 0.3 },
      ),
      mats.hullDark,
    );
    group.add(strake);
  }

  // Belly hardpoints / weapon bay doors.
  for (const side of [-1, 1]) {
    const bayDoor = new THREE.Mesh(
      transformed(chamferBox(1.5, 0.12, 3.4, 0.06), { position: [side * 1.1, -1.5, 1.6] }),
      mats.hullDark,
    );
    group.add(bayDoor);
  }

  // ---- Markings ----------------------------------------------------------
  const decal = (texture, w, h, position, rotation) => {
    const m = new THREE.MeshStandardMaterial({
      map: texture,
      transparent: true,
      roughness: 0.55,
      metalness: 0.1,
      polygonOffset: true,
      polygonOffsetFactor: -3,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), m);
    mesh.position.set(...position);
    mesh.rotation.set(...rotation);
    group.add(mesh);
    return mesh;
  };

  /**
   * Place a decal on the sloped side of the hull. `t` walks from the chine
   * hard point (0) to the top-deck edge (1) at that station, and the mesh is
   * aimed down the local surface normal so nothing floats off the skin.
   */
  const sideDecal = (texture, w, h, z, t, side) => {
    const st = stationAt(z);
    const x = st.w + (st.wt - st.w) * t;
    const y = st.yc + (st.yt - st.yc) * t;
    const n = new THREE.Vector3(side * (st.yt - st.yc), st.w - st.wt, 0).normalize();
    const mesh = decal(texture, w, h, [side * x + n.x * 0.03, y + n.y * 0.03, z], [0, 0, 0]);
    mesh.lookAt(new THREE.Vector3(side * x + n.x, y + n.y, z));
    return mesh;
  };

  const insignia = insigniaTexture();
  decal(insignia, 1.5, 1.5, [0, 1.14, -4.6], [-Math.PI / 2, 0, 0]);
  for (const side of [-1, 1]) {
    sideDecal(stencilTexture('QUINJET  06'), 2.2, 0.55, 3.6, 0.55, side);
    sideDecal(stencilTexture('RESCUE', { color: '#d8b03a' }), 1.0, 0.26, 6.6, 0.5, side);
    decal(
      stencilTexture('DANGER  INTAKE', { color: '#d8b03a' }),
      1.2, 0.3,
      [side * 1.05, stationAt(-0.6).yt + 0.012, -0.6],
      [-Math.PI / 2, 0, 0],
    );
  }

  return group;
}

/**
 * Cargo bay: an inner shell so the open ramp reveals a real interior rather
 * than the backside of the hull skin.
 */
export function buildCargoBay(mats) {
  const group = new THREE.Group();
  group.name = 'cargoBay';

  const grating = gratingTexture(5);
  const floorMat = new THREE.MeshStandardMaterial({ map: grating, metalness: 0.6, roughness: 0.7 });

  const floor = new THREE.Mesh(new THREE.PlaneGeometry(3.1, 8.4), floorMat);
  floor.rotation.x = -Math.PI / 2;
  floor.position.set(0, -1.15, -5.5);
  floor.receiveShadow = true;
  group.add(floor);

  const ceiling = new THREE.Mesh(new THREE.PlaneGeometry(3.1, 8.4), mats.cabin);
  ceiling.rotation.x = Math.PI / 2;
  ceiling.position.set(0, 0.62, -5.5);
  group.add(ceiling);

  for (const side of [-1, 1]) {
    const wall = new THREE.Mesh(new THREE.PlaneGeometry(8.4, 1.77), mats.cabin);
    wall.rotation.y = side * -Math.PI / 2;
    wall.position.set(side * 1.55, -0.25, -5.5);
    group.add(wall);

    // Fold-down troop bench.
    const bench = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.1, 5.4), mats.panelPlastic);
    bench.position.set(side * 1.2, -0.6, -5.6);
    group.add(bench);
    const backrest = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.62, 5.4), mats.seatFabric);
    backrest.position.set(side * 1.5, -0.3, -5.6);
    group.add(backrest);

    // Structural ribs.
    for (let i = 0; i < 5; i++) {
      const rib = new THREE.Mesh(new THREE.BoxGeometry(0.1, 1.7, 0.16), mats.trim);
      rib.position.set(side * 1.48, -0.26, -2.4 - i * 1.6);
      group.add(rib);
    }

    // Bay lighting strip.
    const strip = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.08, 6.6), mats.bayLight);
    strip.position.set(side * 1.46, 0.52, -5.6);
    group.add(strip);
  }

  // Forward bulkhead with the pressure door to the flight deck.
  const bulkhead = new THREE.Mesh(new THREE.PlaneGeometry(3.1, 1.77), mats.cabin);
  bulkhead.position.set(0, -0.26, -1.3);
  group.add(bulkhead);
  const door = new THREE.Mesh(new THREE.BoxGeometry(0.95, 1.75, 0.09), mats.panelPlastic);
  door.position.set(0, -0.32, -1.26);
  group.add(door);
  const doorWindow = new THREE.Mesh(new THREE.CircleGeometry(0.17, 18), mats.glass);
  doorWindow.position.set(0, 0.16, -1.2);
  group.add(doorWindow);

  const bayLight = new THREE.PointLight(0xff6a44, 6, 9, 2);
  bayLight.position.set(0, 0.35, -5.4);
  group.add(bayLight);
  group.userData.bayLight = bayLight;

  return group;
}
