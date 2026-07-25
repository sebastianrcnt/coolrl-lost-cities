import * as THREE from 'three';
import { loftRings, wedgeRing, transformed, chamferBox } from '../geometry.js';
import { insigniaTexture } from '../materials.js';

/**
 * Stubby, heavily swept wing gloves. Each station is a symmetric wedge
 * placed at its leading edge; the loft runs outboard along +X.
 *   x: span station, le: leading-edge z, c: chord, t: max thickness, y: height
 */
const WING_STATIONS = [
  { x: 1.9, le: 3.9, c: 7.2, t: 1.1, y: -0.1 },
  { x: 3.1, le: 3.3, c: 6.5, t: 1.0, y: -0.12 },
  { x: 4.6, le: 2.4, c: 5.5, t: 0.78, y: -0.16 },
  { x: 6.0, le: 1.4, c: 4.5, t: 0.55, y: -0.22 },
  { x: 7.2, le: 0.5, c: 3.5, t: 0.36, y: -0.28 },
  { x: 8.0, le: -0.1, c: 2.8, t: 0.2, y: -0.34 },
  { x: 8.25, le: -0.25, c: 2.6, t: 0.08, y: -0.36 },
];

function wingGeometry(side) {
  const rings = WING_STATIONS.map((s) =>
    wedgeRing([side * s.x, s.y, s.le], s.c, s.t, { along: [0, 0, -1], up: [0, 1, 0] }),
  );
  return loftRings(rings, { uvScale: 0.18 });
}

/** Hinged trailing-edge elevon; the returned group rotates about its hinge. */
function buildElevon(side, mats) {
  const hinge = new THREE.Group();
  hinge.position.set(side * 6.1, -0.28, -3.2);
  const inner = 0;
  const outer = side * 2.0;
  const geom = loftRings(
    [
      wedgeRing([inner, 0, 0.1], 1.5, 0.24, { along: [0, 0, -1], up: [0, 1, 0] }),
      wedgeRing([outer * 0.55, -0.03, 0.0], 1.25, 0.17, { along: [0, 0, -1], up: [0, 1, 0] }),
      wedgeRing([outer, -0.06, -0.15], 0.95, 0.1, { along: [0, 0, -1], up: [0, 1, 0] }),
    ],
    { uvScale: 0.3 },
  );
  const mesh = new THREE.Mesh(geom, mats.hullDark);
  mesh.castShadow = true;
  hinge.add(mesh);
  return hinge;
}

export function buildWings(mats) {
  const group = new THREE.Group();
  group.name = 'wings';
  const elevons = [];
  const navLights = [];

  const insignia = insigniaTexture();

  for (const side of [-1, 1]) {
    const wing = new THREE.Mesh(wingGeometry(side), mats.hull);
    wing.castShadow = true;
    wing.receiveShadow = true;
    group.add(wing);

    // Leading-edge slat line: a darker inlaid strip along the LE.
    const slat = new THREE.Mesh(
      loftRings(
        [
          wedgeRing([side * 3.2, -0.12, 3.3], 1.1, 0.9, { along: [0, 0, -1], up: [0, 1, 0] }),
          wedgeRing([side * 5.2, -0.18, 1.9], 0.9, 0.62, { along: [0, 0, -1], up: [0, 1, 0] }),
          wedgeRing([side * 7.0, -0.27, 0.6], 0.7, 0.36, { along: [0, 0, -1], up: [0, 1, 0] }),
          wedgeRing([side * 8.1, -0.35, -0.15], 0.5, 0.12, { along: [0, 0, -1], up: [0, 1, 0] }),
        ],
        { uvScale: 0.3 },
      ),
      mats.hullDark,
    );
    group.add(slat);

    const elevon = buildElevon(side, mats);
    group.add(elevon);
    elevons.push(elevon);

    // Wingtip pod: nav light, static discharge wicks, ECM blister.
    const pod = new THREE.Mesh(
      transformed(chamferBox(0.36, 0.34, 2.6, 0.1), { position: [side * 8.28, -0.34, -1.2] }),
      mats.hullDark,
    );
    group.add(pod);

    const lightMat = side > 0 ? mats.navGreen : mats.navRed;
    const nav = new THREE.Mesh(new THREE.SphereGeometry(0.12, 14, 10), lightMat);
    nav.position.set(side * 8.34, -0.32, 0.24); // clear of the tip pod so it reads from ahead
    group.add(nav);
    navLights.push({ mesh: nav, color: side > 0 ? 0x2fff62 : 0xff2a2a, kind: 'nav' });

    for (let i = 0; i < 3; i++) {
      const wick = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.008, 0.4, 6), mats.steel);
      wick.rotation.x = Math.PI / 2 - 0.25;
      wick.position.set(side * (8.2 - i * 0.25), -0.3 + i * 0.02, -2.6);
      group.add(wick);
    }

    // Wing-glove insignia.
    const decalMat = new THREE.MeshStandardMaterial({
      map: insignia,
      transparent: true,
      roughness: 0.6,
      metalness: 0.1,
      polygonOffset: true,
      polygonOffsetFactor: -3,
    });
    const decal = new THREE.Mesh(new THREE.PlaneGeometry(1.1, 1.1), decalMat);
    decal.rotation.x = -Math.PI / 2;
    decal.position.set(side * 6.2, 0.03, 0.2);
    group.add(decal);

    // Under-wing pylon that carries the tilting nacelle.
    const pylon = new THREE.Mesh(
      loftRings(
        [
          wedgeRing([side * 4.35, -0.2, 2.1], 4.6, 0.9, { along: [0, 0, -1], up: [0, 1, 0] }),
          wedgeRing([side * 4.8, -0.45, 2.0], 4.4, 1.0, { along: [0, 0, -1], up: [0, 1, 0] }),
          wedgeRing([side * 5.35, -0.55, 1.9], 4.2, 0.95, { along: [0, 0, -1], up: [0, 1, 0] }),
        ],
        { uvScale: 0.25 },
      ),
      mats.hull,
    );
    pylon.castShadow = true;
    group.add(pylon);
  }

  group.userData.elevons = elevons;
  group.userData.navLights = navLights;
  return group;
}
