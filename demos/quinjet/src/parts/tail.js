import * as THREE from 'three';
import { loftRings, wedgeRing, transformed, chamferBox } from '../geometry.js';
import { insigniaTexture } from '../materials.js';

const CANT = THREE.MathUtils.degToRad(21); // outward cant of the vertical stabilisers

/**
 * Canted twin fins. Each fin is lofted along its own span axis, so the cant
 * comes out of the section table rather than a group rotation -- that keeps
 * the rudder hinge line exactly on the fin trailing edge.
 */
const FIN_STATIONS = [
  { h: 0.0, le: -6.3, c: 3.5, t: 0.5 },
  { h: 0.9, le: -6.7, c: 3.15, t: 0.42 },
  { h: 1.9, le: -7.15, c: 2.7, t: 0.32 },
  { h: 2.8, le: -7.6, c: 2.25, t: 0.22 },
  { h: 3.45, le: -7.95, c: 1.85, t: 0.1 },
];

function finGeometry(side) {
  const up = [side * Math.sin(CANT), Math.cos(CANT), 0];
  const thick = [Math.cos(CANT), -side * Math.sin(CANT), 0];
  const base = [side * 1.85, 1.0, 0];
  const rings = FIN_STATIONS.map((s) =>
    wedgeRing([base[0] + up[0] * s.h, base[1] + up[1] * s.h, s.le], s.c, s.t, {
      along: [0, 0, -1],
      up: thick,
    }),
  );
  return loftRings(rings, { uvScale: 0.22 });
}

function buildRudder(side, mats) {
  const up = new THREE.Vector3(side * Math.sin(CANT), Math.cos(CANT), 0);
  const hinge = new THREE.Group();
  hinge.position.set(side * 1.85 + up.x * 1.2, 1.0 + up.y * 1.2, -9.05);
  const thick = [Math.cos(CANT), -side * Math.sin(CANT), 0];
  const geom = loftRings(
    [
      wedgeRing([0, 0, 0], 0.85, 0.24, { along: [0, 0, -1], up: thick }),
      wedgeRing([up.x * 1.0, up.y * 1.0, -0.2], 0.72, 0.18, { along: [0, 0, -1], up: thick }),
      wedgeRing([up.x * 1.95, up.y * 1.95, -0.42], 0.55, 0.08, { along: [0, 0, -1], up: thick }),
    ],
    { uvScale: 0.3 },
  );
  const mesh = new THREE.Mesh(geom, mats.hullDark);
  mesh.castShadow = true;
  hinge.add(mesh);
  hinge.userData.axis = up.clone();
  return hinge;
}

/**
 * Rear bulkhead: the hull skin stops open at the tail so the cargo bay is
 * visible, and this plate frames the ramp aperture.
 */
function buildRearFrame(mats) {
  const outline = new THREE.Shape();
  outline.moveTo(1.84, 1.0);
  outline.lineTo(2.28, -0.05);
  outline.lineTo(2.04, -1.28);
  outline.lineTo(-2.04, -1.28);
  outline.lineTo(-2.28, -0.05);
  outline.lineTo(-1.84, 1.0);
  outline.closePath();

  const hole = new THREE.Path();
  hole.moveTo(-1.55, -1.15);
  hole.lineTo(1.55, -1.15);
  hole.lineTo(1.55, 0.62);
  hole.lineTo(-1.55, 0.62);
  hole.closePath();
  outline.holes.push(hole);

  const geom = new THREE.ExtrudeGeometry(outline, { depth: 0.3, bevelEnabled: false });
  geom.translate(0, 0, -10.0);
  const mesh = new THREE.Mesh(geom, mats.hullDark);
  mesh.castShadow = true;
  return mesh;
}

export function buildTail(mats) {
  const group = new THREE.Group();
  group.name = 'tail';
  const rudders = [];
  const navLights = [];
  const insignia = insigniaTexture();

  for (const side of [-1, 1]) {
    const fin = new THREE.Mesh(finGeometry(side), mats.hull);
    fin.castShadow = true;
    group.add(fin);

    const rudder = buildRudder(side, mats);
    group.add(rudder);
    rudders.push(rudder);

    // Fin-cap ECM pod plus the white strobe.
    const up = new THREE.Vector3(side * Math.sin(CANT), Math.cos(CANT), 0);
    const capPos = new THREE.Vector3(side * 1.85, 1.0, 0).addScaledVector(up, 3.5);
    const cap = new THREE.Mesh(
      transformed(chamferBox(0.16, 0.2, 1.7, 0.05), {
        position: [capPos.x, capPos.y, -7.6],
        rotation: [0, 0, side * -CANT],
      }),
      mats.hullDark,
    );
    group.add(cap);

    const strobe = new THREE.Mesh(new THREE.SphereGeometry(0.09, 12, 10), mats.navWhite);
    strobe.position.set(capPos.x, capPos.y + 0.06, -8.3);
    group.add(strobe);
    navLights.push({ mesh: strobe, color: 0xffffff, kind: 'strobe' });

    // Fin insignia, mirrored so it reads correctly on both outer faces.
    const decalMat = new THREE.MeshStandardMaterial({
      map: insignia,
      transparent: true,
      roughness: 0.6,
      metalness: 0.1,
      polygonOffset: true,
      polygonOffsetFactor: -3,
      side: THREE.DoubleSide,
    });
    const decal = new THREE.Mesh(new THREE.PlaneGeometry(1.4, 1.4), decalMat);
    const decalPos = new THREE.Vector3(side * 1.85, 1.0, 0).addScaledVector(up, 1.7);
    decal.position.set(decalPos.x + side * 0.3, decalPos.y, -7.6);
    decal.rotation.set(0, side * Math.PI / 2, side * -CANT);
    group.add(decal);
  }

  group.add(buildRearFrame(mats));

  // Beaver-tail fairing above the ramp aperture.
  const fairing = new THREE.Mesh(
    loftRings(
      [
        [
          [1.7, 1.02, -8.4],
          [1.7, 0.6, -8.4],
          [-1.7, 0.6, -8.4],
          [-1.7, 1.02, -8.4],
        ],
        [
          [1.55, 0.98, -9.8],
          [1.55, 0.66, -9.8],
          [-1.55, 0.66, -9.8],
          [-1.55, 0.98, -9.8],
        ],
        [
          [1.4, 0.9, -10.5],
          [1.4, 0.72, -10.5],
          [-1.4, 0.72, -10.5],
          [-1.4, 0.9, -10.5],
        ],
      ],
      { uvScale: 0.3 },
    ),
    mats.hull,
  );
  group.add(fairing);

  // ---- Rear station-keeping thrusters ------------------------------------
  const thrusters = [];
  for (const side of [-1, 1]) {
    const holder = new THREE.Group();
    holder.position.set(side * 1.92, -0.18, -9.85);

    const shroud = new THREE.Mesh(new THREE.CylinderGeometry(0.34, 0.3, 0.5, 20, 1, true), mats.engineHot);
    shroud.rotation.x = Math.PI / 2;
    holder.add(shroud);

    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.34, 0.05, 10, 22), mats.trim);
    ring.position.z = -0.22;
    holder.add(ring);

    const core = new THREE.Mesh(new THREE.CircleGeometry(0.28, 20), mats.thrustCore);
    core.position.z = -0.26;
    core.rotation.y = Math.PI;
    holder.add(core);
    thrusters.push(core);

    group.add(holder);
  }
  group.userData.rearThrusters = thrusters;
  group.userData.rudders = rudders;
  group.userData.navLights = navLights;

  // Tail navigation light between the fins.
  const tailLight = new THREE.Mesh(new THREE.SphereGeometry(0.08, 12, 10), mats.navWhite);
  tailLight.position.set(0, 0.9, -10.5);
  group.add(tailLight);
  navLights.push({ mesh: tailLight, color: 0xffffff, kind: 'nav' });

  return group;
}
