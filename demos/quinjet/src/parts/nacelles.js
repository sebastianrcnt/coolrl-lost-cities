import * as THREE from 'three';
import { loftRings, transformed, chamferBox } from '../geometry.js';
import { plumeTexture } from '../materials.js';

/**
 * Tilting VTOL nacelle.
 *
 * Local frame: +Z is the intake, -Z is the nozzle, origin sits on the trunnion.
 * The pivot group rotates about X: 0 rad is cruise (thrust aft), -PI/2 is
 * hover (intake up, nozzle down).
 */

const BODY_STATIONS = [
  { z: 2.55, r: 0.86, sq: 0.0 },
  { z: 2.25, r: 0.99, sq: 0.05 },
  { z: 1.4, r: 1.06, sq: 0.18 },
  { z: 0.2, r: 1.08, sq: 0.22 },
  { z: -1.0, r: 1.02, sq: 0.18 },
  { z: -1.9, r: 0.88, sq: 0.1 },
  { z: -2.4, r: 0.74, sq: 0.05 },
  { z: -2.75, r: 0.66, sq: 0.0 },
];

/** Octagonal ring, gently squared off toward the middle of the nacelle. */
function nacelleRing(z, r, sq) {
  const pts = [];
  const n = 12;
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2;
    // Blend a circle toward a rounded square to keep the faceted look.
    const k = 1 + sq * (Math.abs(Math.cos(2 * a)) - 0.5);
    pts.push([Math.cos(a) * r * k, Math.sin(a) * r * k, z]);
  }
  return pts;
}

function buildFan(mats) {
  const fan = new THREE.Group();
  const hub = new THREE.Mesh(new THREE.ConeGeometry(0.24, 0.7, 16), mats.steel);
  hub.rotation.x = Math.PI / 2;
  hub.position.z = 0.35;
  fan.add(hub);

  const bladeGeom = new THREE.BoxGeometry(0.06, 0.62, 0.34);
  for (let i = 0; i < 18; i++) {
    const blade = new THREE.Mesh(bladeGeom, mats.trim);
    const a = (i / 18) * Math.PI * 2;
    blade.position.set(Math.cos(a) * 0.56, Math.sin(a) * 0.56, 0.05);
    blade.rotation.z = a + Math.PI / 2;
    blade.rotation.y = 0.55;
    fan.add(blade);
  }
  const disc = new THREE.Mesh(new THREE.CircleGeometry(0.86, 24), mats.panelPlastic);
  disc.position.z = -0.2;
  fan.add(disc);
  return fan;
}

function buildPlume(plumeMap) {
  const group = new THREE.Group();
  const mat = new THREE.MeshBasicMaterial({
    map: plumeMap,
    color: 0x9fd0ff,
    transparent: true,
    opacity: 0.7,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const cone = new THREE.Mesh(new THREE.ConeGeometry(0.6, 4.2, 20, 1, true), mat);
  cone.rotation.x = -Math.PI / 2; // apex toward -Z
  cone.position.z = -2.1;
  group.add(cone);

  const coreMat = mat.clone();
  coreMat.color = new THREE.Color(0xdff0ff);
  coreMat.opacity = 0.95;
  const core = new THREE.Mesh(new THREE.ConeGeometry(0.34, 2.0, 16, 1, true), coreMat);
  core.rotation.x = -Math.PI / 2;
  core.position.z = -1.0;
  group.add(core);

  group.userData.materials = [mat, coreMat];
  group.userData.cone = cone;
  group.userData.core = core;
  return group;
}

export function buildNacelle(side, mats) {
  const plumeMap = plumeTexture();

  // Trunnion: fixed to the wing, carries the tilt pivot.
  const mount = new THREE.Group();
  mount.name = `nacelleMount${side > 0 ? 'R' : 'L'}`;
  mount.position.set(side * 5.25, -0.42, 0.35);

  const trunnion = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.42, 1.5, 18), mats.trim);
  trunnion.rotation.z = Math.PI / 2;
  mount.add(trunnion);

  const pivot = new THREE.Group();
  pivot.name = 'tiltPivot';
  mount.add(pivot);

  // ---- Body ---------------------------------------------------------------
  const body = new THREE.Mesh(
    loftRings(BODY_STATIONS.map((s) => nacelleRing(s.z, s.r, s.sq)), {
      capStart: false,
      capEnd: false,
      uvScale: 0.2,
    }),
    mats.hull,
  );
  body.castShadow = true;
  body.receiveShadow = true;
  pivot.add(body);

  // Intake lip + fan.
  const lip = new THREE.Mesh(new THREE.TorusGeometry(0.86, 0.1, 12, 28), mats.hullDark);
  lip.position.z = 2.55;
  pivot.add(lip);

  const fan = buildFan(mats);
  fan.position.z = 2.0;
  pivot.add(fan);

  const inletDuct = new THREE.Mesh(
    new THREE.CylinderGeometry(0.84, 0.7, 0.9, 20, 1, true),
    new THREE.MeshStandardMaterial({ color: 0x1a1d21, metalness: 0.7, roughness: 0.5, side: THREE.BackSide }),
  );
  inletDuct.rotation.x = Math.PI / 2;
  inletDuct.position.z = 2.1;
  pivot.add(inletDuct);

  // ---- Nozzle: convergent petals around a hot core ------------------------
  const nozzle = new THREE.Group();
  nozzle.position.z = -2.75;
  pivot.add(nozzle);

  const nozzleShell = new THREE.Mesh(
    new THREE.CylinderGeometry(0.52, 0.66, 0.9, 16, 1, true),
    mats.engineHot,
  );
  nozzleShell.rotation.x = Math.PI / 2;
  nozzleShell.position.z = -0.45;
  nozzle.add(nozzleShell);

  const petals = [];
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2;
    // Each petal hangs off its own hinge so the nozzle can squeeze shut.
    const hinge = new THREE.Group();
    hinge.rotation.z = a;
    const blade = new THREE.Mesh(transformed(chamferBox(0.42, 0.07, 0.75, 0.02), { position: [0, 0.5, 0] }), mats.engineHot);
    blade.rotation.x = -0.22;
    blade.position.z = -1.05;
    hinge.add(blade);
    nozzle.add(hinge);
    petals.push(hinge);
  }

  const hotCore = new THREE.Mesh(new THREE.CircleGeometry(0.46, 20), mats.thrustCore);
  hotCore.position.z = -0.9;
  hotCore.rotation.y = Math.PI;
  nozzle.add(hotCore);

  const plume = buildPlume(plumeMap);
  plume.position.z = -1.0;
  nozzle.add(plume);

  const exhaustLight = new THREE.PointLight(0x86c5ff, 0, 22, 2);
  exhaustLight.position.z = -2.0;
  nozzle.add(exhaustLight);

  // ---- Surface detail -----------------------------------------------------
  // Dorsal spine conduit and cooling louvers.
  const conduit = new THREE.Mesh(
    transformed(chamferBox(0.3, 0.22, 3.6, 0.05), { position: [0, 1.06, 0.2] }),
    mats.hullDark,
  );
  pivot.add(conduit);

  for (let i = 0; i < 6; i++) {
    const louver = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.05, 0.12), mats.trim);
    louver.position.set(side * 0.9, 0.5, -0.4 - i * 0.22);
    louver.rotation.z = side * 0.5;
    pivot.add(louver);
  }

  // Stencil ring + heat shield band just ahead of the nozzle.
  const band = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 0.78, 0.45, 16, 1, true), mats.hullDark);
  band.rotation.x = Math.PI / 2;
  band.position.z = -1.7;
  pivot.add(band);

  // Formation strip light along the outboard face.
  const strip = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.06, 2.2), mats.cabinLight);
  strip.position.set(side * 1.05, 0.2, 0.3);
  pivot.add(strip);

  // Attachment point for the tilt actuator ram (world position read per frame).
  const ramAnchor = new THREE.Object3D();
  ramAnchor.position.set(0, -0.85, 0.5);
  pivot.add(ramAnchor);

  mount.userData = {
    pivot,
    fan,
    plume,
    hotCore,
    exhaustLight,
    petals,
    ramAnchor,
    side,
  };
  return mount;
}

/**
 * Hydraulic tilt ram: a two-part telescopic strut that always spans from the
 * wing anchor to the moving nacelle anchor.
 */
export function buildTiltRam(side, mats) {
  const group = new THREE.Group();
  const barrel = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.13, 1, 12), mats.trim);
  const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 1, 10), mats.chrome);
  barrel.geometry.translate(0, 0.5, 0); // grow from the base
  rod.geometry.translate(0, 0.5, 0);
  group.add(barrel, rod);
  group.userData = { barrel, rod, side };
  return group;
}

/**
 * Aim a ram from `from` to `to`. Both points must be in the ram's parent
 * space (the aircraft root), not world space -- the airframe moves, and a
 * world-space position on a child of the moving root double-counts it.
 */
export function updateTiltRam(ram, from, to) {
  const dir = new THREE.Vector3().subVectors(to, from);
  const len = Math.max(dir.length(), 1e-4);
  ram.position.copy(from);
  ram.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.divideScalar(len));
  const { barrel, rod } = ram.userData;
  barrel.scale.y = Math.min(len * 0.62, 0.9);
  rod.scale.y = len;
}
