import * as THREE from 'three';
import { chamferBox, transformed } from '../geometry.js';
import { gratingTexture, stencilTexture } from '../materials.js';

/**
 * Two-section rear ramp. The main section hinges at the bottom of the tail
 * aperture; a folding toe rides on its far end so the ramp can reach the
 * ground without being absurdly long when it is stowed vertically.
 *
 *   state 0 : main up (aperture sealed), toe folded flat against it
 *   state 1 : main down, toe unfolded, tip resting on the ground
 */

const MAIN_LEN = 1.95;
const TOE_LEN = 1.25;
const WIDTH = 3.0;

const CLOSED_MAIN = Math.PI / 2;
const OPEN_MAIN = -0.647; // puts the unfolded toe tip exactly on the ground
const CLOSED_TOE = -2.55;
const OPEN_TOE = 0.0;

export function buildRamp(mats) {
  const hinge = new THREE.Group();
  hinge.name = 'ramp';
  hinge.position.set(0, -1.16, -9.95);

  const deckMat = new THREE.MeshStandardMaterial({
    map: gratingTexture(3),
    metalness: 0.65,
    roughness: 0.68,
  });

  // Main section: a wedge slab extending aft from the hinge.
  const main = new THREE.Mesh(
    transformed(chamferBox(WIDTH, 0.14, MAIN_LEN, 0.05), { position: [0, 0, -MAIN_LEN / 2] }),
    mats.hullDark,
  );
  main.castShadow = true;
  hinge.add(main);

  const mainDeck = new THREE.Mesh(new THREE.PlaneGeometry(WIDTH - 0.16, MAIN_LEN - 0.08), deckMat);
  mainDeck.rotation.x = -Math.PI / 2;
  mainDeck.position.set(0, 0.08, -MAIN_LEN / 2);
  hinge.add(mainDeck);

  // Side rails with tie-down points.
  for (const side of [-1, 1]) {
    const rail = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.18, MAIN_LEN), mats.trim);
    rail.position.set(side * (WIDTH / 2 - 0.06), 0.12, -MAIN_LEN / 2);
    hinge.add(rail);
    for (let i = 0; i < 3; i++) {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(0.05, 0.015, 8, 14), mats.steel);
      ring.position.set(side * (WIDTH / 2 - 0.25), 0.11, -0.4 - i * 0.6);
      ring.rotation.y = Math.PI / 2;
      hinge.add(ring);
    }
  }

  // Folding toe.
  const toeHinge = new THREE.Group();
  toeHinge.position.set(0, 0, -MAIN_LEN);
  hinge.add(toeHinge);

  const toe = new THREE.Mesh(
    transformed(chamferBox(WIDTH - 0.14, 0.1, TOE_LEN, 0.05), { position: [0, 0, -TOE_LEN / 2] }),
    mats.hullDark,
  );
  toe.castShadow = true;
  toeHinge.add(toe);

  const toeDeck = new THREE.Mesh(new THREE.PlaneGeometry(WIDTH - 0.3, TOE_LEN - 0.1), deckMat);
  toeDeck.rotation.x = -Math.PI / 2;
  toeDeck.position.set(0, 0.06, -TOE_LEN / 2);
  toeHinge.add(toeDeck);

  // Non-skid warning stripe on the toe.
  const stripeMat = new THREE.MeshStandardMaterial({
    map: stencilTexture('CAUTION', { color: '#e0b23c' }),
    transparent: true,
    roughness: 0.8,
    polygonOffset: true,
    polygonOffsetFactor: -3,
  });
  const stripe = new THREE.Mesh(new THREE.PlaneGeometry(1.5, 0.32), stripeMat);
  // Rotated about Z as well so the text reads from behind the aircraft.
  stripe.rotation.set(-Math.PI / 2, 0, Math.PI);
  stripe.position.set(0, 0.075, -TOE_LEN * 0.55);
  toeHinge.add(stripe);

  // Hydraulic actuators either side of the aperture.
  const rams = [];
  for (const side of [-1, 1]) {
    const ram = new THREE.Group();
    const barrel = new THREE.Mesh(new THREE.CylinderGeometry(0.075, 0.09, 1, 10), mats.trim);
    const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 1, 8), mats.chrome);
    barrel.geometry.translate(0, 0.5, 0);
    rod.geometry.translate(0, 0.5, 0);
    ram.add(barrel, rod);
    ram.userData = { barrel, rod, side };
    rams.push(ram);
  }

  // Loadmaster lights along the aperture sill.
  const lights = [];
  for (const side of [-1, 1]) {
    const lamp = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.06, 0.3), mats.bayLight.clone());
    lamp.position.set(side * 1.35, 0.16, 0.12);
    hinge.add(lamp);
    lights.push(lamp);
  }

  hinge.userData = { main, toeHinge, rams, lights };
  return hinge;
}

/** @param {number} t 0 = sealed, 1 = deployed to the ground */
export function setRampState(ramp, t) {
  const e = THREE.MathUtils.clamp(t, 0, 1);
  const mainT = THREE.MathUtils.smoothstep(e, 0, 0.75);
  const toeT = THREE.MathUtils.smoothstep(e, 0.45, 1);
  ramp.rotation.x = THREE.MathUtils.lerp(CLOSED_MAIN, OPEN_MAIN, mainT);
  ramp.userData.toeHinge.rotation.x = THREE.MathUtils.lerp(CLOSED_TOE, OPEN_TOE, toeT);
  for (const lamp of ramp.userData.lights) {
    lamp.material.emissiveIntensity = 2.4 * e;
  }
}

/**
 * Point the two ramp actuators at their moving attachment points. The rams
 * are siblings of the ramp under the aircraft root, so everything is computed
 * in root space.
 */
export function updateRampRams(ramp) {
  const anchor = new THREE.Vector3();
  const from = new THREE.Vector3();
  const dir = new THREE.Vector3();
  ramp.updateMatrix();
  for (const ram of ramp.userData.rams) {
    const side = ram.userData.side;
    anchor.set(side * 1.42, 0.16, -0.5).applyMatrix4(ramp.matrix);
    from.set(side * 1.62, -0.62, -8.9);
    dir.subVectors(anchor, from);
    const len = Math.max(dir.length(), 1e-4);
    ram.position.copy(from);
    ram.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.divideScalar(len));
    ram.userData.barrel.scale.y = Math.min(len * 0.62, 0.85);
    ram.userData.rod.scale.y = len;
  }
}
