import * as THREE from 'three';
import { chamferBox, transformed } from '../geometry.js';

/**
 * Tricycle landing gear. Each leg is modelled in its extended pose and hangs
 * off a retraction pivot, so `extension` in [0,1] is just a lerp of the pivot
 * rotation -- 0 tucks the leg into its bay, 1 puts it on the ground.
 */

const GROUND_Y = -3.09; // datum-relative ground plane when the jet is parked

function buildWheel(mats, radius = 0.38, width = 0.26) {
  const wheel = new THREE.Group();
  const tire = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, width, 24), mats.rubber);
  tire.rotation.z = Math.PI / 2;
  tire.castShadow = true;
  wheel.add(tire);

  const hub = new THREE.Mesh(new THREE.CylinderGeometry(radius * 0.52, radius * 0.52, width + 0.03, 16), mats.steel);
  hub.rotation.z = Math.PI / 2;
  wheel.add(hub);

  for (const s of [-1, 1]) {
    const disc = new THREE.Mesh(new THREE.CylinderGeometry(radius * 0.3, radius * 0.3, 0.04, 12), mats.chrome);
    disc.rotation.z = Math.PI / 2;
    disc.position.x = s * (width / 2 + 0.02);
    wheel.add(disc);
  }
  return wheel;
}

function buildLeg(mats, { strutLength, wheelRadius, twin }) {
  const leg = new THREE.Group();

  const oleo = new THREE.Mesh(
    new THREE.CylinderGeometry(0.11, 0.13, strutLength, 14),
    mats.trim,
  );
  oleo.position.y = -strutLength / 2;
  oleo.castShadow = true;
  leg.add(oleo);

  // Polished inner piston, visible where the oleo is extended.
  const piston = new THREE.Mesh(new THREE.CylinderGeometry(0.075, 0.075, strutLength * 0.45, 12), mats.chrome);
  piston.position.y = -strutLength * 0.8;
  leg.add(piston);

  // Torque link: two short arms with a knee joint.
  const upperLink = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.36, 0.05), mats.steel);
  upperLink.position.set(0, -strutLength * 0.55, 0.14);
  upperLink.rotation.x = 0.5;
  leg.add(upperLink);
  const lowerLink = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.36, 0.05), mats.steel);
  lowerLink.position.set(0, -strutLength * 0.82, 0.14);
  lowerLink.rotation.x = -0.5;
  leg.add(lowerLink);

  // Drag brace back to the bay roof.
  const brace = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.055, strutLength * 0.85, 10), mats.steel);
  brace.position.set(0, -strutLength * 0.42, -0.35);
  brace.rotation.x = -0.42;
  leg.add(brace);

  const axle = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, twin ? 0.9 : 0.5, 10), mats.steel);
  axle.rotation.z = Math.PI / 2;
  axle.position.y = -strutLength;
  leg.add(axle);

  const wheels = [];
  const offsets = twin ? [-0.3, 0.3] : [0];
  for (const dx of offsets) {
    const wheel = buildWheel(mats, wheelRadius);
    wheel.position.set(dx, -strutLength, 0);
    leg.add(wheel);
    wheels.push(wheel);
  }
  leg.userData.wheels = wheels;
  return leg;
}

function buildDoor(mats, w, d, hingeX, side) {
  const hinge = new THREE.Group();
  hinge.position.x = hingeX;
  const door = new THREE.Mesh(
    transformed(chamferBox(w, 0.07, d, 0.04), { position: [side * w / 2, 0, 0] }),
    mats.hullDark,
  );
  hinge.add(door);
  return hinge;
}

export function buildLandingGear(mats) {
  const group = new THREE.Group();
  group.name = 'landingGear';
  const legs = [];
  const doors = [];

  // ---- Nose gear: retracts forward into the chin bay ----------------------
  const nosePivot = new THREE.Group();
  nosePivot.position.set(0, -1.15, 6.1);
  const noseLeg = buildLeg(mats, { strutLength: 1.64, wheelRadius: 0.3, twin: true });
  nosePivot.add(noseLeg);

  const taxiLight = new THREE.Mesh(new THREE.SphereGeometry(0.08, 12, 10), mats.navWhite.clone());
  taxiLight.position.set(0, -0.55, 0.2);
  nosePivot.add(taxiLight);
  const taxiBeam = new THREE.SpotLight(0xfff2d0, 0, 40, 0.45, 0.6, 1.4);
  taxiBeam.position.set(0, -0.55, 0.25);
  taxiBeam.target.position.set(0, -2.2, 14);
  nosePivot.add(taxiBeam, taxiBeam.target);

  group.add(nosePivot);
  legs.push({ pivot: nosePivot, retracted: { x: -1.48, z: 0 }, leg: noseLeg });
  group.userData.taxiBeam = taxiBeam;
  group.userData.taxiLight = taxiLight;

  const noseDoorL = buildDoor(mats, 0.6, 2.0, -0.42, -1);
  const noseDoorR = buildDoor(mats, 0.6, 2.0, 0.42, 1);
  noseDoorL.position.set(-0.42, -1.28, 6.1);
  noseDoorR.position.set(0.42, -1.28, 6.1);
  group.add(noseDoorL, noseDoorR);
  doors.push({ hinge: noseDoorL, open: { z: 1.15 } }, { hinge: noseDoorR, open: { z: -1.15 } });

  // ---- Main gear: retracts inboard into the belly bays --------------------
  for (const side of [-1, 1]) {
    const pivot = new THREE.Group();
    pivot.position.set(side * 2.05, -1.42, -2.4);
    const leg = buildLeg(mats, { strutLength: 1.25, wheelRadius: 0.42, twin: true });
    pivot.add(leg);
    group.add(pivot);
    legs.push({ pivot, retracted: { x: 0, z: side * -1.48 }, leg });

    const door = buildDoor(mats, 0.85, 2.4, side * 1.35, side);
    door.position.set(side * 1.35, -1.5, -2.4);
    group.add(door);
    doors.push({ hinge: door, open: { z: side * -1.2 } });
  }

  group.userData.legs = legs;
  group.userData.doors = doors;
  group.userData.groundY = GROUND_Y;

  return group;
}

/** @param {number} t 0 = fully retracted, 1 = down and locked */
export function setGearExtension(gear, t) {
  const e = THREE.MathUtils.clamp(t, 0, 1);
  // Doors lead the legs: they swing open over the first third of the cycle.
  const doorT = THREE.MathUtils.smoothstep(e, 0, 0.35);
  const legT = THREE.MathUtils.smoothstep(e, 0.2, 1);

  for (const { pivot, retracted } of gear.userData.legs) {
    pivot.rotation.x = retracted.x * (1 - legT);
    pivot.rotation.z = retracted.z * (1 - legT);
  }
  for (const { hinge, open } of gear.userData.doors) {
    hinge.rotation.z = open.z * doorT;
  }
  if (gear.userData.taxiBeam) {
    gear.userData.taxiBeam.intensity = 90 * legT;
    gear.userData.taxiLight.material.emissiveIntensity = 5 * legT;
  }
}

export function spinWheels(gear, delta, speed) {
  for (const { leg } of gear.userData.legs) {
    for (const wheel of leg.userData.wheels) {
      wheel.rotation.x -= (speed * delta) / 0.4;
    }
  }
}
