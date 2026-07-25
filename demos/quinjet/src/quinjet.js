import * as THREE from 'three';
import { createMaterials, glowTexture } from './materials.js';
import { ScreenBank } from './instruments.js';
import { buildFuselage, buildCargoBay } from './parts/fuselage.js';
import { buildWings } from './parts/wings.js';
import { buildTail } from './parts/tail.js';
import { buildNacelle, buildTiltRam, updateTiltRam } from './parts/nacelles.js';
import { buildLandingGear, setGearExtension, spinWheels } from './parts/gear.js';
import { buildRamp, setRampState, updateRampRams } from './parts/ramp.js';
import { buildCanopy, buildCockpitInterior } from './parts/cockpit.js';

const RAM_BASE = { x: 4.6, y: -1.35, z: 1.4 };

/**
 * The complete airframe. `state` is written by the flight director in
 * flight.js and consumed here once per frame to pose every moving part.
 */
export class Quinjet {
  constructor() {
    this.root = new THREE.Group();
    this.root.name = 'quinjet';
    this.mats = createMaterials();
    this.screens = new ScreenBank();

    this.fuselage = buildFuselage(this.mats);
    this.cargoBay = buildCargoBay(this.mats);
    this.wings = buildWings(this.mats);
    this.tail = buildTail(this.mats);
    this.gear = buildLandingGear(this.mats);
    this.ramp = buildRamp(this.mats);
    this.canopy = buildCanopy(this.mats);
    this.cockpit = buildCockpitInterior(this.mats, this.screens);

    this.nacelles = [buildNacelle(-1, this.mats), buildNacelle(1, this.mats)];
    this.tiltRams = [buildTiltRam(-1, this.mats), buildTiltRam(1, this.mats)];

    this.root.add(
      this.fuselage,
      this.cargoBay,
      this.wings,
      this.tail,
      this.gear,
      this.ramp,
      this.canopy,
      this.cockpit,
      ...this.nacelles,
      ...this.tiltRams,
      ...this.ramp.userData.rams,
    );

    // Exhaust bloom sprites sit on top of the plume cones.
    const glowMap = glowTexture();
    this.glows = this.nacelles.map((n) => {
      const sprite = new THREE.Sprite(
        new THREE.SpriteMaterial({ map: glowMap, color: 0x9fd8ff, blending: THREE.AdditiveBlending, depthWrite: false }),
      );
      sprite.scale.setScalar(2.6);
      sprite.position.set(0, 0, -3.1);
      n.userData.plumeGlow = sprite;
      n.userData.pivot.add(sprite);
      return sprite;
    });

    this.state = {
      tilt: 1,
      gear: 1,
      ramp: 0,
      throttle: 0.25,
      pitch: 0,
      roll: 0,
      yaw: 0,
      speed: 0,
      altitude: 0,
      heading: 42,
      mode: 'PARKED',
      cloak: 0,
      fuel: 0.86,
      reactor: 0.72,
      time: 0,
      wheelSpin: 0,
    };

    this.cloakMaterials = [
      this.mats.hull,
      this.mats.hullSmooth,
      this.mats.hullDark,
      this.mats.trim,
      this.mats.engineHot,
      this.mats.steel,
      this.mats.rubber,
    ];
    for (const m of this.cloakMaterials) m.transparent = true;

    this.root.traverse((o) => {
      if (o.isMesh) o.frustumCulled = true;
    });
  }

  /** Eye point of the left-seat pilot, in aircraft space. */
  get pilotEye() {
    return new THREE.Vector3(-0.6, this.cockpit.userData.deckY + 1.2, 5.9);
  }

  update(delta, s = this.state) {
    s.time += delta;

    // ---- Nacelle tilt ------------------------------------------------------
    const tiltAngle = -s.tilt * Math.PI * 0.5;
    for (const n of this.nacelles) {
      const ud = n.userData;
      ud.pivot.rotation.x = tiltAngle;

      // Fan spins with commanded thrust; hover needs more mass flow.
      const rpm = 6 + s.throttle * 42 + s.tilt * 8;
      ud.fan.rotation.z += rpm * delta;

      // Plume length and brightness track the throttle.
      const power = THREE.MathUtils.clamp(s.throttle * (0.55 + s.tilt * 0.65), 0, 1.4);
      const visible = power > 0.06;
      ud.plume.visible = visible;
      ud.plumeGlow.visible = visible;
      if (visible) {
        const flicker = 0.92 + Math.sin(s.time * 47 + ud.side) * 0.05 + Math.sin(s.time * 23.3) * 0.03;
        ud.plume.scale.set(0.85 + power * 0.35, 0.85 + power * 0.35, (0.35 + power * 1.0) * flicker);
        for (const m of ud.plume.userData.materials) m.opacity = 0.35 + power * 0.5;
        ud.plumeGlow.material.opacity = (0.3 + power * 0.5) * flicker;
        ud.plumeGlow.scale.setScalar(1.8 + power * 1.8);
      }
      ud.hotCore.material.emissiveIntensity = 1.5 + power * 6;
      ud.exhaustLight.intensity = power * 90;

      // Nozzle petals squeeze shut as thrust comes off.
      for (const petal of ud.petals) {
        petal.children[0].rotation.x = -0.34 + power * 0.22;
      }
    }
    for (const core of this.tail.userData.rearThrusters) {
      core.material.emissiveIntensity = 0.6 + s.throttle * 3 * (1 - s.tilt * 0.5);
    }

    // ---- Tilt actuators ----------------------------------------------------
    const from = new THREE.Vector3();
    const to = new THREE.Vector3();
    this.nacelles.forEach((n, i) => {
      const side = n.userData.side;
      from.set(side * RAM_BASE.x, RAM_BASE.y, RAM_BASE.z);
      // Both rams live under root, so the moving anchor is converted back
      // into root space rather than being used as a world position.
      n.userData.ramAnchor.getWorldPosition(to);
      this.root.worldToLocal(to);
      updateTiltRam(this.tiltRams[i], from, to);
    });

    // ---- Gear, ramp --------------------------------------------------------
    setGearExtension(this.gear, s.gear);
    setRampState(this.ramp, s.ramp);
    updateRampRams(this.ramp);
    if (s.wheelSpin > 0.01) spinWheels(this.gear, delta, s.wheelSpin);

    // ---- Control surfaces --------------------------------------------------
    const elevons = this.wings.userData.elevons;
    elevons[0].rotation.x = s.pitch * 0.45 - s.roll * 0.45; // port
    elevons[1].rotation.x = s.pitch * 0.45 + s.roll * 0.45; // starboard
    for (const rudder of this.tail.userData.rudders) {
      rudder.quaternion.setFromAxisAngle(rudder.userData.axis, -s.yaw * 0.4);
    }

    // ---- Cockpit controls mirror the same inputs ---------------------------
    for (const yoke of this.cockpit.userData.yokes) {
      yoke.userData.roll.rotation.z = -s.roll * 0.8;
      yoke.userData.column.rotation.x = -0.22 - s.pitch * 0.28;
      yoke.rotation.x = -s.pitch * 0.12;
    }
    for (const { pedal, foot } of this.cockpit.userData.pedals) {
      pedal.position.z = 6.88 - s.yaw * foot * 0.09;
    }
    for (const lever of this.cockpit.userData.throttles) {
      lever.rotation.x = -0.5 + s.throttle * 0.85;
    }
    this.cockpit.userData.tiltLever.rotation.x = -0.55 + s.tilt * 1.0;

    for (const { mesh, label } of this.cockpit.userData.cautionLamps) {
      let on = 0;
      if (label === 'VTOL') on = s.mode === 'TRANSITION' ? 1 : 0;
      if (label === 'GEAR') on = s.gear > 0.02 && s.gear < 0.98 ? 1 : 0;
      if (label === 'BAY') on = s.ramp > 0.02 ? 1 : 0;
      if (label === 'MASTER') on = s.mode === 'TRANSITION' || s.ramp > 0.02 ? 1 : 0;
      const blink = on ? 0.55 + 0.45 * Math.sin(s.time * 9) : 0;
      mesh.material.emissiveIntensity = 0.12 + blink * 2.4;
    }

    // ---- Lighting ----------------------------------------------------------
    const navLights = [...this.wings.userData.navLights, ...this.tail.userData.navLights];
    const strobePhase = (s.time % 1.4) / 1.4;
    for (const light of navLights) {
      if (light.kind === 'strobe') {
        const on = strobePhase < 0.06 || (strobePhase > 0.12 && strobePhase < 0.18);
        light.mesh.material.emissiveIntensity = on ? 14 : 0.2;
      } else {
        light.mesh.material.emissiveIntensity = 3 + Math.sin(s.time * 2.5) * 0.4;
      }
    }

    // ---- Stealth field -----------------------------------------------------
    const cloak = THREE.MathUtils.clamp(s.cloak, 0, 1);
    for (const m of this.cloakMaterials) {
      m.opacity = 1 - cloak * 0.88;
    }
    this.mats.glass.opacity = 0.55 - cloak * 0.4;

    // ---- Displays ----------------------------------------------------------
    this.screens.update(delta, s);
    this.cockpit.userData.hud.draw(s);
  }
}
