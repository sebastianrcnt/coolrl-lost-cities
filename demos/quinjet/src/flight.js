import * as THREE from 'three';

/**
 * Flight director.
 *
 * Owns the jet's macro state (parked / hover / cruise) and drives the
 * conversion between them. The nacelle tilt is deliberately rate limited to
 * ~15 deg/s so the VTOL transition takes about six seconds and reads as a
 * mechanical sequence rather than a lerp.
 */

const GROUND_OFFSET = 3.09; // model units from the datum to the wheel contact point
const TILT_RATE = 1 / 6; // full 90 deg conversion in six seconds
const CLIMB_RATE = 9; // m/s

const PROFILES = {
  PARKED: { alt: 0, tilt: 0, gear: 1, throttle: 0.1, speed: 0 },
  HOVER: { alt: 14, tilt: 1, gear: 1, throttle: 0.62, speed: 18 },
  CRUISE: { alt: 46, tilt: 0, gear: 0, throttle: 0.86, speed: 430 },
};

const approach = (current, target, rate, delta) =>
  current + (target - current) * (1 - Math.exp(-rate * delta));

export class FlightDirector {
  constructor(jet) {
    this.jet = jet;
    this.mode = 'PARKED';
    this.overrides = { gear: null, ramp: 0, cloak: false, tilt: null, throttle: null };
    this.autoDemo = false;
    this.demoTimer = 0;
    this.demoStep = 0;
    this.sway = 0;
    this.altitude = 0;
  }

  setMode(mode) {
    if (!PROFILES[mode]) return;
    this.mode = mode;
    // A mode command hands control back to the flight director.
    this.overrides.tilt = null;
    this.overrides.throttle = null;
    // Leaving the ground always stows the ramp; landing opens it again.
    if (mode !== 'PARKED') this.overrides.ramp = 0;
  }

  toggleVtol() {
    this.setMode(this.mode === 'CRUISE' ? 'HOVER' : 'CRUISE');
  }

  toggleGear() {
    const s = this.jet.state;
    const current = this.overrides.gear ?? (s.gear > 0.5 ? 1 : 0);
    this.overrides.gear = current > 0.5 ? 0 : 1;
  }

  toggleRamp() {
    this.overrides.ramp = this.overrides.ramp > 0.5 ? 0 : 1;
  }

  toggleCloak() {
    this.overrides.cloak = !this.overrides.cloak;
  }

  /** Scripted showreel: park -> hover -> cruise -> hover -> land, on a loop. */
  runDemo(delta) {
    const script = [
      { t: 3.0, run: () => this.toggleRamp() },
      { t: 2.5, run: () => this.setMode('HOVER') },
      { t: 7.0, run: () => this.setMode('CRUISE') },
      { t: 12.0, run: () => this.setMode('HOVER') },
      { t: 12.0, run: () => this.setMode('PARKED') },
      { t: 8.0, run: () => this.toggleRamp() },
      { t: 5.0, run: () => {} },
    ];
    this.demoTimer -= delta;
    if (this.demoTimer <= 0) {
      const step = script[this.demoStep % script.length];
      step.run();
      this.demoTimer = step.t;
      this.demoStep += 1;
    }
  }

  update(delta) {
    const s = this.jet.state;
    const p = PROFILES[this.mode];
    if (this.autoDemo) this.runDemo(delta);

    // ---- Conversion --------------------------------------------------------
    const tiltStep = TILT_RATE * delta;
    const tiltError = (this.overrides.tilt ?? p.tilt) - s.tilt;
    s.tilt += THREE.MathUtils.clamp(tiltError, -tiltStep, tiltStep);
    const converting = Math.abs(tiltError) > 0.01;

    // ---- Gear: automatic unless the pilot has taken it over -----------------
    let gearTarget = p.gear;
    if (this.mode === 'CRUISE' && s.tilt > 0.75) gearTarget = 1; // still slow, keep it down
    if (this.overrides.gear !== null) gearTarget = this.overrides.gear;
    if (this.mode === 'PARKED' && this.altitude < 1.5) gearTarget = 1;
    s.gear = approach(s.gear, gearTarget, 1.6, delta);

    // Ramp only opens on the ground, or slowly in a stable hover.
    const rampAllowed = this.altitude < 0.5 || (this.mode === 'HOVER' && !converting);
    s.ramp = approach(s.ramp, rampAllowed ? this.overrides.ramp : 0, 1.1, delta);

    // ---- Altitude, speed, power -------------------------------------------
    const prevAlt = this.altitude;
    const altStep = CLIMB_RATE * delta;
    this.altitude += THREE.MathUtils.clamp(p.alt - this.altitude, -altStep, altStep);
    const climbRate = (this.altitude - prevAlt) / Math.max(delta, 1e-4);

    s.altitude = Math.round(this.altitude * 3.28 * 10) / 10 + (this.mode === 'CRUISE' ? 0 : 0);
    s.speed = approach(s.speed, p.speed, 0.55, delta);

    // Hover and conversion cost far more power than a settled cruise.
    const hoverDemand = s.tilt * 0.9 + Math.max(climbRate, 0) * 0.03;
    const throttleTarget = THREE.MathUtils.clamp(
      Math.max(p.throttle, this.altitude > 0.4 ? hoverDemand : 0.1) + (converting ? 0.12 : 0),
      0,
      1,
    );
    s.throttle = approach(s.throttle, this.overrides.throttle ?? throttleTarget, 2.2, delta);
    s.fuel = Math.max(0.05, s.fuel - delta * 0.0009 * (0.4 + s.throttle));
    s.reactor = approach(s.reactor, 0.55 + s.throttle * 0.42, 0.9, delta);

    // ---- Attitude ----------------------------------------------------------
    this.sway += delta;
    const airborne = this.altitude > 0.4;
    const turbulence = airborne ? 1 : 0;

    // Nose drops as the nacelles come forward; a climb pulls it back up.
    const pitchTarget = airborne
      ? -0.055 * (1 - s.tilt) + climbRate * 0.008 + Math.sin(this.sway * 0.7) * 0.012
      : 0;
    // Gentle demonstration bank once settled in cruise.
    const bank = this.mode === 'CRUISE' && !converting ? Math.sin(this.sway * 0.22) * 0.24 : 0;
    const rollTarget = bank + Math.sin(this.sway * 1.3) * 0.01 * turbulence;
    const yawTarget = bank * 0.5 + Math.sin(this.sway * 0.9) * 0.02 * turbulence;

    s.pitch = approach(s.pitch, pitchTarget, 1.4, delta);
    s.roll = approach(s.roll, rollTarget, 1.1, delta);
    s.yaw = approach(s.yaw, yawTarget, 1.2, delta);
    s.heading = (s.heading + s.roll * delta * 8 + 360) % 360;

    s.cloak = approach(s.cloak, this.overrides.cloak ? 1 : 0, 1.8, delta);
    s.wheelSpin = airborne ? 0 : s.speed * 0.02;

    s.mode = converting ? 'TRANSITION' : this.mode === 'PARKED' && airborne ? 'HOVER' : this.mode;

    // ---- Place the airframe -------------------------------------------------
    const root = this.jet.root;
    const bob = airborne ? Math.sin(this.sway * 1.7) * 0.12 * s.tilt : 0;
    root.position.set(
      Math.sin(this.sway * 0.53) * 0.25 * turbulence * s.tilt,
      GROUND_OFFSET + this.altitude + bob,
      Math.cos(this.sway * 0.41) * 0.3 * turbulence * s.tilt,
    );
    root.rotation.set(s.pitch, 0, s.roll);
  }
}

export { GROUND_OFFSET };
