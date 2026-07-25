import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

/**
 * Camera rig. Every preset except the free orbit is expressed in aircraft
 * space, so the shot keeps its framing while the jet climbs, banks and
 * converts.
 */

const PRESETS = {
  orbit: { label: '외부 궤도', free: true },
  chase: { label: '추격 시점', eye: [7.5, 4.2, -19], look: [0, 0.4, 2] },
  cockpit: { label: '조종석', cockpit: true },
  engine: { label: '엔진 나셀', eye: [9.5, 2.6, 5.2], look: [5.25, -0.3, 0.35], fov: 42 },
  bay: { label: '화물 램프', eye: [3.4, -1.4, -17.5], look: [0, -1.6, -11.5], fov: 46 },
  cinematic: { label: '시네마틱', cinematic: true },
};

export class CameraRig {
  constructor(camera, domElement, jet) {
    this.camera = camera;
    this.jet = jet;
    this.mode = 'orbit';
    this.controls = new OrbitControls(camera, domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.minDistance = 6;
    this.controls.maxDistance = 160;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.target.set(0, 4, 0);

    this.head = { yaw: 0, pitch: 0 };
    this.cineTime = 0;
    this.desired = new THREE.Vector3();
    this.lookAt = new THREE.Vector3();
    this.smoothLook = new THREE.Vector3(0, 4, 0);

    this._dragging = false;
    this._last = { x: 0, y: 0 };
    const onDown = (e) => {
      if (this.mode !== 'cockpit') return;
      this._dragging = true;
      this._last = { x: e.clientX, y: e.clientY };
    };
    const onMove = (e) => {
      if (!this._dragging) return;
      this.head.yaw -= (e.clientX - this._last.x) * 0.0035;
      this.head.pitch += (e.clientY - this._last.y) * 0.0035;
      this.head.yaw = THREE.MathUtils.clamp(this.head.yaw, -1.5, 1.5);
      this.head.pitch = THREE.MathUtils.clamp(this.head.pitch, -0.55, 0.75);
      this._last = { x: e.clientX, y: e.clientY };
    };
    const onUp = () => {
      this._dragging = false;
    };
    domElement.addEventListener('pointerdown', onDown);
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
  }

  static get presets() {
    return PRESETS;
  }

  setMode(mode) {
    if (!PRESETS[mode]) return;
    this.mode = mode;
    const preset = PRESETS[mode];
    this.controls.enabled = !!preset.free;
    const targetFov = preset.fov ?? (preset.cockpit ? 62 : 48);
    this._fovTarget = targetFov;
    if (mode === 'cockpit') this.head = { yaw: 0, pitch: 0.1 };
  }

  update(delta) {
    const preset = PRESETS[this.mode];
    const root = this.jet.root;
    const fovTarget = this._fovTarget ?? 48;
    this.camera.fov += (fovTarget - this.camera.fov) * Math.min(1, delta * 4);
    this.camera.updateProjectionMatrix();

    if (preset.free) {
      // Keep the orbit centre on the aircraft without fighting the user.
      this.controls.target.lerp(root.position.clone().add(new THREE.Vector3(0, 0.5, 0)), 1 - Math.exp(-2 * delta));
      this.controls.update();
      return;
    }

    if (preset.cockpit) {
      const eye = this.jet.pilotEye.clone();
      root.localToWorld(eye);
      this.camera.position.lerp(eye, 1 - Math.exp(-14 * delta));

      const dir = new THREE.Vector3(0, 0, 1)
        .applyAxisAngle(new THREE.Vector3(1, 0, 0), this.head.pitch)
        .applyAxisAngle(new THREE.Vector3(0, 1, 0), this.head.yaw);
      const look = this.jet.pilotEye.clone().add(dir.multiplyScalar(12));
      root.localToWorld(look);
      this.smoothLook.lerp(look, 1 - Math.exp(-12 * delta));
      this.camera.up.set(0, 1, 0).applyQuaternion(root.quaternion);
      this.camera.lookAt(this.smoothLook);
      return;
    }

    if (preset.cinematic) {
      this.cineTime += delta * 0.22;
      const radius = 26 + Math.sin(this.cineTime * 0.7) * 9;
      const height = 6 + Math.sin(this.cineTime * 0.45) * 7;
      this.desired.set(
        root.position.x + Math.cos(this.cineTime) * radius,
        root.position.y + height,
        root.position.z + Math.sin(this.cineTime) * radius,
      );
      this.lookAt.copy(root.position).add(new THREE.Vector3(0, 0.6, 0));
    } else {
      this.desired.set(...preset.eye);
      root.localToWorld(this.desired);
      this.lookAt.set(...preset.look);
      root.localToWorld(this.lookAt);
    }

    this.camera.up.set(0, 1, 0);
    this.camera.position.lerp(this.desired, 1 - Math.exp(-4.5 * delta));
    this.smoothLook.lerp(this.lookAt, 1 - Math.exp(-6 * delta));
    this.camera.lookAt(this.smoothLook);
  }
}
