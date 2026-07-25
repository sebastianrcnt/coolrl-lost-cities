import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

/**
 * Sky dome, helipad, cloud deck and lighting. Everything supports a day/night
 * switch so the emissive detail on the airframe has something to read against.
 */

const SKY_VERT = /* glsl */ `
  varying vec3 vWorldPosition;
  void main() {
    vec4 worldPosition = modelMatrix * vec4(position, 1.0);
    vWorldPosition = worldPosition.xyz;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const SKY_FRAG = /* glsl */ `
  uniform vec3 topColor;
  uniform vec3 horizonColor;
  uniform vec3 bottomColor;
  uniform float offset;
  varying vec3 vWorldPosition;
  void main() {
    float h = normalize(vWorldPosition + vec3(0.0, offset, 0.0)).y;
    vec3 sky = mix(horizonColor, topColor, pow(max(h, 0.0), 0.55));
    sky = mix(sky, bottomColor, pow(max(-h, 0.0), 0.4));
    gl_FragColor = vec4(sky, 1.0);
  }
`;

/** Tiled apron concrete for the wide ground plane. */
function apronTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 512;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#3a3d42';
  ctx.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 600; i++) {
    ctx.fillStyle = `rgba(255,255,255,${Math.random() * 0.035})`;
    ctx.fillRect(Math.random() * 512, Math.random() * 512, Math.random() * 26 + 4, Math.random() * 26 + 4);
  }
  ctx.strokeStyle = 'rgba(0,0,0,0.45)';
  ctx.lineWidth = 4;
  ctx.strokeRect(0, 0, 512, 512);
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(256, 0);
  ctx.lineTo(256, 512);
  ctx.moveTo(0, 256);
  ctx.lineTo(512, 256);
  ctx.stroke();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(46, 46);
  tex.anisotropy = 8;
  return tex;
}

/** The landing circle, the "H" and the hazard chevrons, on their own decal disc. */
function padTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 1024;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#33363b';
  ctx.fillRect(0, 0, 1024, 1024);
  for (let i = 0; i < 700; i++) {
    ctx.fillStyle = `rgba(255,255,255,${Math.random() * 0.03})`;
    ctx.fillRect(Math.random() * 1024, Math.random() * 1024, Math.random() * 30 + 5, Math.random() * 30 + 5);
  }

  ctx.strokeStyle = 'rgba(0,0,0,0.35)';
  ctx.lineWidth = 3;
  for (let i = 0; i <= 6; i++) {
    const p = (i / 6) * 1024;
    ctx.beginPath();
    ctx.moveTo(p, 0);
    ctx.lineTo(p, 1024);
    ctx.moveTo(0, p);
    ctx.lineTo(1024, p);
    ctx.stroke();
  }

  ctx.strokeStyle = '#cfc9b6';
  ctx.lineWidth = 14;
  ctx.beginPath();
  ctx.arc(512, 512, 330, 0, Math.PI * 2);
  ctx.stroke();

  ctx.lineWidth = 40;
  ctx.beginPath();
  ctx.moveTo(400, 350);
  ctx.lineTo(400, 674);
  ctx.moveTo(624, 350);
  ctx.lineTo(624, 674);
  ctx.moveTo(400, 512);
  ctx.lineTo(624, 512);
  ctx.stroke();

  ctx.fillStyle = '#b99a35';
  for (let i = 0; i < 24; i++) {
    ctx.save();
    ctx.translate(512, 512);
    ctx.rotate((i / 24) * Math.PI * 2);
    ctx.fillRect(-16, -486, 32, 46);
    ctx.restore();
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

function cloudTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 512;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#5b6c80';
  ctx.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 260; i++) {
    const x = Math.random() * 512;
    const y = Math.random() * 512;
    const r = 20 + Math.random() * 70;
    const g = ctx.createRadialGradient(x, y, 0, x, y, r);
    const a = 0.05 + Math.random() * 0.2;
    g.addColorStop(0, `rgba(255,255,255,${a})`);
    g.addColorStop(1, 'rgba(255,255,255,0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(6, 6);
  return tex;
}

export function buildEnvironment(scene, renderer) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envRT = pmrem.fromScene(new RoomEnvironment(), 0.04);
  scene.environment = envRT.texture;

  const sky = new THREE.Mesh(
    new THREE.SphereGeometry(900, 32, 20),
    new THREE.ShaderMaterial({
      uniforms: {
        topColor: { value: new THREE.Color(0x2a5c96) },
        horizonColor: { value: new THREE.Color(0xa8c3d8) },
        bottomColor: { value: new THREE.Color(0x22262b) },
        offset: { value: 30 },
      },
      vertexShader: SKY_VERT,
      fragmentShader: SKY_FRAG,
      side: THREE.BackSide,
      depthWrite: false,
    }),
  );
  scene.add(sky);

  const hemi = new THREE.HemisphereLight(0xbdd6ef, 0x2b2f34, 1.2);
  scene.add(hemi);

  const sun = new THREE.DirectionalLight(0xfff0dc, 3.2);
  sun.position.set(38, 46, 26);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.camera.near = 1;
  sun.shadow.camera.far = 160;
  const s = 34;
  Object.assign(sun.shadow.camera, { left: -s, right: s, top: s, bottom: -s });
  sun.shadow.camera.updateProjectionMatrix();
  sun.shadow.bias = -0.0006;
  sun.shadow.normalBias = 0.05;
  scene.add(sun);
  scene.add(sun.target);

  const fill = new THREE.DirectionalLight(0x88aacc, 0.7);
  fill.position.set(-30, 18, -34);
  scene.add(fill);

  const ground = new THREE.Mesh(
    new THREE.CircleGeometry(400, 64),
    new THREE.MeshStandardMaterial({ map: apronTexture(), roughness: 0.94, metalness: 0.05 }),
  );
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  scene.add(ground);

  // Helipad markings sit on their own disc just above the apron.
  const pad = new THREE.Mesh(
    new THREE.CircleGeometry(30, 64),
    new THREE.MeshStandardMaterial({ map: padTexture(), roughness: 0.9, metalness: 0.05 }),
  );
  pad.rotation.x = -Math.PI / 2;
  pad.position.y = 0.01;
  pad.receiveShadow = true;
  scene.add(pad);

  // Pad edge lights.
  const padLights = [];
  const lampMat = new THREE.MeshStandardMaterial({ color: 0x101418, emissive: 0x39ff7a, emissiveIntensity: 2, roughness: 0.6 });
  for (let i = 0; i < 24; i++) {
    const a = (i / 24) * Math.PI * 2;
    const lamp = new THREE.Mesh(new THREE.SphereGeometry(0.28, 12, 10), lampMat);
    lamp.position.set(Math.cos(a) * 26, 0.28, Math.sin(a) * 26);
    scene.add(lamp);
    padLights.push(lamp);
  }

  const cloudMat = new THREE.MeshBasicMaterial({ map: cloudTexture(), transparent: true, opacity: 0.0, depthWrite: false });
  const clouds = new THREE.Mesh(new THREE.PlaneGeometry(1400, 1400), cloudMat);
  clouds.rotation.x = -Math.PI / 2;
  clouds.position.y = 18;
  scene.add(clouds);

  scene.fog = new THREE.FogExp2(0x9fb6cc, 0.0032);

  const state = { night: false };

  function setNight(night) {
    state.night = night;
    const u = sky.material.uniforms;
    if (night) {
      u.topColor.value.set(0x04070f);
      u.horizonColor.value.set(0x16233a);
      u.bottomColor.value.set(0x05070a);
      sun.intensity = 0.25;
      sun.color.set(0x9fb8ff);
      hemi.intensity = 0.22;
      fill.intensity = 0.12;
      scene.fog.color.set(0x0a1018);
      scene.fog.density = 0.0042;
      lampMat.emissiveIntensity = 5;
      cloudMat.color.set(0x2a3346);
    } else {
      u.topColor.value.set(0x2a5c96);
      u.horizonColor.value.set(0xa8c3d8);
      u.bottomColor.value.set(0x22262b);
      sun.intensity = 3.2;
      sun.color.set(0xfff0dc);
      hemi.intensity = 1.2;
      fill.intensity = 0.7;
      scene.fog.color.set(0x9fb6cc);
      scene.fog.density = 0.0032;
      lampMat.emissiveIntensity = 2;
      cloudMat.color.set(0xffffff);
    }
  }

  /** @param {number} altitude aircraft height, used to fade in the cloud deck */
  function update(delta, altitude) {
    cloudMat.map.offset.x += delta * 0.006;
    cloudMat.opacity = THREE.MathUtils.clamp((altitude - 14) / 22, 0, 0.85);
    clouds.position.y = Math.min(altitude - 8, 16);
    const blink = (Math.sin(performance.now() * 0.002) + 1) * 0.5;
    lampMat.emissiveIntensity = (state.night ? 4 : 1.6) + blink * 0.8;
  }

  return { sky, sun, hemi, ground, pad, padLights, clouds, setNight, update, state };
}
