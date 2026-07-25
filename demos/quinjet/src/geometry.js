import * as THREE from 'three';

/**
 * Lofting helpers.
 *
 * Every hard surface on the airframe is built by lofting a stack of rings
 * (closed polygons with an identical vertex count) into a hull. Winding is
 * fixed up automatically: the capped triangle soup is integrated to get a
 * signed volume, and the whole soup is flipped when that volume is negative.
 * That keeps the section tables below readable -- they never have to encode
 * which way "outward" happens to point for a given advance direction.
 */

function triangleSoupVolume(tris) {
  let volume = 0;
  for (const [a, b, c] of tris) {
    volume +=
      a[0] * (b[1] * c[2] - b[2] * c[1]) +
      a[1] * (b[2] * c[0] - b[0] * c[2]) +
      a[2] * (b[0] * c[1] - b[1] * c[0]);
  }
  return volume / 6;
}

function ringCentroid(ring) {
  const c = [0, 0, 0];
  for (const p of ring) {
    c[0] += p[0];
    c[1] += p[1];
    c[2] += p[2];
  }
  return c.map((v) => v / ring.length);
}

/**
 * @param {number[][][]} rings  ordered list of rings, each an array of [x,y,z]
 * @param {object} opts capStart / capEnd toggles, uvScale for the panel map
 * @returns {THREE.BufferGeometry} flat-shadeable, non-indexed geometry
 */
export function loftRings(rings, opts = {}) {
  const { capStart = true, capEnd = true, uvScale = 1, skipEdge = null } = opts;
  const n = rings[0].length;
  const side = [];
  const startCap = [];
  const endCap = [];

  // Per-ring arc length, used for the "around the hull" UV coordinate.
  const arc = rings.map((ring) => {
    const acc = [0];
    for (let i = 1; i <= n; i++) {
      const p = ring[i % n];
      const q = ring[i - 1];
      acc.push(acc[i - 1] + Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]));
    }
    return acc;
  });

  // Per-ring travel, used for the "along the hull" UV coordinate.
  const travel = [0];
  for (let s = 1; s < rings.length; s++) {
    const a = ringCentroid(rings[s - 1]);
    const b = ringCentroid(rings[s]);
    travel.push(travel[s - 1] + Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]));
  }

  const uvs = [];
  // `hidden` still contributes to the volume test (so winding stays correct)
  // but is dropped from the emitted geometry -- that is how the canopy
  // aperture is cut out of the closed fuselage loft.
  const hidden = [];
  for (let s = 0; s < rings.length - 1; s++) {
    const A = rings[s];
    const B = rings[s + 1];
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      if (skipEdge && skipEdge(s, i)) {
        hidden.push([A[i], A[j], B[j]], [A[i], B[j], B[i]]);
        continue;
      }
      side.push([A[i], A[j], B[j]], [A[i], B[j], B[i]]);
      const uA0 = arc[s][i] * uvScale;
      const uA1 = arc[s][i + 1] * uvScale;
      const uB0 = arc[s + 1][i] * uvScale;
      const uB1 = arc[s + 1][i + 1] * uvScale;
      const vA = travel[s] * uvScale;
      const vB = travel[s + 1] * uvScale;
      uvs.push([uA0, vA], [uA1, vA], [uB1, vB]);
      uvs.push([uA0, vA], [uB1, vB], [uB0, vB]);
    }
  }

  const capOf = (ring, reverse) => {
    const c = ringCentroid(ring);
    const tris = [];
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      tris.push(reverse ? [c, ring[j], ring[i]] : [c, ring[i], ring[j]]);
    }
    return tris;
  };
  startCap.push(...capOf(rings[0], true));
  endCap.push(...capOf(rings[rings.length - 1], false));

  const flip = triangleSoupVolume([...startCap, ...side, ...hidden, ...endCap]) < 0;

  const positions = [];
  const uvOut = [];
  const push = (tri, uv) => {
    const order = flip ? [0, 2, 1] : [0, 1, 2];
    for (const k of order) {
      positions.push(tri[k][0], tri[k][1], tri[k][2]);
      uvOut.push(uv ? uv[k][0] : 0, uv ? uv[k][1] : 0);
    }
  };

  if (capStart) for (const t of startCap) push(t, null);
  for (let t = 0; t < side.length; t++) {
    push(side[t], [uvs[t * 3], uvs[t * 3 + 1], uvs[t * 3 + 2]]);
  }
  if (capEnd) for (const t of endCap) push(t, null);

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geom.setAttribute('uv', new THREE.Float32BufferAttribute(uvOut, 2));
  geom.computeVertexNormals();
  return geom;
}

/**
 * Six-sided fuselage station: a flat top deck, chine hard points at the
 * widest part of the hull, and a flat belly. Reads straight out of the
 * station table in parts/fuselage.js.
 */
export function chineRing(z, s) {
  // Edge 7 (the strip between the two inner top vertices) is the one the
  // fuselage omits to open the flight deck up to the canopy.
  const wi = s.wt * TOP_DECK_INNER;
  return [
    [wi, s.yt, z],
    [s.wt, s.yt, z],
    [s.w, s.yc, z],
    [s.wb, s.yb, z],
    [-s.wb, s.yb, z],
    [-s.w, s.yc, z],
    [-s.wt, s.yt, z],
    [-wi, s.yt, z],
  ];
}

/** Fraction of the top-deck half width taken by the canopy aperture. */
export const TOP_DECK_INNER = 0.8;
export const CANOPY_APERTURE_EDGE = 7;

/** Interpolate a chine station table so the hull stays smooth between stations. */
export function lerpStation(a, b, t) {
  const out = {};
  for (const k of Object.keys(a)) out[k] = a[k] + (b[k] - a[k]) * t;
  return out;
}

/**
 * Symmetric wedge cross section used for wings, pylons and fins: a 2D
 * profile in the plane spanned by `along` (chord) and `up` (thickness),
 * placed at `origin`.
 */
export function wedgeRing(origin, chord, thickness, opts = {}) {
  const {
    along = [0, 0, 1],
    up = [0, 1, 0],
    leadingSharp = 0.12,
    trailingSharp = 0.06,
    camber = 0,
  } = opts;
  // (chord fraction, half thickness fraction) around the profile
  const profile = [
    [1, 0],
    [1 - trailingSharp, 0.55],
    [0.55, 1],
    [leadingSharp, 0.6],
    [0, 0],
    [leadingSharp, -0.6],
    [0.55, -1],
    [1 - trailingSharp, -0.55],
  ];
  return profile.map(([c, t]) => {
    const d = chord * c;
    const h = (thickness / 2) * t + camber * (1 - Math.abs(2 * c - 1));
    return [
      origin[0] + along[0] * d + up[0] * h,
      origin[1] + along[1] * d + up[1] * h,
      origin[2] + along[2] * d + up[2] * h,
    ];
  });
}

/** Box with chamfered vertical edges -- the workhorse for consoles and greebles. */
export function chamferBox(w, h, d, chamfer = 0.04) {
  const c = Math.min(chamfer, w / 2 - 1e-3, d / 2 - 1e-3);
  const ring = (y, inset) => {
    const hw = w / 2 - inset;
    const hd = d / 2 - inset;
    return [
      [hw - c, y, hd],
      [hw, y, hd - c],
      [hw, y, -hd + c],
      [hw - c, y, -hd],
      [-hw + c, y, -hd],
      [-hw, y, -hd + c],
      [-hw, y, hd - c],
      [-hw + c, y, hd],
    ];
  };
  return loftRings([ring(-h / 2, c * 0.5), ring(-h / 2 + c, 0), ring(h / 2 - c, 0), ring(h / 2, c * 0.5)]);
}

export function applyMatrix(geom, matrix) {
  geom.applyMatrix4(matrix);
  return geom;
}

export function transformed(geom, { position = [0, 0, 0], rotation = [0, 0, 0], scale = [1, 1, 1] } = {}) {
  const m = new THREE.Matrix4();
  m.compose(
    new THREE.Vector3(...position),
    new THREE.Quaternion().setFromEuler(new THREE.Euler(...rotation)),
    new THREE.Vector3(...scale),
  );
  return applyMatrix(geom.clone(), m);
}
