// Dependency-free rigid point-cloud registration, runnable in the browser and in Node.
//
// This is a small, readable re-implementation of the same two-stage idea used by
// src/align_fragments.py (Open3D FPFH + RANSAC, then ICP), so the method can be
// tested and demonstrated without Open3D, Python or large scans:
//
//   1. Global stage: rotation-invariant local shape descriptors (covariance
//      eigenvalue ratios at three scales), descriptor matching, and RANSAC over
//      3-point correspondences with a pairwise-distance consistency check.
//   2. Local stage: trimmed point-to-point ICP. Each step solves the optimal
//      rotation in closed form with Horn's quaternion method (no SVD needed).
//
// Everything is seeded, so every number reported in the README can be rerun.

// ---------- random ----------
export function mulberry32(seed) {
  let s = seed >>> 0;
  return function () {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export function gaussian(rand) {
  const u = Math.max(rand(), 1e-12), v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// ---------- small linear algebra ----------
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a) => Math.sqrt(dot(a, a));
const dist2 = (a, b) => { const x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2]; return x * x + y * y + z * z; };
export const IDENTITY = { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [0, 0, 0] };

export function applyR(R, p) {
  return [R[0] * p[0] + R[1] * p[1] + R[2] * p[2], R[3] * p[0] + R[4] * p[1] + R[5] * p[2], R[6] * p[0] + R[7] * p[1] + R[8] * p[2]];
}
export function apply(T, p) { const q = applyR(T.R, p); return [q[0] + T.t[0], q[1] + T.t[1], q[2] + T.t[2]]; }
export function applyAll(T, pts) { return pts.map((p) => apply(T, p)); }
export function mulR(A, B) {
  const C = new Array(9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) C[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j];
  return C;
}
export const transposeR = (R) => [R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]];
// (A ∘ B)(p) = A(B(p))
export function compose(A, B) { return { R: mulR(A.R, B.R), t: apply(A, B.t) }; }
export function invert(T) { const Rt = transposeR(T.R); const t = applyR(Rt, T.t); return { R: Rt, t: [-t[0], -t[1], -t[2]] }; }

export function axisAngle(axis, rad) {
  const n = norm(axis), [x, y, z] = [axis[0] / n, axis[1] / n, axis[2] / n];
  const c = Math.cos(rad), s = Math.sin(rad), C = 1 - c;
  return [c + x * x * C, x * y * C - z * s, x * z * C + y * s, y * x * C + z * s, c + y * y * C, y * z * C - x * s, z * x * C - y * s, z * y * C + x * s, c + z * z * C];
}
export function randomAxis(rand) {
  const z = 2 * rand() - 1, phi = 2 * Math.PI * rand(), r = Math.sqrt(1 - z * z);
  return [r * Math.cos(phi), r * Math.sin(phi), z];
}
export function rotationAngleDeg(R) {
  const c = Math.min(1, Math.max(-1, (R[0] + R[4] + R[8] - 1) / 2));
  return (Math.acos(c) * 180) / Math.PI;
}

// Cyclic Jacobi eigen-decomposition of a small symmetric matrix (row-major n*n).
export function jacobiEigen(Ain, n) {
  const A = Ain.slice(), V = new Array(n * n).fill(0);
  for (let i = 0; i < n; i++) V[i * n + i] = 1;
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += A[i * n + j] ** 2;
    if (off < 1e-22) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      const apq = A[p * n + q];
      if (Math.abs(apq) < 1e-300) continue;
      const theta = (A[q * n + q] - A[p * n + p]) / (2 * apq);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) {
        const akp = A[k * n + p], akq = A[k * n + q];
        A[k * n + p] = c * akp - s * akq; A[k * n + q] = s * akp + c * akq;
      }
      for (let k = 0; k < n; k++) {
        const apk = A[p * n + k], aqk = A[q * n + k];
        A[p * n + k] = c * apk - s * aqk; A[q * n + k] = s * apk + c * aqk;
      }
      for (let k = 0; k < n; k++) {
        const vkp = V[k * n + p], vkq = V[k * n + q];
        V[k * n + p] = c * vkp - s * vkq; V[k * n + q] = s * vkp + c * vkq;
      }
    }
  }
  const values = Array.from({ length: n }, (_, i) => A[i * n + i]);
  const vectors = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, k) => V[k * n + i]));
  return { values, vectors };
}

export const centroid = (pts) => { const c = [0, 0, 0]; for (const p of pts) { c[0] += p[0]; c[1] += p[1]; c[2] += p[2]; } return [c[0] / pts.length, c[1] / pts.length, c[2] / pts.length]; };

// Least-squares rigid transform mapping src[i] -> dst[i] (Horn 1987, unit quaternions).
export function bestRigid(src, dst) {
  const cs = centroid(src), cd = centroid(dst);
  let Sxx = 0, Sxy = 0, Sxz = 0, Syx = 0, Syy = 0, Syz = 0, Szx = 0, Szy = 0, Szz = 0;
  for (let i = 0; i < src.length; i++) {
    const a = sub(src[i], cs), b = sub(dst[i], cd);
    Sxx += a[0] * b[0]; Sxy += a[0] * b[1]; Sxz += a[0] * b[2];
    Syx += a[1] * b[0]; Syy += a[1] * b[1]; Syz += a[1] * b[2];
    Szx += a[2] * b[0]; Szy += a[2] * b[1]; Szz += a[2] * b[2];
  }
  const N = [
    Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx,
    Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz,
    Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy,
    Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz,
  ];
  const { values, vectors } = jacobiEigen(N, 4);
  const [w, x, y, z] = vectors[values.indexOf(Math.max(...values))];
  const R = [
    w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z,
  ];
  const rc = applyR(R, cs);
  return { R, t: [cd[0] - rc[0], cd[1] - rc[1], cd[2] - rc[2]] };
}

// ---------- spatial hash for nearest neighbours ----------
export class Grid {
  constructor(points, cell) {
    this.points = points; this.cell = cell; this.map = new Map();
    points.forEach((p, i) => {
      const k = this.key(this.idx(p));
      if (!this.map.has(k)) this.map.set(k, []);
      this.map.get(k).push(i);
    });
  }
  idx(p) { return [Math.floor(p[0] / this.cell), Math.floor(p[1] / this.cell), Math.floor(p[2] / this.cell)]; }
  key(c) { return `${c[0]},${c[1]},${c[2]}`; }
  // Indices within radius r of p.
  radius(p, r) {
    const out = [], c = this.idx(p), k = Math.ceil(r / this.cell), r2 = r * r;
    for (let dx = -k; dx <= k; dx++) for (let dy = -k; dy <= k; dy++) for (let dz = -k; dz <= k; dz++) {
      const b = this.map.get(this.key([c[0] + dx, c[1] + dy, c[2] + dz]));
      if (b) for (const i of b) if (dist2(p, this.points[i]) <= r2) out.push(i);
    }
    return out;
  }
  // Nearest point (index, squared distance); searches growing shells, capped at maxShell.
  nearest(p, maxShell = 64) {
    const c = this.idx(p);
    let best = -1, bd = Infinity;
    for (let s = 0; s <= maxShell; s++) {
      for (let dx = -s; dx <= s; dx++) for (let dy = -s; dy <= s; dy++) for (let dz = -s; dz <= s; dz++) {
        if (Math.max(Math.abs(dx), Math.abs(dy), Math.abs(dz)) !== s) continue;
        const b = this.map.get(this.key([c[0] + dx, c[1] + dy, c[2] + dz]));
        if (b) for (const i of b) { const d = dist2(p, this.points[i]); if (d < bd) { bd = d; best = i; } }
      }
      // Any unseen point is at least s*cell away.
      if (best >= 0 && bd <= (s * this.cell) ** 2) break;
    }
    return [best, bd];
  }
}

// ---------- synthetic artifact ----------
// A scan-like surface: an anisotropic ellipsoid with random Gaussian bumps, so it
// has no rotational symmetry for the registration to exploit or get confused by.
export function makeStone({ seed = 1, n = 2400, bumps = 14, noise = 0 } = {}) {
  const rand = mulberry32(seed);
  const centres = Array.from({ length: bumps }, () => ({ c: randomAxis(rand), a: (rand() - 0.35) * 0.35, w: 0.04 + rand() * 0.12 }));
  const pts = [];
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < n; i++) {
    const z = 1 - (2 * (i + 0.5)) / n, r = Math.sqrt(1 - z * z), th = golden * i + rand() * 0.3;
    const u = [r * Math.cos(th), r * Math.sin(th), z];
    let rad = 1;
    for (const b of centres) rad += b.a * Math.exp(-(1 - dot(u, b.c)) / b.w);
    const p = [1.3 * rad * u[0], 1.0 * rad * u[1], 0.8 * rad * u[2]];
    if (noise) for (let k = 0; k < 3; k++) p[k] += noise * gaussian(rand);
    pts.push(p);
  }
  return pts;
}

// Split the surface into k Voronoi patches ("fragments") around random surface seeds.
export function shatter(points, k, seed = 2) {
  const rand = mulberry32(seed);
  const seeds = [];
  while (seeds.length < k) {
    const s = points[Math.floor(rand() * points.length)];
    if (seeds.every((q) => dist2(q, s) > 0.5)) seeds.push(s);
  }
  const frags = seeds.map(() => []);
  for (const p of points) {
    let bi = 0, bd = Infinity;
    seeds.forEach((s, i) => { const d = dist2(p, s); if (d < bd) { bd = d; bi = i; } });
    frags[bi].push(p);
  }
  return frags;
}

// Rotate a fragment by angleDeg about a random axis through its own centroid, then shift.
export function scramble(frag, angleDeg, rand, shift = 0.1) {
  const c = centroid(frag);
  const R = axisAngle(randomAxis(rand), (angleDeg * Math.PI) / 180);
  const d = randomAxis(rand);
  const rc = applyR(R, c);
  const T = { R, t: [c[0] - rc[0] + shift * d[0], c[1] - rc[1] + shift * d[1], c[2] - rc[2] + shift * d[2]] };
  return { points: applyAll(T, frag), truth: invert(T) };
}

export function addNoise(pts, sigma, rand) {
  return sigma ? pts.map((p) => [p[0] + sigma * gaussian(rand), p[1] + sigma * gaussian(rand), p[2] + sigma * gaussian(rand)]) : pts;
}

// ---------- ICP ----------
function solve(A, bvec, n) {
  const M = A.map((row, i) => [...row, bvec[i]]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    [M[c], M[piv]] = [M[piv], M[c]];
    if (Math.abs(M[c][c]) < 1e-12) return null;
    for (let r = 0; r < n; r++) if (r !== c) {
      const k = M[r][c] / M[c][c];
      for (let j = c; j <= n; j++) M[r][j] -= k * M[c][j];
    }
  }
  return M.map((row, i) => row[n] / row[i]);
}

// Linearised point-to-plane step (as in Open3D's TransformationEstimationPointToPlane).
export function pointToPlaneStep(P, Q, N) {
  const A = Array.from({ length: 6 }, () => new Array(6).fill(0)), bv = new Array(6).fill(0);
  for (let i = 0; i < P.length; i++) {
    const p = P[i], n = N[i];
    const cx = [p[1] * n[2] - p[2] * n[1], p[2] * n[0] - p[0] * n[2], p[0] * n[1] - p[1] * n[0]];
    const J = [cx[0], cx[1], cx[2], n[0], n[1], n[2]];
    const r = dot(sub(p, Q[i]), n);
    for (let u = 0; u < 6; u++) { bv[u] -= J[u] * r; for (let v = 0; v < 6; v++) A[u][v] += J[u] * J[v]; }
  }
  const x = solve(A, bv, 6);
  if (!x) return IDENTITY;
  const w = [x[0], x[1], x[2]], ang = norm(w);
  return { R: ang > 1e-12 ? axisAngle(w, ang) : IDENTITY.R, t: [x[3], x[4], x[5]] };
}

// Trimmed ICP. mode "plane" needs targetNormals (one per grid point).
export function icp(src, grid, init = IDENTITY, { iters = 50, trim = 0.9, tol = 1e-7, mode = "point", targetNormals = null, onStep } = {}) {
  let T = init, prev = Infinity, rms = Infinity;
  const history = [];
  for (let it = 0; it < iters; it++) {
    const moved = applyAll(T, src);
    const pairs = moved.map((p, i) => { const [j, d] = grid.nearest(p); return [i, j, d]; }).sort((a, b) => a[2] - b[2]);
    const keep = pairs.slice(0, Math.max(6, Math.floor(pairs.length * trim)));
    rms = Math.sqrt(keep.reduce((s, x) => s + x[2], 0) / keep.length);
    history.push(rms);
    if (onStep) onStep(T, rms, it);
    // Stop when RMS stops changing. Not "stopped decreasing": a linearised
    // point-to-plane step can raise point-to-point RMS early on, and stopping
    // there leaves the fragment stuck a few degrees off.
    if (Math.abs(prev - rms) < tol) break;
    prev = rms;
    const P = keep.map((x) => moved[x[0]]), Q = keep.map((x) => grid.points[x[1]]);
    const step = mode === "plane" && targetNormals
      ? pointToPlaneStep(P, Q, keep.map((x) => targetNormals[x[1]]))
      : bestRigid(P, Q);
    T = compose(step, T);
  }
  return { T, rms, history };
}

// ---------- normals, descriptors, RANSAC ----------
// Local PCA at radius r: returns normal (smallest eigenvector) oriented away from
// the cloud's own centroid, plus the offset of the neighbourhood centroid (large
// offsets flag points on a fragment's broken edge, where descriptors are unreliable).
function localFrame(p, grid, r, outwardFrom) {
  const nb = grid.radius(p, r);
  if (nb.length < 6) return null;
  const c = centroid(nb.map((j) => grid.points[j]));
  const C = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (const j of nb) {
    const d = sub(grid.points[j], c);
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) C[3 * a + b] += d[a] * d[b];
  }
  const { values, vectors } = jacobiEigen(C, 3);
  let n = vectors[values.indexOf(Math.min(...values))];
  if (dot(n, sub(p, outwardFrom)) < 0) n = [-n[0], -n[1], -n[2]];
  return { n, nb, offset: norm(sub(c, p)) / r };
}

export function normals(points, grid, r = 0.12, origin = null) {
  const o = origin ?? centroid(points);
  return points.map((p) => localFrame(p, grid, r, o)?.n ?? [0, 0, 1]);
}

// Rotation-invariant signed shape descriptor: at each radius, the mean height of
// neighbours above the tangent plane (negative on bumps, positive in hollows)
// and its spread, both divided by the radius. A much simpler cousin of FPFH.
export function describe(points, grid, radii = [0.1, 0.2, 0.32], indices = null) {
  const o = centroid(points);
  const idx = indices ?? points.map((_, i) => i);
  return idx.map((i) => {
    const p = points[i], base = localFrame(p, grid, radii[0], o), f = [];
    let edge = 0;
    for (const r of radii) {
      const fr = localFrame(p, grid, r, o);
      if (!base || !fr) { f.push(0, 0); edge = Infinity; continue; }
      let m = 0, v = 0;
      for (const j of fr.nb) { const h = dot(sub(grid.points[j], p), base.n) / r; m += h; v += h * h; }
      m /= fr.nb.length; v = Math.sqrt(Math.max(0, v / fr.nb.length - m * m));
      f.push(m, v);
      edge = Math.max(edge, fr.offset);
    }
    return { f, edge };
  });
}

// Fraction of probe points that land within dist of the reference AND whose
// oriented normal agrees with the reference normal there. The normal test is what
// rejects "flipped" poses that sit on a smooth surface with the wrong side out.
export function overlapScore(T, probe, probeNormals, grid, targetNormals, dist = 0.03, minCos = 0.8) {
  let ok = 0;
  const d2 = dist * dist;
  for (let i = 0; i < probe.length; i++) {
    const [j, d] = grid.nearest(apply(T, probe[i]), 3);
    if (j >= 0 && d < d2 && dot(applyR(T.R, probeNormals[i]), targetNormals[j]) > minCos) ok++;
  }
  return ok / probe.length;
}

// Global registration: descriptor matches -> RANSAC over 3-point samples (edge-length
// and normal consistency checks, like Open3D's correspondence checkers) -> the best
// few hypotheses are each refined with point-to-plane ICP and re-scored.
export function ransacAlign(src, grid, {
  seed = 3, keypoints = 150, candidates = 6, iters = 6000, radii, refine = 5,
  targetKeypointIdx = null, targetDescriptors = null, targetNormals = null, srcGrid = null,
} = {}) {
  const rand = mulberry32(seed);
  const sg = srcGrid ?? new Grid(src, 0.08);
  const tn = targetNormals ?? normals(grid.points, grid);
  const sn = normals(src, sg);
  // Keep interior points only: on a fragment's broken edge the neighbourhood is
  // cut in half and the descriptor no longer matches the intact reference.
  const all = describe(src, sg, radii);
  let interior = all.map((d, i) => [i, d.edge]).filter((x) => x[1] < 0.35).map((x) => x[0]);
  if (interior.length < 10) interior = all.map((_, i) => i);
  const kp = Array.from({ length: Math.min(keypoints, interior.length) }, () => interior[Math.floor(rand() * interior.length)]);
  const sd = kp.map((i) => all[i].f);
  const tIdx = targetKeypointIdx ?? grid.points.map((_, i) => i);
  const td = targetDescriptors ?? describe(grid.points, grid, radii, tIdx).map((d) => d.f);
  const matches = sd.map((f) => {
    const scored = td.map((g, j) => { let d = 0; for (let k = 0; k < f.length; k++) d += (f[k] - g[k]) ** 2; return [j, d]; });
    scored.sort((x, y) => x[1] - y[1]);
    return scored.slice(0, candidates).map((x) => tIdx[x[0]]);
  });
  const pi = Array.from({ length: Math.min(80, src.length) }, () => Math.floor(rand() * src.length));
  const probe = pi.map((i) => src[i]), probeN = pi.map((i) => sn[i]);
  const hyps = [];
  for (let it = 0; it < iters; it++) {
    const ids = [0, 0, 0].map(() => Math.floor(rand() * kp.length));
    if (ids[0] === ids[1] || ids[1] === ids[2] || ids[0] === ids[2]) continue;
    const S = ids.map((i) => src[kp[i]]);
    const J = ids.map((i) => matches[i][Math.floor(rand() * candidates)]);
    const D = J.map((j) => grid.points[j]);
    let ok = true;
    for (const [i, j] of [[0, 1], [1, 2], [0, 2]]) {
      const ds = Math.sqrt(dist2(S[i], S[j])), dd = Math.sqrt(dist2(D[i], D[j]));
      if (ds < 0.15 || Math.abs(ds - dd) > 0.1 * ds + 0.02) { ok = false; break; }
    }
    if (!ok) continue;
    const T = bestRigid(S, D);
    if (ids.some((i, k) => dot(applyR(T.R, sn[kp[i]]), tn[J[k]]) < 0.7)) continue;
    hyps.push({ T, score: overlapScore(T, probe, probeN, grid, tn, 0.05, 0.7) });
  }
  hyps.sort((x, y) => y.score - x.score);
  // Refine the strongest distinct hypotheses and keep the one that fits best.
  const picked = [];
  for (const h of hyps) {
    if (picked.length >= refine) break;
    if (picked.every((p) => rotationAngleDeg(mulR(p.T.R, transposeR(h.T.R))) > 10 || norm(sub(p.T.t, h.T.t)) > 0.1)) picked.push(h);
  }
  let best = { T: IDENTITY, score: 0, hypotheses: hyps.length };
  for (const h of picked) {
    const T = icp(src, grid, h.T, { iters: 25, mode: "plane", targetNormals: tn }).T;
    const score = overlapScore(T, probe, probeN, grid, tn);
    if (score > best.score) best = { T, score, hypotheses: hyps.length };
  }
  return best;
}

// ---------- point-pair features (Drost et al., CVPR 2010) ----------
// Two oriented points define a full rigid frame, so ONE matching pair of point
// pairs is enough for a pose hypothesis. The 4-number feature (distance, and three
// angles between the normals and the connecting line) is invariant to rotation and
// translation, so pairs can be matched with a hash lookup instead of descriptors.
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const angle = (a, b) => Math.acos(Math.max(-1, Math.min(1, dot(a, b) / (norm(a) * norm(b) || 1))));

function ppfKey(p1, n1, p2, n2, dStep, aStep) {
  const d = sub(p2, p1), len = norm(d);
  return [Math.floor(len / dStep), Math.floor(angle(n1, d) / aStep), Math.floor(angle(n2, d) / aStep), Math.floor(angle(n1, n2) / aStep)].join(",");
}
export function pairFrame(p1, n1, p2) {
  const x = n1, d = sub(p2, p1), dp = dot(d, x);
  let y = [d[0] - dp * x[0], d[1] - dp * x[1], d[2] - dp * x[2]];
  const ny = norm(y) || 1; y = [y[0] / ny, y[1] / ny, y[2] / ny];
  const z = cross(x, y);
  return [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]]; // columns x, y, z
}

export function buildPPFModel(points, pointNormals, { sample = 700, dMin = 0.15, dMax = 0.7, dStep = 0.04, aStepDeg = 10, seed = 5 } = {}) {
  const rand = mulberry32(seed);
  const idx = Array.from({ length: Math.min(sample, points.length) }, () => Math.floor(rand() * points.length));
  const aStep = (aStepDeg * Math.PI) / 180, table = new Map();
  for (const i of idx) for (const j of idx) {
    if (i === j) continue;
    const L = Math.sqrt(dist2(points[i], points[j]));
    if (L < dMin || L > dMax) continue;
    const k = ppfKey(points[i], pointNormals[i], points[j], pointNormals[j], dStep, aStep);
    if (!table.has(k)) table.set(k, []);
    table.get(k).push([i, j]);
  }
  return { table, dStep, aStep, dMin, dMax, points, normals: pointNormals };
}

export function ppfAlign(src, grid, model, { seed = 4, pairs = 400, perBucket = 12, refine = 5, srcGrid = null } = {}) {
  const rand = mulberry32(seed);
  const sg = srcGrid ?? new Grid(src, 0.08);
  const sn = normals(src, sg), tn = model.normals;
  const pi = Array.from({ length: Math.min(80, src.length) }, () => Math.floor(rand() * src.length));
  const probe = pi.map((i) => src[i]), probeN = pi.map((i) => sn[i]);
  const hyps = [];
  for (let tries = 0, made = 0; made < pairs && tries < pairs * 20; tries++) {
    const i = Math.floor(rand() * src.length), j = Math.floor(rand() * src.length);
    const L = Math.sqrt(dist2(src[i], src[j]));
    if (L < model.dMin || L > model.dMax) continue;
    made++;
    const bucket = model.table.get(ppfKey(src[i], sn[i], src[j], sn[j], model.dStep, model.aStep));
    if (!bucket) continue;
    const Fs = pairFrame(src[i], sn[i], src[j]);
    for (let b = 0; b < Math.min(perBucket, bucket.length); b++) {
      const [ti, tj] = bucket[Math.floor(rand() * bucket.length)];
      const Ft = pairFrame(model.points[ti], tn[ti], model.points[tj]);
      const R = mulR(Ft, transposeR(Fs)), rp = applyR(R, src[i]), q = model.points[ti];
      const T = { R, t: [q[0] - rp[0], q[1] - rp[1], q[2] - rp[2]] };
      hyps.push({ T, score: overlapScore(T, probe.slice(0, 30), probeN.slice(0, 30), grid, tn, 0.05, 0.7) });
    }
  }
  hyps.sort((x, y) => y.score - x.score);
  const picked = [];
  for (const h of hyps) {
    if (picked.length >= refine) break;
    if (picked.every((p) => rotationAngleDeg(mulR(p.T.R, transposeR(h.T.R))) > 10 || norm(sub(p.T.t, h.T.t)) > 0.1)) picked.push(h);
  }
  let best = { T: IDENTITY, score: 0, hypotheses: hyps.length };
  for (const h of picked) {
    const T = icp(src, grid, h.T, { iters: 25, mode: "plane", targetNormals: tn }).T;
    const score = overlapScore(T, probe, probeN, grid, tn);
    if (score > best.score) best = { T, score, hypotheses: hyps.length };
  }
  return best;
}

// ---------- evaluation ----------
export function poseError(T, truth, frag) {
  const c = centroid(frag);
  return {
    rotDeg: rotationAngleDeg(mulR(T.R, transposeR(truth.R))),
    trans: norm(sub(apply(T, c), apply(truth, c))),
  };
}
export const SUCCESS = { rotDeg: 5, trans: 0.05 };
export const isSuccess = (e) => e.rotDeg < SUCCESS.rotDeg && e.trans < SUCCESS.trans;
