// Reference-free assembly: put broken pieces back together from their break
// surfaces alone, and say which joins can be trusted.
//
//   breakStone()    a solid stone split into pieces with rough break surfaces.
//                   Each side of a break is sampled independently (no shared
//                   points) and worn independently.
//   matchPair()     ranked rigid poses that make piece A's break surface mate with
//                   piece B's (point-pair features, ICP, interpenetration check).
//   assembleByFit() grows the stone, judging each join by the fit with every piece.
//   verify()        rates each join by break faces that took no part in making it.
//                   No ground truth, no reference model.
//
// Every function is seeded and has no dependencies beyond registration.js.
import * as R from "./registration.js";

const { mulberry32, gaussian, randomAxis, axisAngle, apply, applyR, applyAll, compose, invert, mulR, transposeR, centroid } = R;
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len = (a) => Math.sqrt(dot(a, a));
const unit = (a) => { const n = len(a) || 1; return [a[0] / n, a[1] / n, a[2] / n]; };

// Smooth random field with unit variance: a sum of plane waves.
function waves(rand, count, fMin, fMax) {
  const w = Array.from({ length: count }, () => {
    const d = randomAxis(rand), f = fMin + (fMax - fMin) * rand();
    return [d[0] * f, d[1] * f, d[2] * f, 2 * Math.PI * rand()];
  });
  const g = Math.sqrt(2 / count);
  return (p) => { let s = 0; for (const k of w) s += Math.sin(k[0] * p[0] + k[1] * p[1] + k[2] * p[2] + k[3]); return g * s; };
}

// ---------- synthetic broken stone ----------
// roughness: RMS height of the break surface around its mean plane (stone radius ~1).
// wear:      mean depth of material lost from EACH side of a break, varying over the
//            surface independently per piece, so worn sides no longer agree.
export function breakStone({ seed = 1, pieces = 6, roughness = 0.03, wear = 0, noise = 0.003, density = 420 } = {}) {
  const rand = mulberry32(seed * 7919 + 13);
  const bumps = Array.from({ length: 14 }, () => ({ c: randomAxis(rand), a: (rand() - 0.35) * 0.35, w: 0.04 + rand() * 0.12 }));
  const axes = [1.3, 1.0, 0.8];
  const radius = (u) => { let r = 1; for (const b of bumps) r += b.a * Math.exp(-(1 - dot(u, b.c)) / b.w); return r; };
  const inside = (p) => { const q = [p[0] / axes[0], p[1] / axes[1], p[2] / axes[2]], l = len(q); return l < radius(unit(q)); };
  const seeds = [];
  for (let gap = 0.75; seeds.length < pieces; gap *= 0.998) {
    const p = axes.map((a) => (2 * rand() - 1) * a * 0.8);
    if (inside(p) && seeds.every((q) => len(sub(p, q)) > gap)) seeds.push(p);
  }
  // Piece i owns p where f_i is smallest. The field is scaled per pair by the seed
  // distance, so `roughness` is a height in the same units as the stone.
  const rough = waves(rand, 24, 6, 22);
  const gapFn = (a, b, p, exact = false) => {
    const d = len(sub(seeds[b], seeds[a]));
    const plane = (dot(sub(p, seeds[a]), sub(p, seeds[a])) - dot(sub(p, seeds[b]), sub(p, seeds[b]))) / (2 * d);
    // The roughness term cannot exceed sqrt(2 * 24) times its RMS, so skip it when it
    // could not change which side p is on. Same result, several times faster.
    if (!exact && Math.abs(plane) > 7 * roughness) return plane;
    const sign = a < b ? 1 : -1, o = 5 * Math.min(a, b) + 11 * Math.max(a, b);
    return plane + sign * roughness * rough([p[0] + o, p[1] - o, p[2] + 2 * o]);
  };
  const owner = (p) => { let k = 0; for (let i = 1; i < pieces; i++) if (gapFn(i, k, p) < 0) k = i; return k; };
  const grad = (a, b, p) => { const h = 1e-3; return unit([0, 1, 2].map((k) => { const u = p.slice(), v = p.slice(); u[k] += h; v[k] -= h; return gapFn(a, b, u, true) - gapFn(a, b, v, true); })); };

  const out = Array.from({ length: pieces }, () => ({ breaks: [], outer: [], mates: new Set() }));
  const wearField = out.map(() => waves(rand, 24, 6, 22));
  // Random short segments cross a surface with probability proportional to its area,
  // so this samples break faces uniformly without meshing them.
  const step = 0.08, box = [1.9, 1.5, 1.2], volume = 8 * box[0] * box[1] * box[2];
  const tries = Math.round((density * 2 * volume * 2) / step);
  for (let t = 0; t < tries; t++) {
    const p = box.map((b) => (2 * rand() - 1) * b), d = randomAxis(rand);
    let lo = p, hi = [p[0] + step * d[0], p[1] + step * d[1], p[2] + step * d[2]];
    if (!inside(lo) || !inside(hi)) continue;
    const a = owner(lo); let b = owner(hi);
    if (a === b) continue;
    for (let k = 0; k < 14; k++) { const m = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2], o = owner(m); if (o === a) lo = m; else { hi = m; b = o; } }
    const side = rand() < 0.5 ? a : b, other = side === a ? b : a;
    const n = grad(side, other, lo), depth = wear * Math.max(0, 1 + 0.6 * wearField[side](lo));
    out[side].breaks.push([0, 1, 2].map((k) => lo[k] - depth * n[k] + noise * gaussian(rand)));
    out[side].mates.add(other); out[other].mates.add(side);
  }
  const outerN = Math.round(density * 6);
  for (let i = 0; i < outerN; i++) {
    const u = randomAxis(rand), r = radius(u), p = [axes[0] * r * u[0], axes[1] * r * u[1], axes[2] * r * u[2]];
    out[owner(p)].outer.push([0, 1, 2].map((k) => p[k] + noise * gaussian(rand)));
  }
  // Hide the answer: every piece gets its own random pose.
  return out.map((f, i) => {
    const Rm = axisAngle(randomAxis(rand), Math.PI * (0.2 + 0.8 * rand())), c = centroid([...f.breaks, ...f.outer]), rc = applyR(Rm, c);
    const pose = { R: Rm, t: [-rc[0], -rc[1], -rc[2]] };
    return { id: i, breaks: applyAll(pose, f.breaks), outer: applyAll(pose, f.outer), pose, mates: [...f.mates].sort((x, y) => x - y) };
  });
}

// ---------- constant-time nearest point ----------
// A voxel table holding, for each cell near the surface, the closest sample.
class Field {
  constructor(points, cell, reach) {
    this.points = points; this.cell = cell;
    this.lo = [0, 1, 2].map((k) => Math.min(...points.map((p) => p[k])) - reach - cell);
    this.n = [0, 1, 2].map((k) => Math.ceil((Math.max(...points.map((p) => p[k])) + reach + cell - this.lo[k]) / cell));
    const [nx, ny, nz] = this.n;
    this.idx = new Int16Array(nx * ny * nz).fill(-1);
    const best = new Float32Array(nx * ny * nz).fill(reach * reach), w = Math.ceil(reach / cell);
    points.forEach((p, i) => {
      const c = [0, 1, 2].map((k) => Math.floor((p[k] - this.lo[k]) / cell));
      for (let x = Math.max(0, c[0] - w); x <= Math.min(nx - 1, c[0] + w); x++) for (let y = Math.max(0, c[1] - w); y <= Math.min(ny - 1, c[1] + w); y++) for (let z = Math.max(0, c[2] - w); z <= Math.min(nz - 1, c[2] + w); z++) {
        const dx = this.lo[0] + (x + 0.5) * cell - p[0], dy = this.lo[1] + (y + 0.5) * cell - p[1], dz = this.lo[2] + (z + 0.5) * cell - p[2];
        const d = dx * dx + dy * dy + dz * dz, k = (x * ny + y) * nz + z;
        if (d < best[k]) { best[k] = d; this.idx[k] = i; }
      }
    });
  }
  near(p) {
    const x = Math.floor((p[0] - this.lo[0]) / this.cell), y = Math.floor((p[1] - this.lo[1]) / this.cell), z = Math.floor((p[2] - this.lo[2]) / this.cell);
    if (x < 0 || y < 0 || z < 0 || x >= this.n[0] || y >= this.n[1] || z >= this.n[2]) return -1;
    return this.idx[(x * this.n[1] + y) * this.n[2] + z];
  }
}

const angle = (a, b) => Math.acos(Math.max(-1, Math.min(1, dot(a, b))));
const D = { dMin: 0.2, dMax: 0.8, dStep: 0.05, aStep: Math.PI / 15 };
function key(p1, n1, p2, n2) {
  const d = sub(p2, p1), L = len(d), u = [d[0] / L, d[1] / L, d[2] / L];
  return (Math.floor(L / D.dStep) * 16 + Math.floor(angle(n1, u) / D.aStep)) * 256 + Math.floor(angle(n2, u) / D.aStep) * 16 + Math.floor(angle(n1, n2) / D.aStep);
}

// Everything about one piece that does not depend on its partner. Uses only what a
// scan gives: points, and which of them lie on a break face.
export function preparePiece(piece, { sample = 420, seed = 5 } = {}) {
  const all = [...piece.breaks, ...piece.outer], origin = centroid(all);
  const est = R.normals(all, new R.Grid(all, 0.07), 0.1, origin);
  const pts = piece.breaks, nrm = est.slice(0, pts.length), rand = mulberry32(seed + piece.id);
  const pick = Array.from({ length: Math.min(sample, pts.length) }, () => Math.floor(rand() * pts.length)), table = new Map();
  for (const i of pick) for (const j of pick) {
    const L = len(sub(pts[i], pts[j]));
    if (L < D.dMin || L > D.dMax) continue;
    const k = key(pts[i], nrm[i], pts[j], nrm[j]);
    const b = table.get(k); if (b) b.push(i, j); else table.set(k, [i, j]);
  }
  return { id: piece.id, pts, nrm, all, allN: est, table, near: new Field(pts, 0.03, 0.12), solid: new Field(all, 0.05, 0.3) };
}

// Share of A's break points that touch B's break face-to-face (opposite normals).
// The gap is measured along B's normal: the raw distance to the nearest sample is
// mostly sample spacing, which hides the few hundredths that separate a true fit
// from a face that has merely slid along its neighbour.
function mating(A, B, T, ids, gap, reach, minCos) {
  let ok = 0; const r2 = reach * reach;
  for (const i of ids) {
    const p = apply(T, A.pts[i]), j = B.near.near(p);
    if (j < 0) continue;
    const d = sub(p, B.pts[j]);
    if (dot(d, d) < r2 && Math.abs(dot(d, B.nrm[j])) < gap && -dot(applyR(T.R, A.nrm[i]), B.nrm[j]) > minCos) ok++;
  }
  return ok / ids.length;
}
// Share of A's points buried deeper than `depth` inside B. Two solids cannot overlap.
function buried(A, B, T, depth = 0.07) {
  let bad = 0, n = 0;
  for (let i = 0; i < A.all.length; i += 3) {
    n++; const p = apply(T, A.all[i]), j = B.solid.near(p);
    if (j >= 0 && dot(sub(p, B.all[j]), B.allN[j]) < -depth) bad++;
  }
  return bad / n;
}
function refine(A, B, T, ids, from = 0) {
  for (let it = from; it < 24; it++) {
    const reach = it < 8 ? 0.1 : it < 16 ? 0.06 : 0.04, P = [], Q = [], N = [];
    for (const i of ids) {
      const p = apply(T, A.pts[i]), j = B.near.near(p);
      if (j < 0 || len(sub(p, B.pts[j])) > reach || -dot(applyR(T.R, A.nrm[i]), B.nrm[j]) < 0.6) continue;
      P.push(p); Q.push(B.pts[j]); N.push(B.nrm[j]);
    }
    if (P.length < 12) return null;
    T = compose(R.pointToPlaneStep(P, Q, N), T);
  }
  return T;
}
export const poseGap = (S, T) => ({ rotDeg: R.rotationAngleDeg(mulR(S.R, transposeR(T.R))), trans: len(sub(S.t, T.t)) });

export const GAP = 0.015;
// Ranked poses taking A's frame into B's frame.
export function matchPair(A, B, { seed = 1, pairs = 700, perBucket = 24, keep = 120, top = 3 } = {}) {
  const rand = mulberry32(seed * 1009 + A.id * 31 + B.id), draw = (n) => Array.from({ length: n }, () => Math.floor(rand() * A.pts.length));
  const probe = draw(60), dense = draw(700), flip = A.nrm.map((n) => [-n[0], -n[1], -n[2]]), hyps = [];
  for (let made = 0, t = 0; made < pairs && t < pairs * 30; t++) {
    const i = Math.floor(rand() * A.pts.length), j = Math.floor(rand() * A.pts.length), L = len(sub(A.pts[i], A.pts[j]));
    if (L < D.dMin || L > D.dMax) continue;
    made++;
    const b = B.table.get(key(A.pts[i], flip[i], A.pts[j], flip[j]));
    if (!b) continue;
    const back = transposeR(R.pairFrame(A.pts[i], flip[i], A.pts[j]));
    for (let k = 0; k < Math.min(perBucket, b.length / 2); k++) {
      const r = 2 * Math.floor((rand() * b.length) / 2), Rm = mulR(R.pairFrame(B.pts[b[r]], B.nrm[b[r]], B.pts[b[r + 1]]), back), rp = applyR(Rm, A.pts[i]);
      const T = { R: Rm, t: sub(B.pts[b[r]], rp) };
      hyps.push({ T, s: mating(A, B, T, probe, 0.04, 0.08, 0.75) });
    }
  }
  hyps.sort((x, y) => y.s - x.s);
  const distinct = (list, T, deg, d) => list.every((h) => { const g = poseGap(h.T, T); return g.rotDeg > deg || g.trans > d; });
  const picked = [];
  for (const h of hyps) { if (picked.length >= keep) break; if (distinct(picked, h.T, 8, 0.08)) picked.push(h); }
  const done = [];
  for (const h of picked) {
    const T = refine(A, B, h.T, dense);
    if (!T) continue;
    const touch = mating(A, B, T, dense, GAP, 0.07, 0.9) * A.pts.length, overlap = buried(A, B, T) * A.all.length;
    done.push({ T, touch, overlap, score: touch - 2 * overlap });
  }
  done.sort((x, y) => y.score - x.score);
  const out = [];
  for (const h of done) { if (out.length >= top) break; if (distinct(out, h.T, 5, 0.05)) out.push(h); }
  return out;
}

// ---------- putting it together ----------
// How well do A and B fit where the assembly has put them? Lets them settle a little,
// but not walk off to a different fit. 0 when they do not touch.
export const SETTLE = { rotDeg: 8, trans: 0.12 };
function contact(A, B, T, ids) {
  if (mating(A, B, T, ids.slice(0, 200), 0.1, 0.12, 0.6) < 0.03) return { touch: 0, score: -2 * buried(A, B, T) * A.all.length };
  const S = refine(A, B, T, ids, 12) ?? T, g = poseGap(S, T), U = g.rotDeg < SETTLE.rotDeg && g.trans < SETTLE.trans ? S : T;
  const touch = mating(A, B, U, ids, GAP, 0.07, 0.9) * A.pts.length;
  return { touch, score: touch - 2 * buried(A, B, U) * A.all.length };
}

// Baseline: maximum spanning tree over each pair's best-scoring join.
export function assembleByScore(joins, pieces) {
  const group = Array.from({ length: pieces }, (_, i) => i), pose = Array.from({ length: pieces }, () => R.IDENTITY), used = [];
  for (const j of joins.filter((x) => x.rank === 0).sort((x, y) => y.score - x.score)) {
    if (group[j.a] === group[j.b]) continue;
    const from = group[j.a], move = compose(pose[j.b], compose(j.T, invert(pose[j.a])));
    for (let i = 0; i < pieces; i++) if (group[i] === from) { pose[i] = compose(move, pose[i]); group[i] = group[j.b]; }
    used.push(j);
  }
  return { pose, used };
}

// Grow the stone one piece at a time. A candidate join is judged by how the new piece
// fits EVERY piece already placed, so a second-ranked join can win if it also closes
// other breaks, and a high-scoring join loses if it pushes the piece into a neighbour.
export function assembleByFit(joins, prep) {
  const n = prep.length, ids = prep.map((p) => p.pts.map((_, i) => i).filter((_, i) => i % 2 === 0));
  const first = joins.reduce((x, y) => (y.score > x.score ? y : x)), pose = new Array(n).fill(null), used = [first];
  pose[first.b] = R.IDENTITY; pose[first.a] = first.T;
  const fit = (i, P) => { const back = invert(P); let s = 0; for (let k = 0; k < n; k++) if (pose[k] && k !== i) s += contact(prep[k], prep[i], compose(back, pose[k]), ids[k]).score; return s; };
  while (used.length < n - 1) {
    let best = null;
    for (const j of joins) {
      const na = !pose[j.a], nb = !pose[j.b];
      if (na === nb) continue;
      const i = na ? j.a : j.b, P = na ? compose(pose[j.b], j.T) : compose(pose[j.a], invert(j.T)), s = fit(i, P);
      if (!best || s > best.s) best = { i, P, s, j };
    }
    if (!best) break;
    pose[best.i] = best.P; used.push(best.j);
  }
  return { pose, used };
}

// Independent evidence for every join. Removing a join splits the pieces in two; any
// OTHER break faces that meet across that split closed without being asked to. `support`
// is their mating score. A join no third piece can vouch for gets 0, and says so.
export function verify({ pose, used }, prep) {
  const ids = prep.map((p) => p.pts.map((_, i) => i).filter((_, i) => i % 2 === 0));
  return used.map((j) => {
    const side = new Set([j.a]);
    for (let grew = true; grew;) { grew = false; for (const k of used) if (k !== j && side.has(k.a) !== side.has(k.b)) { side.add(k.a); side.add(k.b); grew = true; } }
    let support = 0;
    for (let x = 0; x < prep.length; x++) for (let y = 0; y < prep.length; y++) {
      if (!side.has(x) || side.has(y) || (x === j.a && y === j.b)) continue;
      support += contact(prep[x], prep[y], compose(invert(pose[y]), pose[x]), ids[x]).score;
    }
    return { ...j, support };
  });
}

// ---------- evaluation (the only code that sees the true poses) ----------
// Worn faces close up by about twice the wear, so "right" is looser here than in the
// reference benchmark: right partner, right face, right way round.
export const PLACED = { rotDeg: 10, trans: 0.15 };
const right = (g) => g.rotDeg < PLACED.rotDeg && g.trans < PLACED.trans;
export const trueJoin = (stone, a, b) => compose(stone[b].pose, invert(stone[a].pose));
export const joinCorrect = (stone, j) => right(poseGap(j.T, trueJoin(stone, j.a, j.b)));
// Size of the largest set of pieces whose placement relative to one piece is right.
export function piecesPlaced(stone, pose) {
  const n = stone.length, rel = (P, i, k) => compose(invert(P(i)), P(k)), truth = (i) => invert(stone[i].pose), est = (i) => pose[i];
  return Math.max(...stone.map((_, i) => stone.filter((_, k) => right(poseGap(rel(est, i, k), rel(truth, i, k)))).length));
}
export function solveStone(stone, { seed = 1, onPair } = {}) {
  const prep = stone.map((f) => preparePiece(f)), joins = [];
  for (let a = 0; a < stone.length; a++) for (let b = a + 1; b < stone.length; b++) { matchPair(prep[a], prep[b], { seed }).forEach((h, rank) => joins.push({ a, b, rank, ...h })); onPair?.(a, b); }
  const byScore = assembleByScore(joins, stone.length), byFit = assembleByFit(joins, prep);
  return { joins, byScore: { ...byScore, used: verify(byScore, prep) }, byFit: { ...byFit, used: verify(byFit, prep) } };
}
