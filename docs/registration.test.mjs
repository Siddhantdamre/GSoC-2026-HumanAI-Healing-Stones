import test from "node:test";
import assert from "node:assert/strict";
import * as R from "./registration.js";

const near = (a, b, eps, msg) => assert.ok(Math.abs(a - b) < eps, `${msg ?? ""} ${a} vs ${b}`);

test("Jacobi eigen-decomposition recovers a known spectrum", () => {
  const { values } = R.jacobiEigen([2, 1, 0, 1, 2, 0, 0, 0, 5], 3);
  const v = values.sort((a, b) => a - b);
  near(v[0], 1, 1e-9); near(v[1], 3, 1e-9); near(v[2], 5, 1e-9);
});

test("Horn's closed form recovers an exact rigid transform", () => {
  const rand = R.mulberry32(1);
  const src = Array.from({ length: 50 }, () => [rand(), rand(), rand()]);
  const T = { R: R.axisAngle([1, 2, 3], 2.1), t: [0.4, -1, 2] };
  const est = R.bestRigid(src, R.applyAll(T, src));
  // 1e-4 deg, not tighter: acos near 1 cannot resolve angles below ~1e-6 deg in float64.
  near(R.rotationAngleDeg(R.compose(est, R.invert(T)).R), 0, 1e-4, "rotation");
  for (let k = 0; k < 3; k++) near(est.t[k], T.t[k], 1e-9, "translation");
});

test("compose and invert are consistent", () => {
  const T = { R: R.axisAngle([0, 1, 1], 0.7), t: [1, 2, 3] };
  const I = R.compose(T, R.invert(T));
  near(R.rotationAngleDeg(I.R), 0, 1e-6);
  for (const x of I.t) near(x, 0, 1e-12);
});

test("grid nearest neighbour matches brute force", () => {
  const rand = R.mulberry32(2);
  const pts = Array.from({ length: 400 }, () => [rand() * 2 - 1, rand() * 2 - 1, rand() * 2 - 1]);
  const g = new R.Grid(pts, 0.1);
  for (let q = 0; q < 50; q++) {
    const p = [rand() * 3 - 1.5, rand() * 3 - 1.5, rand() * 3 - 1.5];
    let bd = Infinity;
    for (const x of pts) bd = Math.min(bd, (x[0] - p[0]) ** 2 + (x[1] - p[1]) ** 2 + (x[2] - p[2]) ** 2);
    near(g.nearest(p)[1], bd, 1e-12);
  }
});

// Shared fixture: one stone, its fragments, reference normals.
const stone = R.makeStone({ seed: 1 });
const grid = new R.Grid(stone, 0.08);
const nrm = R.normals(stone, grid);
const frags = R.shatter(stone, 6, 101);

test("point-to-plane ICP recovers a small perturbation", () => {
  // Regression case: with the old stopping rule ("stop once RMS stops decreasing")
  // this fragment halted after 3 iterations at ~3.9 deg / 0.054 error.
  const rand = R.mulberry32(3);
  const { points, truth } = R.scramble(frags[5], 8, rand, 0.1);
  const { T } = R.icp(points, grid, R.IDENTITY, { mode: "plane", targetNormals: nrm });
  assert.ok(R.isSuccess(R.poseError(T, truth, points)));
});

test("known limitation: point-to-plane can slide on a low-curvature fragment", () => {
  // Fragment 0 is the largest, flattest patch. Point-to-point ICP recovers it
  // exactly; point-to-plane settles a few degrees off. Kept as a test so the
  // README's limitation statement stays true (or this test tells us it changed).
  const rand = R.mulberry32(3);
  const { points, truth } = R.scramble(frags[0], 8, rand, 0.03);
  const pp = R.icp(points, grid, R.IDENTITY, { iters: 200 }).T;
  const pl = R.icp(points, grid, R.IDENTITY, { mode: "plane", targetNormals: nrm }).T;
  assert.ok(R.isSuccess(R.poseError(pp, truth, points)));
  assert.ok(!R.isSuccess(R.poseError(pl, truth, points)));
});

test("ICP alone fails from a large rotation (the reason a global stage exists)", () => {
  const rand = R.mulberry32(4);
  const { points, truth } = R.scramble(frags[3], 150, rand);
  const { T } = R.icp(points, grid, R.IDENTITY, { mode: "plane", targetNormals: nrm });
  assert.ok(!R.isSuccess(R.poseError(T, truth, points)));
});

test("point-pair-feature global stage + ICP recovers a 150 degree rotation", () => {
  const model = R.buildPPFModel(stone, nrm);
  const rand = R.mulberry32(4);
  const { points, truth } = R.scramble(frags[3], 150, rand);
  const src = R.addNoise(points, 0.005, rand);
  const g = R.ppfAlign(src, grid, model, { seed: 11 });
  const { T } = R.icp(src, grid, g.T, { mode: "plane", targetNormals: nrm });
  const e = R.poseError(T, truth, points);
  assert.ok(R.isSuccess(e), JSON.stringify(e));
});

test("everything is deterministic for a fixed seed", () => {
  const a = R.makeStone({ seed: 7, n: 300 }), b = R.makeStone({ seed: 7, n: 300 });
  assert.deepEqual(a, b);
});
