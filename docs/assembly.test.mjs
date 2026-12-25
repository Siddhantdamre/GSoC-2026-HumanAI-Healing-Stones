import test from "node:test";
import assert from "node:assert/strict";
import * as R from "./registration.js";
import * as A from "./assembly.js";

const stone = A.breakStone({ seed: 4 });
const key = (p) => p.map((x) => x.toFixed(6)).join();

test("the two sides of a break share no sample, so matching cannot cheat", () => {
  const world = stone.map((f) => R.applyAll(R.invert(f.pose), f.breaks).map(key));
  const seen = new Set(world[0]);
  for (const w of world.slice(1)) assert.ok(w.every((k) => !seen.has(k)));
});

test("true poses fit: every touching pair closes without overlap", () => {
  const prep = stone.map((f) => A.preparePiece(f)), pose = stone.map((f) => R.invert(f.pose));
  assert.equal(A.piecesPlaced(stone, pose), 6);
  const used = [[1, 3], [1, 2], [2, 5], [0, 2], [0, 4]].map(([a, b]) => ({ a, b, T: A.trueJoin(stone, a, b) }));
  for (const j of A.verify({ pose, used }, prep)) assert.ok(j.support > 0, `${j.a}-${j.b}: ${j.support}`);
});

test("piecesPlaced ignores a global move and notices one wrong piece", () => {
  const move = { R: R.axisAngle([1, 2, 3], 1), t: [3, 1, 2] };
  const pose = stone.map((f) => R.compose(move, R.invert(f.pose)));
  assert.equal(A.piecesPlaced(stone, pose), 6);
  pose[2] = R.compose({ R: R.axisAngle([0, 0, 1], 1), t: [0, 0, 0] }, pose[2]);
  assert.equal(A.piecesPlaced(stone, pose), 5);
});

test("stone 4: score alone misplaces a piece, support exposes it, fit repairs it", () => {
  const r = A.solveStone(stone);
  assert.equal(A.piecesPlaced(stone, r.byScore.pose), 5);
  const wrong = r.byScore.used.filter((j) => !A.joinCorrect(stone, j));
  assert.equal(wrong.length, 1);
  assert.ok(wrong[0].support < 0);
  assert.equal(A.piecesPlaced(stone, r.byFit.pose), 6);
  assert.ok(r.byFit.used.every((j) => j.support > 0));
});

test("same seed, same stone", () => assert.deepEqual(A.breakStone({ seed: 9, density: 60 }), A.breakStone({ seed: 9, density: 60 })));
