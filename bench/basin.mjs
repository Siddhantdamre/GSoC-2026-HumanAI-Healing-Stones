#!/usr/bin/env node
// Convergence-basin benchmark: how far can a fragment be rotated before each
// registration method stops recovering its pose on the reference artifact?
//
//   node bench/basin.mjs            # full run, writes docs/assets/basin.json (~5-8 min)
//   node bench/basin.mjs --quick    # 1 stone, 3 angles, prints only (CI smoke test)
//
// Setup (all synthetic and seeded): a bumpy anisotropic "stone" surface of 2400
// points is split into 6 Voronoi surface patches. Each patch is rotated by the
// test angle about a random axis through its centroid, shifted 0.1 units, and
// given Gaussian noise (sigma 0.005, stone radius ~1). The method must recover the
// pose against the full reference surface. Success: rotation error < 5 degrees
// and centroid error < 0.05 units.

import { writeFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import * as R from "../docs/registration.js";

const quick = process.argv.includes("--quick");
const ANGLES = quick ? [0, 45, 180] : [0, 15, 30, 60, 90, 135, 180];
const STONES = quick ? [1] : [1, 2, 3];
const FRAGMENTS = 6, NOISE = 0.005;

const METHODS = {
  "ICP point-to-point": (ctx, src) => R.icp(src, ctx.grid).T,
  "ICP point-to-plane": (ctx, src) => R.icp(src, ctx.grid, R.IDENTITY, { mode: "plane", targetNormals: ctx.nrm }).T,
  "Local-shape descriptors + RANSAC + ICP": (ctx, src, seed) => {
    const g = R.ransacAlign(src, ctx.grid, { seed, targetKeypointIdx: ctx.tIdx, targetDescriptors: ctx.td, targetNormals: ctx.nrm });
    return R.icp(src, ctx.grid, g.T, { mode: "plane", targetNormals: ctx.nrm }).T;
  },
  "Point-pair features + ICP": (ctx, src, seed) => {
    const g = R.ppfAlign(src, ctx.grid, ctx.model, { seed });
    return R.icp(src, ctx.grid, g.T, { mode: "plane", targetNormals: ctx.nrm }).T;
  },
};

const results = Object.fromEntries(Object.keys(METHODS).map((m) => [m, { success: ANGLES.map(() => 0), trials: ANGLES.map(() => 0), ms: [] }]));
for (const stoneSeed of STONES) {
  const stone = R.makeStone({ seed: stoneSeed });
  const grid = new R.Grid(stone, 0.08);
  const nrm = R.normals(stone, grid);
  const tIdx = stone.map((_, i) => i).filter((_, i) => i % 2 === 0);
  const ctx = { grid, nrm, tIdx, td: R.describe(stone, grid, undefined, tIdx).map((d) => d.f), model: R.buildPPFModel(stone, nrm) };
  const frags = R.shatter(stone, FRAGMENTS, stoneSeed + 100);
  ANGLES.forEach((angle, ai) => {
    frags.forEach((frag, fi) => {
      const rand = R.mulberry32(stoneSeed * 1000 + angle * 10 + fi);
      const { points, truth } = R.scramble(frag, angle, rand);
      const src = R.addNoise(points, NOISE, rand);
      for (const [name, run] of Object.entries(METHODS)) {
        const t0 = performance.now();
        const T = run(ctx, src, stoneSeed * 7 + fi + angle);
        results[name].ms.push(performance.now() - t0);
        results[name].trials[ai]++;
        if (R.isSuccess(R.poseError(T, truth, points))) results[name].success[ai]++;
      }
    });
    process.stderr.write(`stone ${stoneSeed} angle ${angle} done\n`);
  });
}

const median = (a) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
const out = {
  setup: { angles: ANGLES, stones: STONES.length, fragmentsPerStone: FRAGMENTS, noiseSigma: NOISE, pointsPerStone: 2400, success: R.SUCCESS, node: process.version },
  methods: Object.entries(results).map(([name, r]) => ({
    name,
    successRate: r.success.map((s, i) => +(s / r.trials[i]).toFixed(3)),
    trialsPerAngle: r.trials[0],
    medianMs: Math.round(median(r.ms)),
  })),
};

console.log(`| Method | ${ANGLES.map((a) => `${a}°`).join(" | ")} | Median time |`);
console.log(`|---|${ANGLES.map(() => "---:").join("|")}|---:|`);
for (const m of out.methods) console.log(`| ${m.name} | ${m.successRate.map((x) => `${Math.round(x * 100)}%`).join(" | ")} | ${m.medianMs} ms |`);
console.log(`\nTrials per cell: ${out.methods[0].trialsPerAngle}. Success = rotation error < ${R.SUCCESS.rotDeg}° and centroid error < ${R.SUCCESS.trans}.`);

if (!quick) {
  const path = join(dirname(fileURLToPath(import.meta.url)), "../docs/assets/basin.json");
  writeFileSync(path, JSON.stringify(out, null, 2) + "\n");
  console.log(`Wrote ${path}`);
}
