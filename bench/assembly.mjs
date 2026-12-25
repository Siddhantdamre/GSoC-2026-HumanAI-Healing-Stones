#!/usr/bin/env node
// Reference-free assembly benchmark: how worn can the breaks get before pieces can no
// longer be matched, and does `support` tell right joins from wrong ones?
//   node bench/assembly.mjs           12 unseen stones x 5 conditions, a few minutes on 8 cores
//   node bench/assembly.mjs --quick   2 development stones, prints only (CI)
import { fork } from "node:child_process";
import { writeFileSync } from "node:fs";
import { availableParallelism } from "node:os";
import { fileURLToPath } from "node:url";
import * as A from "../docs/assembly.js";

export const CONDITIONS = [
  { name: "unworn", roughness: 0.03, wear: 0 },
  { name: "wear 0.01", roughness: 0.03, wear: 0.01 },
  { name: "wear 0.02", roughness: 0.03, wear: 0.02 },
  { name: "wear 0.03", roughness: 0.03, wear: 0.03 },
  { name: "flat breaks, unworn", roughness: 0.005, wear: 0 },
];
export function auc(pos, neg) {
  let s = 0; for (const p of pos) for (const q of neg) s += p > q ? 1 : p === q ? 0.5 : 0;
  return pos.length && neg.length ? s / (pos.length * neg.length) : null;
}
function trial({ seed, c }) {
  const stone = A.breakStone({ seed, ...CONDITIONS[c] }), r = A.solveStone(stone);
  const sum = (x) => ({ placed: A.piecesPlaced(stone, x.pose), joins: x.used.map((j) => ({ pair: [j.a, j.b], correct: A.joinCorrect(stone, j), score: Math.round(j.score), support: Math.round(j.support) })) });
  return { seed, c, byScore: sum(r.byScore), byFit: sum(r.byFit) };
}

if (process.send) process.on("message", (job) => process.send(trial(job)));
else {
  const quick = process.argv.includes("--quick");
  const seeds = quick ? [1, 4] : Array.from({ length: 12 }, (_, i) => 101 + i);
  const jobs = (quick ? [0] : CONDITIONS.map((_, c) => c)).flatMap((c) => seeds.map((seed) => ({ seed, c })));
  const done = [], total = jobs.length, threads = Math.min(6, Math.max(1, availableParallelism() - 2), total);
  await Promise.all(Array.from({ length: threads }, () => new Promise((ok, bad) => {
    const w = fork(fileURLToPath(import.meta.url)), next = () => { const j = jobs.shift(); if (j) w.send(j); else { w.disconnect(); ok(); } };
    w.on("message", (m) => { done.push(m); next(); }); w.on("error", bad); w.on("exit", (code) => code && bad(new Error(`worker exited with ${code}`))); next();
  })));
  done.sort((x, y) => x.c - y.c || x.seed - y.seed);

  const pct = (x) => `${Math.round(100 * x)}%`, table = [];
  for (const c of new Set(done.map((d) => d.c))) {
    const t = done.filter((d) => d.c === c), pieces = 6 * t.length, placed = (m) => t.reduce((s, d) => s + d[m].placed, 0) / pieces;
    const js = t.flatMap((d) => d.byFit.joins), v = js.filter((j) => j.support > 0);
    table.push({ condition: CONDITIONS[c].name, stones: t.length, placedByScore: placed("byScore"), placedByFit: placed("byFit"), wholeStones: t.filter((d) => d.byFit.placed === 6).length, joins: js.length, correct: js.filter((j) => j.correct).length, vouched: v.length, vouchedCorrect: v.filter((j) => j.correct).length });
  }
  const js = done.flatMap((d) => d.byFit.joins), split = (k) => auc(js.filter((j) => j.correct).map((j) => j[k]), js.filter((j) => !j.correct).map((j) => j[k]));
  const vouched = js.filter((j) => j.support > 0), topByScore = [...js].sort((x, y) => y.score - x.score).slice(0, vouched.length);
  const overall = { joins: js.length, correct: js.filter((j) => j.correct).length, vouched: vouched.length, vouchedCorrect: vouched.filter((j) => j.correct).length, sameNumberByScoreCorrect: topByScore.filter((j) => j.correct).length, aucSupport: split("support"), aucScore: split("score") };

  console.log("| Break surfaces | Pieces placed, score only | Pieces placed, by fit | Whole stones | Vouched-for joins that are right |\n|---|---:|---:|---:|---:|");
  for (const r of table) console.log(`| ${r.condition} | ${pct(r.placedByScore)} | ${pct(r.placedByFit)} | ${r.wholeStones}/${r.stones} | ${r.vouchedCorrect}/${r.vouched} |`);
  console.log("\n" + JSON.stringify(overall));
  if (!quick) {
    writeFileSync(new URL("../docs/assets/assembly.json", import.meta.url), JSON.stringify({ setup: { conditions: CONDITIONS, seeds, pieces: 6, noise: 0.003, correct: A.PLACED }, table, overall, trials: done }, null, 1) + "\n");
  }
}
