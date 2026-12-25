# HumanAI Healing Stones - 3D Artifact Reconstruction Pipeline

[![Live Demo](https://img.shields.io/badge/Live_Demo-open-2DA44E?style=for-the-badge&logo=githubpages)](https://siddhantdamre.github.io/GSoC-2026-HumanAI-Healing-Stones/)
[![Portfolio Guide](https://img.shields.io/badge/Portfolio-context-0969DA?style=for-the-badge&logo=github)](https://github.com/Siddhantdamre/Siddhantdamre/blob/main/PORTFOLIO.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

AI-assisted reconstruction of fragmented Mayan stone artifacts: synthetic fracture generation, a PointNet-style registration model, and classical geometric alignment (FPFH + RANSAC, then ICP) on large, noisy `.PLY` scans.

## Headline: rebuild a broken stone with no picture of the original

In the field nobody has a scan of the intact stone. [`docs/assembly.js`](docs/assembly.js) uses only the pieces: it finds which break surfaces mate, builds the stone, and then **checks each join using break faces that played no part in making it**. If other faces close up too, the join is vouched for. If pieces collide, it is flagged for a person. [Try it live](https://siddhantdamre.github.io/GSoC-2026-HumanAI-Healing-Stones/assembly.html).

| Break surfaces | Pieces placed, pair score only | Pieces placed, overall fit | Whole stones | Vouched-for joins that are right |
|---|---:|---:|---:|---:|
| unworn | 94% | **100%** | 12/12 | 60/60 |
| wear 0.01 | 88% | **93%** | 8/12 | 47/47 |
| wear 0.02 | 71% | **86%** | 6/12 | 38/39 |
| wear 0.03 | 46% | 42% | 1/12 | 4/5 |
| flat breaks, unworn | 36% | 42% | 0/12 | 8/22 |

12 synthetic stones of 6 pieces per row, none used for tuning. The stone's radius is about 1 and break roughness is 0.03. Wear is the average depth lost from *each* side of a break, so matching collapses once the loss is about as large as the roughness. Source: [`docs/assets/assembly.json`](docs/assets/assembly.json).

**Five of six [predictions written before the test](bench/PREDICTIONS.md) held.** The one that failed: I expected at least 95% of vouched-for joins to be right, and 157 of 173 (91%) were. Of the 16 mistakes, 14 come from nearly flat breaks, where several pieces can slide together and still agree with each other. So the check should not be trusted on smooth breaks. Taking the same number of joins by pair score instead gives 135 right.

## When does a fragment need a global matching stage?

This earlier benchmark covers the easier case, where the intact surface is known. The [live demo](https://siddhantdamre.github.io/GSoC-2026-HumanAI-Healing-Stones/) scrambles a fragment and runs a real registration algorithm on it in your browser. The table below is the benchmark behind it: success rate by how far the fragment starts from its true pose.

| Method | 0° | 15° | 30° | 60° | 90° | 135° | 180° | Median time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ICP point-to-point | 83% | 67% | 22% | 6% | 0% | 0% | 0% | 167 ms |
| ICP point-to-plane | 94% | 67% | 78% | 56% | 39% | 0% | 0% | 152 ms |
| Local-shape descriptors + RANSAC + ICP | 50% | 44% | 33% | 33% | 39% | 11% | 17% | 427 ms |
| **Point-pair features + ICP** | **100%** | **83%** | **89%** | **78%** | **78%** | **78%** | **83%** | 2874 ms |

18 trials per cell (3 synthetic stones × 6 fragments), Gaussian noise σ = 0.005 on a stone of radius ≈ 1. Success = rotation error < 5° and centroid error < 0.05. Source: [`docs/assets/basin.json`](docs/assets/basin.json), produced by `npm run bench`. Timings come from one machine (Node 24).

**What it shows.** ICP alone degrades quickly past 30° of initial rotation and never succeeds from 135° or more, which is why a global stage exists. Point-pair features keep the success rate between 78% and 100% at every angle, for about 20× the time. The simple descriptor + RANSAC stage is *worse* than doing nothing at small angles (50% vs 94% at 0°): a global stage that can only fail is not free.

**A bug the benchmark caught.** The first run reported point-to-plane ICP at 17% success from 60° and 6% from 90°. The cause was the stopping rule: it halted as soon as RMS rose for one iteration, which a linearised point-to-plane step can do early on. With the rule changed to stop when RMS stops *changing*, the same trials give 56% and 39%. Both versions are in the git history (`bench:` baseline commit, then the `fix(icp):` commit), and re-running the old engine reproduces the old numbers exactly.

## Quickstart (Node 20+, no install step)

```bash
npm test             # 14 tests: solver, ICP, global stage, assembly, join checks, determinism
npm run demo         # serves docs/ at http://localhost:8080 (the live demo, offline)
npm run bench:quick  # 1 stone, 3 angles, ~1.5 min
npm run bench:assembly  # first table, a few minutes, rewrites docs/assets/assembly.json
npm run bench        # second table, ~10 min, rewrites docs/assets/basin.json
```

There are no dependencies to install. The registration engine is one file, [`docs/registration.js`](docs/registration.js) (about 480 lines): Horn's closed-form rotation, a Jacobi eigen-solver, a spatial-hash nearest-neighbour index, point-to-point and point-to-plane ICP, local-shape descriptors with RANSAC, and point-pair features.

## Limitations (read before citing a number)

- **Synthetic, not the Mayan scans.** Fragments are Voronoi patches of a bumpy anisotropic ellipsoid of 2400 points, not real fracture surfaces. Real scans are larger, noisier and partly eroded.
- **Assembly is tested on easy stones.** They are solid, complete and in six pieces, and the solver is told which points lie on a break. Missing pieces, flaked edges and break detection are not handled. A piece that touches only one other cannot be vouched for.
- **The second benchmark assumes the intact surface is known.** Each fragment there is registered against the complete reference.
- **Not the Open3D pipeline.** `docs/registration.js` is a small re-implementation of the same idea, so the table says how the *method family* behaves. It does not say how `src/align_fragments.py` performs. Its local-shape descriptor is much simpler than FPFH.
- **Small cells.** 18 trials per cell, so one trial moves a rate by 5.6 points.
- **Known failure kept as a test.** On the flattest fragment, point-to-plane ICP settles a few degrees off where point-to-point recovers it exactly (`docs/registration.test.mjs`).

## Full pipeline (Python, Open3D, PyTorch)

```mermaid
flowchart LR
    A[Base 3D artifact] --> B[Synthetic shattering]
    B --> C[Point-cloud augmentation]
    C --> D[PointNet registration model]
    D --> E[Coarse transform prediction]
    E --> F[FPFH + RANSAC]
    F --> G[ICP refinement]
    G --> H[Aligned reconstruction]
```

| Path | Purpose |
| --- | --- |
| `src/augment_data.py` | Procedural shattering and synthetic dataset generation (random SE(3) transforms). |
| `src/train_model.py` | PointNet-style registration model with a 6D rotation representation. |
| `src/evaluate.py` | Evaluation and metrics. |
| `src/align_fragments.py` | FPFH, RANSAC and ICP alignment engine. |
| `src/view_assembly.py` | Colour-coded multi-fragment visualisation. |
| `run_all_pipeline.bat` | Windows orchestration script for the full pipeline. |

```bash
pip install -r requirements.txt
run_all_pipeline.bat          # Windows
python src/view_assembly.py   # visualise an assembly
```

**Training record.** [`models/loss_history.json`](models/loss_history.json) holds 100 epochs of training loss: 156.1M at epoch 1, a minimum of 1.58M at epoch 88, and 2.65M at epoch 100 ([curve](models/training_loss_curve.png)). The earlier README also quoted a "mean absolute error around 3.67" on test fragments. No file in the repository backs that number (evaluation outputs are gitignored), so it is not repeated here. Re-run `python src/evaluate.py` and commit its output to restore it.

The Python pipeline was not re-run during the latest update.

## Older fixture

`src/generate_demo_alignment.py` writes `docs/assets/demo_alignment.json`, which the previous demo page displayed. Its "aligned" state is the ground-truth inverse transform plus synthetic noise, so it illustrates the idea but measures nothing. The live demo replaced it, and the file is kept for reference.

## License

MIT
