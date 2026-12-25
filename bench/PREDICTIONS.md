# Assembly benchmark: predictions written before the test run

Engine and settings were tuned on stones 1-4 only. The test uses stones 101-112, never generated before this file was committed. "Placed" = pieces in the largest correctly arranged group, out of 6. A join is "vouched for" when its support is above 0 (`verify` in `docs/assembly.js`).

| # | Prediction | Why I expect it |
|---|---|---|
| P1 | Unworn breaks: assembly by fit places at least 90% of pieces. | 18 of 18 on stones 1, 3 and 4 (stone 2 not run unworn with the final code). |
| P2 | Unworn and lightly worn (0.01): assembly by fit places at least as many pieces as the score-only baseline. | It rescued stone 4. |
| P3 | Heavily worn (0.03): assembly by fit is NOT better than score only. | It was worse on stones 3 and 4. |
| P4 | Over all conditions, at least 95% of vouched-for joins are correct. | No exception in the eight tuning runs. |
| P5 | Support separates right from wrong joins better than the pair score does, by at least 0.05 AUC. | Wrong joins got negative support almost every time. |
| P6 | Nearly flat, unworn breaks (roughness 0.005 instead of 0.03): under 60% of pieces placed. | A flat face can slide along its neighbour. |
