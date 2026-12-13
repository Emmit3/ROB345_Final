# CBF safety filter with Kalman pole tracker: sim results (2026-12-13)

Calibrated simulator, 17.7 Hz policy steps, 12 flights per setup (open, center, slalom, mirrored x 3 seeds).
"Outside goal" = landed more than 0.25 m from the centre line. Commit 4960d519 code; sim pole radius 6.0 cm.

| Setup | In goal | Outside goal | Hit a pole | Stuck (timeout) | Filter changed |
|---|---|---|---|---|---|
| Rule only | 12 | 0 | 0 | 0 | - |
| Rule + CBF, clearance 0.10 m | 12 | 0 | 0 | 0 | 12% of commands |
| Rule + CBF, clearance 0.15 m | 12 | 0 | 0 | 0 | 16% |
| Hybrid (learned) only | 9 | 3 | 0 | 0 | - |
| Hybrid + CBF, 0.05 m | 7 | 5 | 0 | 0 | 17% |
| Hybrid + CBF, 0.10 m | 7 | 5 | 0 | 0 | 22% |
| Hybrid + CBF, 0.15 m | 6 | 6 | 0 | 0 | 25% |

Earlier first-version filter (simple tracker, 20 Hz): hybrid + commit + CBF jammed (5/12 timeouts).

Findings
- New tracker: no collisions and no jams in any setup.
- Rule + CBF: 12/12 at both clearances, ends within 6 cm of the centre line, about 1 s slower than rule only.
- Hybrid failures are all "outside goal" (0.26-0.41 m off centre): the learned model does not return to
  the centre line after a dodge; the filter's extra clearance makes that slightly worse. Not a safety failure.
- Not yet measured: the actual minimum guard-to-pole gap in each flight.

Recommended first real flight: rule + CBF, clearance 0.15 m.
