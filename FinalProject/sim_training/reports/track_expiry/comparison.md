# Visible-miss pole-track expiry

A Kalman update or a detection within 10 cm supports a track. A usable check in which a track is expected to be visible and has neither kind of support adds one miss. The track expires at the configured count of consecutive misses (8 or 16 in this comparison). View boundaries, range uncertainty, detected occlusions and high-mask-coverage frames interrupt the streak. The experiment uses the existing 10 cm CBF clearance.

## Paired simulated courses

Forward completion counts all crossings of the 3.05 m line. Each pair uses the same 100 courses and a 25 s navigation limit.

| Policy and courses | Forward completions | Collisions | Timeouts | 10th-percentile clearance |
|---|---:|---:|---:|---:|
| Rule, original courses, 8 misses | 75 to 92 | 2 to 0 | 23 to 8 | 10.3 to 9.9 cm |
| Sim-only v2 seed 1, original courses, 8 misses | 74 to 89 | 2 to 2 | 23 to 8 | 6.0 to 6.5 cm |
| Rule, fresh courses, 8 misses | 77 to 90 | 1 to 1 | 22 to 9 | 8.9 to 10.1 cm |
| Rule, original courses, 16 misses | 75 to 93 | 2 to 0 | 23 to 7 | 10.3 to 10.1 cm |
| Sim-only v2 seed 1, original courses, 16 misses | 74 to 86 | 2 to 1 | 23 to 12 | 6.0 to 6.4 cm |

- Rule, original courses, 8 misses expired 286 tracks across 90 courses. New collision seeds none. Resolved collision seeds [5013, 5021].
- Sim-only v2 seed 1, original courses, 8 misses expired 287 tracks across 94 courses. New collision seeds [5069]. Resolved collision seeds [5076].
- Rule, fresh courses, 8 misses expired 256 tracks across 85 courses. New collision seeds none. Resolved collision seeds none.
- Rule, original courses, 16 misses expired 204 tracks across 79 courses. New collision seeds none. Resolved collision seeds [5013, 5021].
- Sim-only v2 seed 1, original courses, 16 misses expired 228 tracks across 89 courses. New collision seeds none. Resolved collision seeds [5076].

## Replayed cases

| Seed | Before | With expiry | Final x with expiry | Expirations |
|---|---|---|---:|---:|
| 5016 | timeout | timeout | 1.83 m | 4 |
| 5041 | timeout | in_goal | 3.05 m | 5 |
| 5013 | collision | timeout | 0.51 m | 1 |
| 5021 | collision | in_goal | 3.05 m | 2 |

## Course 5069

The original tracker crossed the finish line outside the goal box. With eight misses, the learned policy took the other side of the row and struck a pole. A retained estimate was 5.9 cm from the contacted pole at the last policy step before contact. The nearest expired estimate was 55.6 cm away. With sixteen misses the run timed out before reaching the finish line, with about 1 mm minimum simulated guard clearance. See the [three-way replay](new_collision_5069.mp4) and [recorded observations](new_collision_5069.json).

The expiry option is part of the simulator. The reports measure simulated clearance and track behavior under the simulated camera noise, pose errors and heading drift. Real-camera frames with subtle corruption also need validation before using missing detections to drop tracks in flight.
