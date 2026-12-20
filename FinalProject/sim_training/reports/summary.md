# Sim training results

Direction and full-dodge rates use the held-out real test flights. Action MAE uses real validation flights and is reported in m/s.

Closed-loop simulation uses 100 courses from seed 5000, with a 25 s navigation limit. The rule and learned policies use CBF 0.10. Forward completion (`sim_crossing`) counts every crossing of the 3.05 m line. A goal-box hit (`sim_goal`) also requires meeting the lateral tolerance. The table reports mean ± standard deviation across seeds (n).

| recipe | n | test_dir | val_mae | sim_crossing | sim_collision | sim_timeout | sim_goal | sim_flips | val_dir | full_dodge |
|---|---|---|---|---|---|---|---|---|---|---|
| cotrain-v2 | 3 | 0.773 ± 0.005 | 0.0608 ± 0.0006 | 0.670 ± 0.008 | 0.020 ± 0.008 | 0.307 ± 0.012 | 0.363 ± 0.017 | 0.575 ± 0.027 | 0.754 ± 0.003 | 0.234 ± 0.002 |
| real-only-orig | 1 | 0.754 | 0.0725 | – | – | – | – | – | 0.726 | 0.171 |
| real-only-v1c | 1 | 0.752 | 0.0725 | – | – | – | – | – | 0.724 | 0.171 |
| real-only-v2 | 3 | 0.762 ± 0.007 | 0.0718 ± 0.0001 | 0.647 ± 0.029 | 0.020 ± 0.008 | 0.333 ± 0.037 | 0.270 ± 0.022 | 0.903 ± 0.027 | 0.728 ± 0.003 | 0.178 ± 0.003 |
| sim-pretrain-v1 | 1 | 0.770 | 0.0596 | 0.760 | 0.020 | 0.210 | 0.400 | 0.516 | 0.780 | 0.216 |
| sim-pretrain-v2 | 3 | 0.779 ± 0.007 | 0.0585 ± 0.0007 | 0.733 ± 0.017 | 0.027 ± 0.005 | 0.230 ± 0.016 | 0.413 ± 0.012 | 0.566 ± 0.013 | 0.769 ± 0.007 | 0.178 ± 0.010 |
| sim-then-real-gentle-v2 | 3 | 0.762 ± 0.004 | 0.0653 ± 0.0016 | 0.677 ± 0.005 | 0.023 ± 0.005 | 0.287 ± 0.005 | 0.353 ± 0.017 | 0.624 ± 0.035 | 0.759 ± 0.007 | 0.176 ± 0.019 |
| sim-then-real-v1 | 1 | 0.737 | 0.0691 | 0.580 | 0.040 | 0.380 | 0.280 | 0.720 | 0.732 | 0.227 |
| sim-then-real-v2 | 3 | 0.752 ± 0.008 | 0.0692 ± 0.0002 | 0.607 ± 0.017 | 0.027 ± 0.009 | 0.363 ± 0.017 | 0.277 ± 0.005 | 0.698 ± 0.026 | 0.741 ± 0.004 | 0.211 ± 0.010 |

Baseline `expert` had 100% forward completion, 0% collisions, 0% timeouts, 97% goal-box hits and 0.06 flips/s.

Baseline `rule-cbf` had 75% forward completion, 2% collisions, 23% timeouts, 59% goal-box hits and 0.16 flips/s.
