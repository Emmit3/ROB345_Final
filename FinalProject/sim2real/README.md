# sim2real — training the pole-course policy entirely in simulation

| File | Who | What |
| --- | --- | --- |
| `sim.py` | Claude | Batched planar course in PyTorch: drone position/velocity, random pole layouts, command lag + delay, collisions, ray caster |
| `check_sim.py` | Claude | Plumbing checks: matches MuJoCo (`simulation_room.xml`) within 0.55 mm over 80 ticks, delay, raycast, speed |
| `core.py` | **Tian** | `observe`, `reward`, `terminated` — empty on purpose |
| `PREDICTIONS.md` | **Tian** | What you expect before each run, and what happened |

Next pieces (Tian): system ID of `Dynamics` from `il_dataset/*/data_log.json`, then `core.py`,
then the world model and the policy update through imagined rollouts.

## Running on palisades

Code and venv live in `~/rob345_s2r` on prism-palisades (root disk; `/mnt/prism-tigerdata`
is not writable from the mzhang account). GPUs 0, 1, 3 only.

```sh
rsync -a simulation_room.xml sim2real prism-palisades:rob345_s2r/
ssh prism-palisades 'cd ~/rob345_s2r && CUDA_VISIBLE_DEVICES=0 .venv/bin/python sim2real/check_sim.py'
```

Speed on one RTX PRO 6000: about 1.9 M world-steps/s at 4096 worlds with a 32-ray scan.
