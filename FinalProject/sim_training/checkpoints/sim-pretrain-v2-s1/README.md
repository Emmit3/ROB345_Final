# Sim-only v2, seed 1

`model.pt` is the final EMA from 12 epochs on the 2,000-flight `sim_v2` dataset. It used simulated policy training
batches and real validation flights for reporting. The simulator uses real-flight calibration. The checkpoint was
not fine-tuned. Separate standard and gentle fine-tunes are in `sim-then-real-v2-s1` and `sim-then-real-gentle-v2-s1`.
See [test metrics](test.json) and [training metrics](metrics.jsonl).

Run the experimental 16-miss tracker offline from `FinalProject/`.

```powershell
.\.venv\Scripts\python.exe -m sim_training.eval.closed_loop --policy pole-flow --checkpoint sim_training/checkpoints/sim-pretrain-v2-s1/model.pt --rules plain --cbf 0.10 --tracker-miss-limit 16 --tracker-match-radius 0.10 --seed 5000 --courses 100 --workers 6 --name sim-only-expiry-16x10
```

The live command below uses the v2 masker and the existing flight tracker. The operator runs it to start a real
flight. The live decision window opens automatically. This example selects drone 4 and local camera 0.
Use `sim_training.camera_check` to confirm the receiver index and substitute it if needed.

```powershell
.\.venv\Scripts\python.exe -m sim_training.live_v2 live --model sim_training/checkpoints/sim-pretrain-v2-s1/model.pt --rules plain --cbf 0.10 --color blue --group 4 --camera 0
```
