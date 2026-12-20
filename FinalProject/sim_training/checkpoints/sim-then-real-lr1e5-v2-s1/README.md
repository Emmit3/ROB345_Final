# Fine-tuned v2 checkpoint

This checkpoint starts from `sim-pretrain-v2-s1` and uses five real-only fine-tuning epochs at a learning rate of `1e-5`. See the [held-out test results](test.json).

From `FinalProject`, run the experimental pole filter with your receiver's camera index.

```powershell
.\sim_training\checkpoints\sim-then-real-lr1e5-v2-s1\run_filter.ps1 -Camera 2
```

The launcher defaults to drone group 6, mixed-color masks, 0 cm extra CBF clearance, 10 visible misses, and a 10 cm match radius. The experimental filter changes the poles fed to the CBF. It uses separate color detections, calibrated fisheye rays, and logged height and yaw to update a pole map from several views. It uses level roll and pitch. Flights launched this way record under `runs/real/pole-flow-filter/`, with `filter.json` and per-step filter diagnostics.

The experimental filter has offline replay coverage. The standard launcher is `run_live.ps1`.
