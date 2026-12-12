# all81-chunk16-ema

Flow-matching flight policy trained 2026-12-12 on 81 real demos (blue and red poles); trials
13, 24, 36, 38, 43, 58, 65, 75, 83, 91 held out. Fly `model.pt` (final epoch, averaged weights).

Recipe (see reports/Drone imitation learning best practices.md):
frozen DINOv2-S/14, 4x8 pooled grid, 16-step plans, lr 3e-4 cosine with 500 warmup steps,
weight EMA 0.999, 30 epochs, pole-recolour augmentation 1.0, labels shifted 3 frames earlier
for pilot reaction time, samples near lateral key changes drawn 3x as often.

    python train.py --out runs/all81-chunk16-ema --train-trials <81 ids> --val-trials 13 24 36 38 43 58 65 75 83 91 \
        --epochs 30 --encoder dinov2 --pool-grid 4 8 --mask-augment 1.0 --horizon 16 --lr 3e-4 \
        --lr-schedule cosine --warmup-steps 500 --ema 0.999 --label-lag 3 --change-weight 3 --change-radius 5 --save-every 5

Fly it (the player uses 4 steps of each plan, skipping the first for latency, and no smoothing):

    python player.py live --checkpoint checkpoints/all81-chunk16-ema/model.pt --group 4 --camera 1 --noise fixed \
        --seconds 20 --eval-out labeled_videos/real_eval/chunk16-live

Not yet flown on the real drone. Held-out replay MAE 0.078 m/s (labels shifted by 3 frames, so not
comparable with earlier runs).
