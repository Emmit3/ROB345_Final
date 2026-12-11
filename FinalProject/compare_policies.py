"""Score several checkpoints on the same held-out flights, next to a constant forward command.

    python compare_policies.py runs/a/best.pt runs/b/best.pt --trials 13 24 36 38 43 58 65
    python compare_policies.py runs/a/best.pt --split il_dataset/split_clean68.json   # uses test_trials

Every checkpoint sees the same eligible frames (idle frames trimmed, as in training). Flow policies
sample from noise, so each score is the mean over --seeds sampler seeds. Besides the command errors
from training, it reports steering decisions on the pilot's turning frames:

- turn_direction_agree: the policy turns the same way as the pilot (|vy| above --turn-threshold);
- turn_missed: the policy flies straight where the pilot turned;
- false_turn: the policy turns where the pilot flew straight.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataloader import DEFAULT_DATA_DIR, CrazyflieILDataset
from policy import FlowMatchingPolicy, action_errors, replay_actions


def decision_metrics(predicted, reference, threshold):
    vy_pred, vy_ref = predicted[:, 1], reference[:, 1]
    turning = vy_ref != 0
    pred_turn = vy_pred.abs() > threshold
    agree = (torch.sign(vy_pred) == torch.sign(vy_ref)) & pred_turn
    return dict(
        turn_direction_agree=(agree[turning].float().mean().item() if turning.any() else None),
        turn_missed=((~pred_turn)[turning].float().mean().item() if turning.any() else None),
        false_turn=(pred_turn[~turning].float().mean().item() if (~turning).any() else None),
    )


def score(predicted, reference, threshold):
    return {**action_errors(predicted, reference), **decision_metrics(predicted, reference, threshold)}


def mean_rows(rows):
    keys = [k for k, v in rows[0].items() if isinstance(v, float)]
    out = {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in keys}
    out["frames"] = rows[0]["frames"]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    trials = parser.add_mutually_exclusive_group(required=True)
    trials.add_argument("--trials", type=int, nargs="+")
    trials.add_argument("--split", type=Path, help="JSON whose test_trials are scored")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--turn-threshold", type=float, default=.03, help="m/s of |vy| that counts as turning")
    parser.add_argument("--forward", type=float, default=.2, help="Constant baseline forward speed (m/s)")
    parser.add_argument("--out", type=Path, help="Write the table as JSON")
    args = parser.parse_args()
    ids = args.trials or json.loads(args.split.read_text(encoding="utf-8"))["test_trials"]

    results, per_trial = {}, {}
    reference = None
    for path in args.checkpoints:
        policy = FlowMatchingPolicy.from_checkpoint(path)
        data = CrazyflieILDataset(args.data, trial_numbers=ids, stats=policy.stats,
                                  image_size=tuple(policy.stats["image_size"]), action_horizon=policy.model.horizon)
        loader = DataLoader(data, batch_size=64, shuffle=False)
        trial_of = torch.tensor([data.trials[t]["trial_number"] for t, _ in data.samples])
        runs = []
        for seed in range(args.seeds):
            predicted, ref = replay_actions(policy, loader, seed=seed)
            runs.append((predicted, ref))
        reference = runs[0][1]
        name = f"{path.parent.name}/{path.name}"
        results[name] = mean_rows([score(p, r, args.turn_threshold) for p, r in runs])
        per_trial[name] = {int(t): mean_rows([score(p[trial_of == t], r[trial_of == t], args.turn_threshold)
                                              for p, r in runs])["mae"] for t in trial_of.unique()}
        print(f"{name}: {results[name]}", flush=True)

    constant = torch.zeros_like(reference)
    constant[:, 0] = args.forward
    results[f"constant {args.forward} m/s forward"] = {
        k: (round(v, 4) if isinstance(v, float) else v)
        for k, v in score(constant, reference, args.turn_threshold).items()}

    keys = ["frames", "mae", "vx_mae", "vy_mae", "turn_vy_mae", "turn_direction_agree", "turn_missed", "false_turn"]
    width = max(len(n) for n in results)
    print(f"\ntrials {ids}\n{'':{width}s} " + " ".join(f"{k:>20s}" for k in keys))
    for name, row in results.items():
        cells = [row.get(k) for k in keys]
        print(f"{name:{width}s} " + " ".join(f"{c:20.4f}" if isinstance(c, float) else f"{str(c):>20s}" for c in cells))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(trials=ids, results=results, per_trial_mae=per_trial), indent=2) + "\n",
                            encoding="utf-8")


if __name__ == "__main__":
    main()
