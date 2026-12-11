"""Train a set of policy variants one after another on the GPU, with time estimates and pause/resume.

    python sweep.py run              # start, or continue where the sweep stopped
    python sweep.py status           # per-run progress, best validation numbers and time left
    python sweep.py pause            # finish the current epoch, save, and stop the sweep

Ctrl+C in the sweep's terminal also pauses at the next epoch boundary (press it twice to abort).
Each run lives in runs/sweeps/<sweep>/<name>; a finished run is skipped, a partial one is resumed
from its latest complete epoch with train.py --resume.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPLIT = "il_dataset/split_clean68.json"
EPOCHS = 6

# name -> train.py arguments. Order is priority: the most informative comparisons run first.
SWEEPS = {
    "clean68": {
        "dino-2x4-aug0.7": "--encoder dinov2 --pool-grid 2 4 --mask-augment 0.7",
        "dino-4x8-aug0.7": "--encoder dinov2 --pool-grid 4 8 --mask-augment 0.7",
        "dino-2x4-noaug": "--encoder dinov2 --pool-grid 2 4 --mask-augment 0",
        "dino-4x8-aug1.0": "--encoder dinov2 --pool-grid 4 8 --mask-augment 1.0",
        "dino-4x8-aug0.7-h4": "--encoder dinov2 --pool-grid 4 8 --mask-augment 0.7 --horizon 4",
        "dino-4x8-aug0.7-lr3e-4": "--encoder dinov2 --pool-grid 4 8 --mask-augment 0.7 --lr 3e-4",
        "cnn-2x4-aug0.7": "--encoder cnn --pool-grid 2 4 --mask-augment 0.7",
        "dino-4x8-aug0.7-seed1": "--encoder dinov2 --pool-grid 4 8 --mask-augment 0.7 --seed 1",
    },
}
# Seconds per epoch before a run of that encoder has been measured (RTX 4070 Laptop, GPU pipeline).
FALLBACK_EPOCH_SECONDS = {"dinov2": 110.0, "cnn": 60.0}
MEMORY_ERRORS = ("bad allocation", "out of memory", "CUDA error: out of memory")
MEMORY_RETRIES, RETRY_SECONDS = 3, 60


def tail(log, size=3000):
    with open(log, "rb") as file:
        file.seek(max(0, file.seek(0, 2) - size))
        return file.read().decode("utf-8", "replace").splitlines()


def encoder_of(arguments):
    words = arguments.split()
    return words[words.index("--encoder") + 1] if "--encoder" in words else "cnn"


def history(run):
    path = run / "metrics.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def last_progress(log):
    """The newest in-epoch 'batch k/n' line from a run's log, as (k, n), or None."""
    if not log.exists():
        return None
    with open(log, "rb") as file:
        file.seek(max(0, file.seek(0, 2) - 4000))
        tail = file.read().decode("utf-8", "replace").splitlines()
    for line in reversed(tail):
        if " batch " in line and "/" in line:
            try:
                k, n = line.split(" batch ")[1].split()[0].split("/")
                return int(k), int(n)
            except (IndexError, ValueError):
                return None
        if line.startswith("{"):
            return None
    return None


def plan(root, configs, epochs):
    rows, measured = [], {}
    for name, arguments in configs.items():
        run = root / name
        done = history(run)
        if done:
            measured.setdefault(encoder_of(arguments), []).extend(m["seconds"] for m in done)
        rows.append(dict(name=name, arguments=arguments, run=run, history=done))
    for row in rows:
        samples = [m["seconds"] for m in row["history"]] or measured.get(encoder_of(row["arguments"]))
        per_epoch = (sum(samples) / len(samples)) if samples else FALLBACK_EPOCH_SECONDS[encoder_of(row["arguments"])]
        remaining = epochs - len(row["history"])
        partial = last_progress(root / f"{row['name']}.log") if remaining else None
        if partial and partial[1]:
            remaining -= partial[0] / partial[1]
        row.update(per_epoch=per_epoch, remaining_seconds=max(0.0, remaining) * per_epoch, partial=partial)
    return rows


def duration(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m" if seconds >= 3600 else f"{seconds // 60}m{seconds % 60:02d}s"


def status(root, configs, epochs):
    rows = plan(root, configs, epochs)
    paused = (root / "PAUSE").exists()
    print(f"Sweep {root}  ({epochs} epochs per run{', PAUSE requested' if paused else ''})")
    print(f"{'run':26} {'epochs':>8} {'best val MAE':>12} {'turn vy MAE':>12} {'s/epoch':>8} {'left':>8}")
    for row in rows:
        done = row["history"]
        best = min(done, key=lambda m: m["mae"]) if done else None
        state = f"{len(done)}/{epochs}"
        if row["partial"] and len(done) < epochs:
            state += f"+{row['partial'][0] * 100 // row['partial'][1]}%"
        print(f"{row['name']:26} {state:>8} "
              f"{best['mae'] if best else float('nan'):12.4f} {best.get('turn_vy_mae', float('nan')) if best else float('nan'):12.4f} "
              f"{row['per_epoch']:8.0f} {duration(row['remaining_seconds']):>8}")
    total = sum(row["remaining_seconds"] for row in rows)
    print(f"Estimated time left: {duration(total)} (finishes about {time.strftime('%H:%M', time.localtime(time.time() + total))})")


def run(root, configs, epochs, sweep_pause):
    sweep_pause.unlink(missing_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    for row in plan(root, configs, epochs):
        if len(row["history"]) >= epochs:
            continue
        status(root, configs, epochs)
        directory, log = row["run"], root / f"{row['name']}.log"
        (directory / "PAUSE").unlink(missing_ok=True)  # a stale request would stop the run at once
        for attempt in range(1, MEMORY_RETRIES + 2):
            if (directory / "latest.pt").exists():
                command = ["--resume", str(directory), "--epochs", str(epochs)]
            else:
                if directory.exists() and not any(directory.glob("*.pt")):
                    shutil.rmtree(directory)  # a start that crashed before its first epoch saved nothing
                command = ["--out", str(directory), "--split", SPLIT, "--epochs", str(epochs), *row["arguments"].split()]
            command = [sys.executable, "-u", str(HERE / "train.py"), *command]
            print(f"\n=== {row['name']}: {' '.join(command[2:])}", flush=True)
            interrupted = False
            with open(log, "a", encoding="utf-8") as output:
                child = subprocess.Popen(command, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, encoding="utf-8", errors="replace", bufsize=1)
                forwarded = False
                try:
                    for line in child.stdout:
                        sys.stdout.write(line)
                        sys.stdout.flush()
                        output.write(line)
                        output.flush()
                        # train.py checks its own PAUSE file between epochs; pass the sweep's request on.
                        if sweep_pause.exists() and not forwarded and directory.exists():
                            (directory / "PAUSE").touch()
                            forwarded = True
                except KeyboardInterrupt:
                    # The console sent Ctrl+C to train.py too; it saves at the epoch boundary.
                    interrupted = True
                    print("\nSweep pausing after this epoch (Ctrl+C again aborts the epoch).", flush=True)
                    for line in child.stdout:
                        sys.stdout.write(line)
                        output.write(line)
                code = child.wait()
            out_of_memory = code != 0 and not interrupted and any(
                marker in line for line in tail(log) for marker in MEMORY_ERRORS)
            if not out_of_memory or attempt > MEMORY_RETRIES:
                break
            # Windows backs GPU memory with system commit; when other programs hold most of it an
            # allocation can fail. Completed epochs are saved, so wait and resume from the last one.
            print(f"{row['name']} ran out of memory (attempt {attempt}); retrying in {RETRY_SECONDS} s.", flush=True)
            time.sleep(RETRY_SECONDS)
        if code != 0:
            print(f"{row['name']} exited with code {code}; see {log}. Stopping the sweep.", flush=True)
            return code
        if interrupted or sweep_pause.exists() or len(history(directory)) < epochs:
            sweep_pause.unlink(missing_ok=True)
            print(f"Sweep paused. Continue with: python sweep.py run", flush=True)
            status(root, configs, epochs)
            return 0
    print("\nSweep finished.", flush=True)
    status(root, configs, epochs)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run", "status", "pause"))
    parser.add_argument("--sweep", choices=sorted(SWEEPS), default="clean68")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--only", nargs="+", metavar="NAME", help="Restrict to these runs of the sweep")
    args = parser.parse_args(argv)
    configs = SWEEPS[args.sweep]
    if args.only:
        unknown = set(args.only) - set(configs)
        if unknown:
            parser.error(f"unknown runs: {', '.join(sorted(unknown))}")
        configs = {name: configs[name] for name in args.only}
    root = HERE / "runs" / "sweeps" / args.sweep
    sweep_pause = root / "PAUSE"
    if args.action == "status":
        status(root, configs, args.epochs)
    elif args.action == "pause":
        root.mkdir(parents=True, exist_ok=True)
        sweep_pause.touch()  # the running sweep forwards this to the active run
        print("Pause requested: the current run saves at its next epoch boundary, then the sweep stops.")
    else:
        sys.exit(run(root, configs, args.epochs, sweep_pause))


if __name__ == "__main__":
    main()
