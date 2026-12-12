"""Score real policy flights: one row per flight, then success rates per model and layout.

    python flight_results.py labeled_videos/real_eval                 # table of every live flight under here
    python flight_results.py mark labeled_videos/real_eval/clean91-live/run_03 --layout slalom --collisions 1
    python flight_results.py mark <run> --layout open --intervened --note "drifted into the net"

The flight log gives whether the drone reached the landing line, how far it got and how long it took.
Pole contacts, pilot interventions and the layout are not in the log: record them after each flight with
`mark`, which writes notes.json into the run folder. A flight counts as a success only when it reached the
line with no pole contact and no intervention, so flights without notes are listed as unmarked and left out
of the success rates.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

NOTES = "notes.json"


def wilson(successes, n, z=1.96):
    """95% Wilson score interval for a success rate; sensible for small n, unlike the normal approximation."""
    if n == 0:
        return None
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def json_lines(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def model_name(checkpoint):
    """runs/sweeps/clean68/dino-4x8-aug1.0/best.pt -> clean68/dino-4x8-aug1.0/best"""
    parts = Path(checkpoint).with_suffix("").parts
    return "/".join(parts[-3:]) if len(parts) >= 3 else "/".join(parts)


def flight_row(run):
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    end = summary.get("navigation_end") or {}
    events = {e["event"]: e for e in json_lines(run / "events.jsonl")}
    start_t = events.get("navigation_start", {}).get("t_s")
    origin = summary.get("navigation_origin_m")
    poses = [r for r in json_lines(run / "telemetry.jsonl") if start_t is None or r["t_s"] >= start_t]
    forward = end.get("forward_m")
    lateral = None
    if origin and poses:
        forward = forward if forward is not None else max(p["position_m"][0] - origin[0] for p in poses)
        lateral = max(abs(p["position_m"][1] - origin[1]) for p in poses)
    notes = json.loads((run / NOTES).read_text(encoding="utf-8")) if (run / NOTES).exists() else None
    flown = start_t is not None
    reached = end.get("reason") == "distance"
    success = None if notes is None or not flown else \
        reached and notes.get("collisions", 0) == 0 and not notes.get("intervened")
    return dict(run=run, model=model_name(summary.get("checkpoint", "?")), reached=reached, flown=flown,
                end=end.get("reason", "no end event") if flown else "not flown", forward=forward, lateral=lateral,
                seconds=(end["t_s"] - start_t) if start_t is not None and "t_s" in end else None,
                error=bool(summary.get("error")), notes=notes, success=success)


def live_runs(root):
    for path in sorted(Path(root).rglob("summary.json")):
        try:
            if json.loads(path.read_text(encoding="utf-8")).get("mode") == "live_closed_loop":
                yield path.parent
        except (json.JSONDecodeError, OSError):
            print(f"skipping unreadable {path}")


def fmt(value, spec):
    return "-" if value is None else format(value, spec)


def report(root):
    rows = [flight_row(run) for run in live_runs(root)]
    if not rows:
        print(f"No live flights under {root}")
        return rows
    print(f"{'flight':44} {'model':34} {'layout':9} {'end':10} {'fwd m':>6} {'lat m':>6} {'s':>5} "
          f"{'hits':>4} {'help':>4}  result")
    for r in rows:
        n = r["notes"] or {}
        result = "-" if not r["flown"] else "unmarked" if r["success"] is None else \
            "SUCCESS" if r["success"] else "fail"
        print(f"{str(r['run'].relative_to(root)):44.44} {r['model']:34.34} {n.get('layout', '-'):9.9} "
              f"{r['end']:10.10} {fmt(r['forward'], '6.2f')} {fmt(r['lateral'], '6.2f')} "
              f"{fmt(r['seconds'], '5.1f')} {fmt(n.get('collisions'), '4d')} "
              f"{('yes' if n.get('intervened') else 'no') if r['notes'] else '-':>4}  {result}")

    groups = defaultdict(list)
    for r in rows:
        if r["success"] is not None:
            groups[(r["model"], r["notes"].get("layout", "-"))].append(r)
    if groups:
        print(f"\n{'model':34} {'layout':9} {'success':>9} {'95% interval':>14} {'mean fwd m':>11} {'hits/flight':>12}")
        for (model, layout), group in sorted(groups.items()):
            wins, n = sum(r["success"] for r in group), len(group)
            low, high = wilson(wins, n)
            forward = [r["forward"] for r in group if r["forward"] is not None]
            hits = sum(r["notes"].get("collisions", 0) for r in group) / n
            print(f"{model:34.34} {layout:9.9} {f'{wins}/{n}':>9} {f'{low:.0%}-{high:.0%}':>14} "
                  f"{fmt(sum(forward) / len(forward) if forward else None, '11.2f')} {hits:12.2f}")
    unmarked = sum(r["flown"] and r["success"] is None for r in rows)
    if unmarked:
        print(f"\n{unmarked} flight(s) unmarked: add notes with `python flight_results.py mark <run> --layout ...`")
    return rows


def mark(run, layout, collisions, intervened, note):
    if not (run / "summary.json").exists():
        raise SystemExit(f"{run} has no summary.json; point at one flight's folder")
    notes = dict(layout=layout, collisions=collisions, intervened=intervened)
    if note:
        notes["note"] = note
    (run / NOTES).write_text(json.dumps(notes, indent=2), encoding="utf-8")
    print(f"Wrote {run / NOTES}: {notes}")


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["mark"]:
        parser = argparse.ArgumentParser(prog="flight_results.py mark", description="Record what the log can't")
        parser.add_argument("run", type=Path, help="One flight's folder, e.g. .../clean91-live/run_03")
        parser.add_argument("--layout", required=True, help="Course layout name, the same spelling every time")
        parser.add_argument("--collisions", type=int, default=0, help="Pole contacts during the flight")
        parser.add_argument("--intervened", action="store_true", help="The pilot had to take over or stop it")
        parser.add_argument("--note", help="Anything worth remembering about the flight")
        args = parser.parse_args(argv[1:])
        return mark(args.run, args.layout, args.collisions, args.intervened, args.note)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parent / "labeled_videos/real_eval")
    return report(parser.parse_args(argv).root)


if __name__ == "__main__":
    main()
