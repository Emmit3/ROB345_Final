"""Fly `player.py` unchanged, with pole masker v2 swapped in for the live pole mask.

    .venv/Scripts/python.exe -m sim_training.live_v2 live --model rule --cbf 0.10 --color blue --group 6 --camera 0
    .venv/Scripts/python.exe -m sim_training.live_v2 --masker v1 live ...     # the original mask, nothing patched

The launcher handles `--masker`, the opt-in `--filter` and expiry flags, and `--color auto`.

v2 (sim_training/scene/masker.py: pole_mask_v2) keeps today's HSV mask as seeds and adds the fainter
pole-coloured pixels touching them; its parameters are the "best" entry of reports/masker_tune.json. New
policies are trained on v2 features (scene/refeature.py), so the live path has to mask with v2 too.

Where the live path masks a frame, and how each one is switched (v2 only):
  rule_policy.RulePolicy.features     imports augmentation.augment.pole_mask_hsv when called
  safety_filter.SafePolicy            imports it in __init__ and keeps it as self.mask_fn (the CBF pole tracker)
  pole_features.frame_features        imports it when called (not used live today; covered anyway)
      -> all three follow the patched attribute augmentation.augment.pole_mask_hsv
  pole_flow.PoleFlowPolicy.plan_frame `from augmentation.augment import pole_mask_hsv` at import (map models)
      -> pole_flow.pole_mask_hsv is patched
  live_view (the window's mask tint)  module-level import, and the window runs as its own process
      -> live_view.pole_mask_hsv is patched here, and the window process is started through this file so it
         patches itself the same way
  sim_training.scene.masker.pole_mask_hsv stays the ORIGINAL: v2 uses it for its seeds.
Every caller crops the frame to rows 110.. before masking, so v2 sees the same 370 x 640 image that
refeature.py masks for training. The run folder of each recorded flight also gets masker.json.
"""
import argparse
import json
import os
import subprocess
import sys
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import augmentation.augment as augment  # noqa: E402

V1 = augment.pole_mask_hsv              # the original, captured before anything is patched
from sim_training.scene import masker   # noqa: E402  (binds masker.pole_mask_hsv = V1 for its seeds)
from sim_training.camera_check import open_source  # noqa: E402
from sim_training.eval.track_expiry import DEFAULT_MATCH_RADIUS_M, VisibleMissPoleTracker  # noqa: E402

TUNE_FILE = ROOT / "sim_training" / "reports" / "masker_tune.json"
PARAM_KEYS = ("s_drop", "v_drop", "hue_widen", "grow_iters")
LIVE_VIEW_KEY = os.path.normcase(os.path.abspath(ROOT / "live_view.py"))
TAG = "[live_v2]"

_undo = []          # (owner, attribute, previous value) in patch order, for uninstall()
_made = []          # the v2 functions install() created (to find stray bindings in uninstall())
_active = {"masker": "v1", "params": {}}


def load_params(path=TUNE_FILE):
    best = json.loads(Path(path).read_text(encoding="utf-8"))["best"]
    return {k: int(best[k]) for k in PARAM_KEYS}


def make_v2(params):
    """A drop-in for augmentation.augment.pole_mask_hsv: same arguments, HxW uint8 mask, pole = 255."""
    params = dict(params)

    def pole_mask_hsv_v2(frame_bgr, color="blue", min_area=30):
        if min_area != 30:      # v2's seeds always use the default; no live caller passes min_area
            raise ValueError("pole_mask_hsv_v2 supports only the default min_area=30")
        if color == "mixed":
            return masker.pole_mask_v2(frame_bgr, "red", **params) | masker.pole_mask_v2(frame_bgr, "blue", **params)
        return masker.pole_mask_v2(frame_bgr, color, **params)

    pole_mask_hsv_v2.params = params
    return pole_mask_hsv_v2


def _set(owner, name, value):
    _undo.append((owner, name, getattr(owner, name)))
    setattr(owner, name, value)


def self_check(fn):
    """Mask a synthetic frame before anything flies: same shape, dtype and 0/255 values as v1, a superset of v1."""
    frame = np.full((370, 640, 3), 90, np.uint8)
    frame[40:330, 300:330] = (200, 80, 20)        # a blue pole (BGR)
    frame[40:330, 330:338] = (150, 120, 105)      # its shaded edge: blue hue, saturation below v1's
    frame[40:330, 500:530] = (60, 60, 200)        # a red pole
    for color in ("blue", "red"):
        ref, out = V1(frame, color), fn(frame, color)
        if out.shape != ref.shape or out.dtype != ref.dtype or not set(np.unique(out)) <= {0, 255}:
            raise RuntimeError(f"masker self-check failed for {color}: {out.shape} {out.dtype} {np.unique(out)}")
        if (ref > 0).sum() == 0 or ((ref > 0) & (out == 0)).any():
            raise RuntimeError(f"masker self-check failed for {color}: v2 lost pixels of the v1 mask")


class _ViewerSubprocess:
    """Stands in for the `subprocess` module inside live_view only: the live window process is started as
    `python -m sim_training.live_v2 --viewer-process ...` so its mask tint uses the same masker as the flight."""

    def __init__(self, real, viewer_args):
        self._real, self._viewer_args = real, list(viewer_args)

    def __getattr__(self, name):
        return getattr(self._real, name)

    def Popen(self, args, *a, **k):
        if isinstance(args, (list, tuple)) and len(args) == 2 and \
                os.path.normcase(os.path.abspath(str(args[1]))) == LIVE_VIEW_KEY:
            args = [args[0], "-m", "sim_training.live_v2", "--viewer-process", *self._viewer_args]
            k.setdefault("cwd", str(ROOT))
        return self._real.Popen(args, *a, **k)


_ROOT_KEY = os.path.normcase(os.path.abspath(ROOT)) + os.sep
_NOT_LIVE = tuple(_ROOT_KEY + part + os.sep for part in ("sim_training", ".venv"))


def _project_modules():
    """Already-imported FinalProject modules outside sim_training/ and .venv/. String checks only (no
    filesystem calls per module: thousands of torch modules are loaded), and never raises."""
    for mod in list(sys.modules.values()):
        try:
            f = getattr(mod, "__file__", None) if mod is not None else None
            key = os.path.normcase(os.path.abspath(f)) if f else ""
        except Exception:
            continue
        if key.startswith(_ROOT_KEY) and not key.startswith(_NOT_LIVE):
            yield mod


def _bindings(value_test):
    """(module, attribute) of project-module globals for which value_test(value) is true."""
    out = []
    for mod in _project_modules():
        try:
            out += [(mod, attr) for attr, value in list(vars(mod).items()) if value_test(value)]
        except Exception:
            continue
    return out


def install(name="v2", params=None, scope="flight", tracker_expiry=None, use_filter=False):
    """Switch the live pole mask to `name`. Returns the patched bindings, as text.

    scope "flight": the policy stack, the live window (in-process tint and its process) and masker.json in
    flight logs. "viewer": only the window's tint (used inside the window process). 'v1' leaves the mask alone."""
    uninstall()
    patched = []
    if name not in ("v1", "v2"):
        raise ValueError(f"unknown masker {name!r} (v1 or v2)")
    if use_filter and (name != "v2" or scope != "flight" or tracker_expiry is None):
        raise ValueError("--filter needs the v2 live path and tracker expiry settings")
    if name == "v2":
        params = load_params() if params is None else {k: int(params[k]) for k in PARAM_KEYS}
        fn = make_v2(params)
        self_check(fn)
        import live_view                               # import every target BEFORE patching, so each one's
        if scope == "flight":                          # import-time binding is the original (and undo restores it)
            import pole_flow
        _made.append(fn)
        _set(masker, "pole_mask_hsv", V1)              # v2's seeds must stay the original mask
        _set(augment, "pole_mask_hsv", fn)             # RulePolicy, SafePolicy, frame_features import it from here
        _set(live_view, "pole_mask_hsv", fn)           # the window's mask tint (bound at import)
        patched += ["augmentation.augment.pole_mask_hsv", "live_view.pole_mask_hsv"]
        if scope == "flight":
            _set(pole_flow, "pole_mask_hsv", fn)       # PoleFlowPolicy with a pole map (bound at import)
            patched.append("pole_flow.pole_mask_hsv")
            for mod, attr in _bindings(lambda v: v is V1):   # anything else that bound the original at import
                _set(mod, attr, fn)
                patched.append(f"{mod.__name__}.{attr}")
            args = ["v2", *(f"{k}={v}" for k, v in params.items())]
            _set(live_view, "subprocess", _ViewerSubprocess(subprocess, args))
            patched.append("live_view.subprocess (the window process is started via this launcher)")
        _active.update(masker="v2", params=params)
    if scope == "flight":
        if tracker_expiry is not None:
            patched += _install_tracker_expiry(tracker_expiry, use_filter)
        patched += _record_masker_in_flight_logs(tracker_expiry, use_filter)
    return patched


def _has_color_signal(crop):
    """Recognize monochrome feed loss such as analog snow before using missing color as evidence."""
    sub = crop[::8, ::8]
    return bool(sub.size and (np.ptp(sub, axis=2) >= 12).mean() >= 0.05)


def _install_filter_pose():
    import player
    from sim_training.eval.pole_filter import PoseSamples

    samples = PoseSamples()
    position_log = player.position_log

    @contextmanager
    def observe_filter_pose(cf, target_m, rate, max_age, observe_pose=None, observe_xy=None):
        samples.latest = None

        def receive(*args):
            samples.observe(*args)
            if observe_pose is not None:
                observe_pose(*args)

        with position_log(cf, target_m, rate, max_age, observe_pose=receive, observe_xy=observe_xy) as distance:
            yield distance

    _set(player, "position_log", observe_filter_pose)
    return samples.read


def _install_tracker_expiry(settings, use_filter=False):
    import pole_flow
    from safety_filter import SafePolicy

    build = pole_flow.build_pole_policy
    if use_filter:
        from sim_training.eval.pole_filter import CalibratedPoleTracker, configure_pole_filter
        read_pose = _install_filter_pose()

    def build_with_expiry(*args, **kwargs):
        policy, inner = build(*args, **kwargs)
        if not isinstance(policy, SafePolicy) or policy.kind != "kf":
            raise SystemExit(f"{TAG} tracker expiry requires --cbf with the kf tracker")
        if use_filter:
            tracker = CalibratedPoleTracker(settings["miss_limit"], settings["match_radius_m"], pose=read_pose)
            configure_pole_filter(policy, tracker)
        else:
            policy.map = tracker = VisibleMissPoleTracker(settings["miss_limit"], settings["match_radius_m"])
        plan = policy.plan_frame

        def plan_with_expiry(frame, *args, **kwargs):
            crop = frame[policy.stats["crop_top"]:] if frame.shape[0] == 480 else frame
            tracker.frame_usable_for_expiry = _has_color_signal(crop)
            prior = len(tracker.expired_positions)
            command = plan(frame, *args, **kwargs)
            policy.last["expiry_color_signal"] = tracker.frame_usable_for_expiry
            if expired := tracker.expired_positions[prior:]:
                policy.last["expired_poles"] = expired
            if use_filter:
                policy.last.update(filter_pose_fresh=tracker.pose_fresh, filter_map_fits=tracker.map_fits)
            return command

        policy.plan_frame = plan_with_expiry
        return policy, inner

    _set(pole_flow, "build_pole_policy", build_with_expiry)
    return (["pole_flow.build_pole_policy (filter)", "player.position_log (height and yaw for filter)"] if use_filter
            else ["pole_flow.build_pole_policy (visible-miss KF tracker)"])


def _record_masker_in_flight_logs(tracker_expiry=None, use_filter=False):
    try:
        import flight_log
    except Exception as exc:                            # live() would report this itself
        print(f"{TAG} flight logs will not record the masker ({exc})")
        return []
    enter = flight_log.FlightLog.__enter__

    def __enter__(self):
        out = enter(self)
        try:
            info = dict(masker=_active["masker"], params=_active["params"],
                        source=str(TUNE_FILE) if _active["masker"] == "v2" else "augmentation.augment.pole_mask_hsv")
            (self.directory / "masker.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
            if tracker_expiry is not None:
                (self.directory / "tracker_expiry.json").write_text(
                    json.dumps(tracker_expiry, indent=1), encoding="utf-8")
            if use_filter:
                (self.directory / "filter.json").write_text(
                    json.dumps(dict(filter="calibrated_multiview", pose=["z", "yaw"], per_color=True), indent=1),
                    encoding="utf-8")
        except OSError as exc:
            print(f"{TAG} could not write masker.json: {exc}")
        return out

    _set(flight_log.FlightLog, "__enter__", __enter__)
    return ["flight_log.FlightLog.__enter__ (adds masker.json to each recorded run)"]


def uninstall():
    """Undo install(). Project modules first imported while v2 was active bound it at import: reset those too."""
    while _undo:
        owner, name, value = _undo.pop()
        setattr(owner, name, value)
    if _made:
        for mod, attr in _bindings(lambda v: any(v is f for f in _made)):
            setattr(mod, attr, V1)
    _made.clear()
    _active.update(masker="v1", params={})


def banner(name, params):
    if name == "v1":
        return f"{TAG} pole masker: v1 (original augmentation.augment.pole_mask_hsv; the mask is not patched)"
    kv = " ".join(f"{k}={v}" for k, v in params.items())
    return (f"{TAG} pole masker: v2 hysteresis (sim_training.scene.masker.pole_mask_v2) {kv}  "
            f"[{TUNE_FILE.relative_to(ROOT).as_posix()}]")


def split_argv(argv):
    """Remove `--masker X` / `--masker=X` (anywhere); everything else is passed on unchanged."""
    rest, name, i = [], "v2", 0
    while i < len(argv):
        a = argv[i]
        if a == "--masker":
            if i + 1 >= len(argv):
                raise SystemExit(f"{TAG} --masker needs v1 or v2")
            name, i = argv[i + 1], i + 2
            continue
        if a.startswith("--masker="):
            name, i = a.split("=", 1)[1], i + 1
            continue
        rest.append(a)
        i += 1
    if name not in ("v1", "v2"):
        raise SystemExit(f"{TAG} --masker must be v1 or v2, not {name!r}")
    return name, rest


def _expiry_args(argv, default_miss_limit=None):
    parser = argparse.ArgumentParser(prog="sim_training.live_v2", add_help=False, allow_abbrev=False)
    parser.add_argument("--tracker-miss-limit", type=int, default=default_miss_limit)
    parser.add_argument("--tracker-match-radius", type=float)
    args, rest = parser.parse_known_args(argv)
    if args.tracker_miss_limit is None:
        if args.tracker_match_radius is not None:
            parser.error("--tracker-match-radius requires --tracker-miss-limit")
        return None, rest
    radius = DEFAULT_MATCH_RADIUS_M if args.tracker_match_radius is None else args.tracker_match_radius
    if args.tracker_miss_limit < 1 or not np.isfinite(radius) or radius <= 0:
        parser.error("tracker miss limit and match radius must be positive and finite")
    if rest[:1] != ["live"]:
        parser.error("tracker expiry is available for the live subcommand")
    policy_options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    policy_options.add_argument("--cbf", type=float)
    policy_options.add_argument("--tracker", default="kf")
    policy, _ = policy_options.parse_known_args(rest)
    if policy.cbf is None or not np.isfinite(policy.cbf) or policy.cbf < 0 or policy.tracker != "kf":
        parser.error("tracker expiry requires --cbf with a nonnegative clearance and the kf tracker")
    return dict(miss_limit=args.tracker_miss_limit, match_radius_m=radius), rest


def _choose_color(capture, mask_fn):
    from safety_filter import detect

    votes = deque(maxlen=12)
    for _ in range(42):
        ok, frame = capture.read()
        if not ok:
            raise OSError("camera stopped returning frames during color selection")
        crop = frame[110:] if frame.shape[0] == 480 else frame
        supported = set()
        if _has_color_signal(crop):
            for color in ("red", "blue"):
                mask = mask_fn(crop, color)
                if np.count_nonzero(mask) / mask.size <= 0.35 and any(
                        m["range"] <= 2.0 and abs(m["bearing"]) <= np.deg2rad(40) for _, _, m in detect(mask)):
                    supported.add(color)
        votes.append(supported)
        if len(votes) == votes.maxlen:
            red = sum("red" in sample for sample in votes)
            blue = sum("blue" in sample for sample in votes)
            if sum(sample == {"red", "blue"} for sample in votes) >= 8:
                return "mixed"
            if red >= 8 and blue <= 2:
                return "red"
            if blue >= 8 and red <= 2:
                return "blue"
    raise ValueError("unclear pole colors in the preview; select --color red, blue or mixed")


def _resolve_color(argv, name, params, auto_default=False):
    parser = argparse.ArgumentParser(prog="sim_training.live_v2", add_help=False, allow_abbrev=False)
    parser.add_argument("--color")
    args, rest = parser.parse_known_args(argv)
    color = args.color or ("auto" if auto_default else None)
    if color not in ("auto", "mixed"):
        return argv
    if argv[:1] != ["live"] or name != "v2":
        parser.error("--color auto and mixed require the v2 masker and the live subcommand")
    if color == "mixed":
        return argv
    source = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    input_source = source.add_mutually_exclusive_group()
    input_source.add_argument("--camera", type=int, default=0)
    input_source.add_argument("--stream-url")
    camera, _ = source.parse_known_args(rest)
    try:
        capture = open_source(camera.camera, camera.stream_url)
        try:
            color = _choose_color(capture, make_v2(params))
        finally:
            capture.release()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{TAG} automatic pole color check failed: {exc}") from exc
    print(f"{TAG} automatic pole color: {color}", flush=True)
    return [*rest, "--color", color]


def viewer_process(args):
    """The live window, started by LiveView through _ViewerSubprocess. Display only: never fails the flight."""
    import live_view
    try:
        if args and args[0] == "v2":
            params = dict(kv.split("=", 1) for kv in args[1:])
            install("v2", params, scope="viewer")
    except Exception as exc:
        print(f"{TAG} live window: masker v2 unavailable ({exc}); tinting with v1", file=sys.stderr)
    live_view.serve(sys.stdin.buffer)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--viewer-process"]:
        return viewer_process(argv[1:])
    name, rest = split_argv(argv)
    if "--help" in rest or "-h" in rest:
        print(f"{TAG} live options: --color auto|red|blue|mixed, --tracker-miss-limit N, --tracker-match-radius M, --filter")
        import player
        return player.main(rest)
    filter_parser = argparse.ArgumentParser(prog="sim_training.live_v2", add_help=False, allow_abbrev=False)
    filter_parser.add_argument("--filter", action="store_true")
    filter_options, rest = filter_parser.parse_known_args(rest)
    if filter_options.filter and (name != "v2" or rest[:1] != ["live"]):
        filter_parser.error("--filter requires the v2 masker and the live subcommand")
    tracker_expiry, rest = _expiry_args(rest, default_miss_limit=10 if filter_options.filter else None)
    try:
        params = load_params() if name == "v2" else {}
    except (OSError, KeyError, ValueError) as exc:
        raise SystemExit(f"{TAG} cannot load the v2 masker parameters from {TUNE_FILE}: {exc}\n"
                         f"{TAG} fix the file, or fly the original mask with --masker v1") from exc
    rest = _resolve_color(rest, name, params, auto_default=tracker_expiry is not None and name == "v2")
    import player
    patched = install(name, params, tracker_expiry=tracker_expiry, use_filter=filter_options.filter)
    print(banner(name, params), flush=True)
    if filter_options.filter:
        print(f"{TAG} filter: experimental calibrated multi-view pole tracker", flush=True)
    if tracker_expiry is not None:
        print(f"{TAG} tracker expiry: {tracker_expiry['miss_limit']} visible misses, "
              f"{tracker_expiry['match_radius_m']:g} m match radius", flush=True)
    for b in patched:
        print(f"{TAG}   patched {b}")
    return player.main(rest)


if __name__ == "__main__":
    main()
