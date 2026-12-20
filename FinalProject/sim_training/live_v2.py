"""Fly `player.py` unchanged, with pole masker v2 swapped in for the live pole mask.

    .venv/Scripts/python.exe -m sim_training.live_v2 live --model rule --cbf 0.10 --color blue --group 6 --camera 0
    .venv/Scripts/python.exe -m sim_training.live_v2 --masker v1 live ...     # the original mask, nothing patched

Everything after the optional `--masker v1|v2` goes to player.main() exactly as typed.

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
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import augmentation.augment as augment  # noqa: E402

V1 = augment.pole_mask_hsv              # the original, captured before anything is patched
from sim_training.scene import masker   # noqa: E402  (binds masker.pole_mask_hsv = V1 for its seeds)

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


def install(name="v2", params=None, scope="flight"):
    """Switch the live pole mask to `name`. Returns the patched bindings, as text.

    scope "flight": the policy stack, the live window (in-process tint and its process) and masker.json in
    flight logs. "viewer": only the window's tint (used inside the window process). 'v1' leaves the mask alone."""
    uninstall()
    patched = []
    if name not in ("v1", "v2"):
        raise ValueError(f"unknown masker {name!r} (v1 or v2)")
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
        patched += _record_masker_in_flight_logs()
    return patched


def _record_masker_in_flight_logs():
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
    try:
        params = load_params() if name == "v2" else {}
    except (OSError, KeyError, ValueError) as exc:
        raise SystemExit(f"{TAG} cannot load the v2 masker parameters from {TUNE_FILE}: {exc}\n"
                         f"{TAG} fix the file, or fly the original mask with --masker v1") from exc
    import player
    patched = install(name, params)
    print(banner(name, params), flush=True)
    for b in patched:
        print(f"{TAG}   patched {b}")
    return player.main(rest)


if __name__ == "__main__":
    main()
