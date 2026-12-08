"""Five-point calibration of the model's usable range on the primary display."""

import json
import os
from pathlib import Path

import numpy as np

TARGETS = ((.5, .5), (.035, .045), (.965, .045), (.965, .955), (.035, .955))
DEFAULT_RANGE = ((.25, .50, .75), (.30, .50, .81))


def fit_range(points):
    center, upper_left, upper_right, lower_right, lower_left = np.asarray(points)
    axes = np.array([
        [max(upper_left[0], lower_left[0]), center[0], min(upper_right[0], lower_right[0])],
        [max(upper_left[1], upper_right[1]), center[1], min(lower_right[1], lower_left[1])],
    ])
    if not np.isfinite(axes).all() or np.any(np.diff(axes, axis=1) < .035):
        return None
    # Leave some room for normal variation between a calibration and live gaze.
    axes[:, 0] += .14 * (axes[:, 1] - axes[:, 0])
    axes[:, 2] -= .14 * (axes[:, 2] - axes[:, 1])
    return axes.tolist()


def calibration_path(camera):
    folder = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "EyeTracker"
    return folder / f"gaze-range-camera-{camera}.json"


def load_range(camera):
    try:
        bounds = np.asarray(json.loads(calibration_path(camera).read_text(encoding="utf-8")), dtype=float)
        if bounds.shape == (2, 3) and np.isfinite(bounds).all() and np.all(np.diff(bounds, axis=1) >= .025):
            return bounds.tolist()
    except (OSError, TypeError, ValueError):
        pass
    return DEFAULT_RANGE


def save_range(camera, bounds):
    path = calibration_path(camera)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(bounds), encoding="utf-8")
    temporary.replace(path)


class RangeCalibration:
    def __init__(self, now):
        self.points = []
        self.samples = []
        self.started = now

    def observe(self, point, now):
        elapsed = now - self.started
        if point is not None and elapsed >= .65:
            self.samples.append(point.copy())
        if elapsed >= 1.5 and len(self.samples) >= 8:
            self.points.append(np.median(self.samples, axis=0))
            self.samples.clear()
            self.started = now
            return "done" if len(self.points) == len(TARGETS) else "running"
        return "failed" if elapsed >= 5 else "running"
