"""Hold the pointer target steady through gaze jitter during a fixation."""

from collections import deque

import numpy as np


class FixationFilter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.samples = deque()
        self.anchor = None
        self.departed_at = None
        self.direction = None
        self.last_sample = None

    def update(self, point, now, precision=False):
        if self.last_sample is not None and now - self.last_sample > 0.5:
            self.reset()
        self.last_sample = now
        self.samples.append((now, point.copy()))
        while now - self.samples[0][0] > 0.16:
            self.samples.popleft()
        if len(self.samples) < 3:
            return self.anchor

        center = np.median([sample for _, sample in self.samples], axis=0)
        if self.anchor is None:
            self.anchor = center
            return self.anchor

        delta = center - self.anchor
        distance = np.linalg.norm(delta)
        if distance < (0.019 if precision else 0.033):
            self.departed_at = None
            self.direction = None
            return self.anchor

        direction = delta / distance
        if self.direction is None or np.dot(direction, self.direction) < 0.75:
            self.direction = direction
            self.departed_at = now
        elif now - self.departed_at >= (0.06 if distance >= 0.085 else 0.16):
            self.anchor = center
            self.departed_at = None
            self.direction = None
        return self.anchor
