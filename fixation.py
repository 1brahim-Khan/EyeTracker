"""Filter short gaze spikes without an all-or-nothing fixation release."""

from collections import deque
import math

import numpy as np


class FixationFilter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.samples = deque()
        self.anchor = None
        self.last_sample = None

    def update(self, point, now, precision=False):
        dt = 1 / 30 if self.last_sample is None else now - self.last_sample
        if dt > 0.5:
            self.reset()
            dt = 1 / 30
        self.last_sample = now
        self.samples.append((now, point.copy()))

        # Retain three frames at low camera rates so one spike cannot steer the pointer.
        while len(self.samples) > 3 and now - self.samples[0][0] > 0.12:
            self.samples.popleft()
        if len(self.samples) < 3:
            return self.anchor

        positions = np.asarray([sample for _, sample in self.samples])
        center = np.median(positions, axis=0)
        spread = float(np.median(np.linalg.norm(positions - center, axis=1)))
        if self.anchor is None:
            if spread <= .045:
                self.anchor = center
            return self.anchor

        delta = center - self.anchor
        distance = float(np.linalg.norm(delta))
        floor = .008 if precision else .011
        dead_zone = floor + min(.009, spread * .35)
        if distance > dead_zone:
            # Apply only the movement beyond the dead zone, with no step at its boundary.
            tau = .085 if precision else .10
            response = -math.expm1(-min(dt, .08) / tau)
            if spread > .045:
                response *= .35
            self.anchor += delta * (response * (1 - dead_zone / distance))
        return self.anchor
