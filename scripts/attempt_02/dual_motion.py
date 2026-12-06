"""Blocking and foot placement for a low carry through the apartment entrance."""

from math import ceil, dist, radians, sin, pi

import numpy as np
from scipy.interpolate import PchipInterpolator

from motion import GRIP_HALF_SPAN, GRIP_HEIGHT, SIDES, Sample, blend, ease, offset, progress


FPS = 24
DURATION = 14
FRAME_COUNT = FPS * DURATION
SHOT_CUT = 3.25
START_WALK = 3.05
END_WALK = 13.25
LIFT = 0.075
HANDLE_DEPTH = 0.036
ROLES = {"Lead": -1, "Follow": 1}

# USD world x/y and yaw. The front of the carton follows the first G1 into the turn.
ROUTE = (
    (START_WALK, 8.15, -9.6857, 0.0),
    (5.65, 7.19, -9.6857, 0.0),
    (7.65, 6.43, -9.6857, 0.0),
    (8.55, 6.38, -9.59, -12.0),
    (9.55, 6.30, -9.435, -32.0),
    (10.50, 6.23, -9.28, -53.0),
    (11.55, 6.12, -9.15, -76.0),
    (12.30, 6.10, -9.06, -90.0),
    (END_WALK, 6.12, -8.88, -90.0),
)


class DualMotion:
    def __init__(self, box_size):
        self.box_size = box_size
        times, *poses = zip(*ROUTE)
        self.route = PchipInterpolator(times, np.array(poses).T)
        self.steps = {role: self._plan_steps(role) for role in ROLES}

    def carton(self, seconds):
        # Ease the first and last half-second into a stop, preserving the spatial path.
        start = progress(seconds, START_WALK, START_WALK + 0.5)
        end = progress(seconds, END_WALK - 0.5, END_WALK)
        time = min(END_WALK, max(START_WALK, seconds))
        time -= 0.5 * start * (1 - start) ** 2
        time += 0.5 * end**2 * (1 - end)
        x, y, yaw = self.route(time)
        bottom = LIFT * ease(seconds, 1.90, 2.95)
        return (float(x), float(y), self.box_size[2] / 2 + bottom), float(yaw)

    def _stance(self, seconds, role):
        center, yaw = self.carton(seconds)
        sign = ROLES[role]
        approach_start = 0.10 if sign < 0 else 0.25
        approach_end = approach_start + 0.90
        standoff = self.box_size[0] / 2 + 0.29 + 0.16 * (1 - ease(seconds, approach_start, approach_end))
        crouch = ease(seconds, 0.81, 1.77) - ease(seconds, 1.90, 2.95)
        root = offset((*center[:2], 0.747), yaw, (sign * standoff, 0, -0.065 * crouch))
        return root, yaw + (180 if sign > 0 else 0), crouch

    def _foot_at(self, seconds, role, side):
        root, yaw, _ = self._stance(seconds, role)
        return offset((*root[:2], 0.039), yaw, (-0.013, SIDES[side] * 0.117, 0))

    def _plan_steps(self, role):
        steps = {side: [] for side in SIDES}
        delay = 0.15 if role == "Follow" else 0.0
        sides = tuple(SIDES) if role == "Follow" else tuple(reversed(SIDES))
        approach_start = 0.10 + delay
        approach_end = approach_start + 0.90
        for index, side in enumerate(sides):
            start = approach_start + index * 0.42
            steps[side].append((start, start + 0.41, self._foot_at(approach_end, role, side)))

        times = np.linspace(START_WALK, END_WALK, 613)
        stances = [self._stance(time, role) for time in times]
        travel = np.cumsum([0.0] + [
            dist(a[0][:2], b[0][:2]) + 0.16 * abs(radians(a[1] - b[1]))
            for a, b in zip(stances, stances[1:])
        ])
        count = ceil(travel[-1] / 0.174)
        bounds = np.interp(np.linspace(0, travel[-1], count + 1), travel, times)
        for index, (start, end) in enumerate(zip(bounds, bounds[1:])):
            side = sides[index % 2]
            target = END_WALK if index + 2 >= count else blend(end, bounds[index + 2], 0.40)
            steps[side].append((start, blend(start, end, 0.95), self._foot_at(target, role, side)))
        return steps

    def _feet_at(self, seconds, role):
        feet = {}
        for side, steps in self.steps[role].items():
            support = self._foot_at(0, role, side)
            for start, end, next_support in steps:
                if seconds < start:
                    break
                if seconds <= end:
                    amount = ease(seconds, start, end)
                    x, y, z = (blend(a, b, amount) for a, b in zip(support, next_support))
                    u = progress(seconds, start, end)
                    support = x, y, z + 0.040 * sin(pi * u) ** 2
                    break
                support = next_support
            feet[side] = support
        return feet

    def sample(self, seconds, role):
        center, yaw = self.carton(seconds)
        root, robot_yaw, crouch = self._stance(seconds, role)
        length, _, height = self.box_size
        sign = ROLES[role]
        grips = {
            side: np.asarray(offset(center, yaw, (sign * (length / 2 + HANDLE_DEPTH),
                                                  -sign * hand * GRIP_HALF_SPAN, GRIP_HEIGHT - height / 2)))
            for side, hand in SIDES.items()
        }
        reach_delay = 0.10 if sign > 0 else 0
        return Sample(seconds, center, yaw, root, robot_yaw, grips,
                      ease(seconds, 0.83 + reach_delay, 1.76 + reach_delay),
                      0.16 * crouch, self._feet_at(seconds, role))
