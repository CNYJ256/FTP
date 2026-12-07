"""Timed dual-G1 pose targets for the original and adjusted bedroom approaches."""

from bisect import bisect_right
from dataclasses import replace
from math import ceil, dist, radians
from pathlib import Path
import sys

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1]
for attempt in ("attempt_01", "attempt_02"):
    sys.path.insert(0, str(SCRIPTS / attempt))

from dual_motion import END_WALK, FPS, HANDLE_DEPTH, LIFT, ROLES, ROUTE, DualMotion
from motion import DEFAULT_ROUTE, SIDES, blend, ease, offset, read_route


SUFFIX_SHIFT = 6.20
ALIGN_START = 29.0 - SUFFIX_SHIFT
DOOR_START = 35.0 - SUFFIX_SHIFT
LOWER_START = 43.0 - SUFFIX_SHIFT
RELEASE_START = LOWER_START + 1.10
RELEASE_END = RELEASE_START + 0.75
LEAD_RETREAT_START = RELEASE_END + 0.30
FOLLOW_RETREAT_START = LEAD_RETREAT_START + 1.20
RETREAT_END = FOLLOW_RETREAT_START + 1.20
DURATION = 42.0


class Course(DualMotion):
    """Keep the entry unchanged, then join the bedroom route and set down the carton."""

    duration = DURATION

    def __init__(self, box_size, variant="candidate", *, lead_standoff_override=None):
        if variant not in ("baseline", "candidate"):
            raise ValueError(f"Unknown bedroom approach {variant!r}")
        self.variant = variant
        self.lead_standoff_override = lead_standoff_override
        poses, times, _ = read_route(DEFAULT_ROUTE)
        single_route = [(time - SUFFIX_SHIFT, *pose) for time, pose in zip(times, poses) if time > 19.45]
        self.suffix = [(END_WALK, *ROUTE[-1][1:]), *single_route]
        if variant == "candidate":
            # Move the turn into the living room to clear the d02 south jamb before
            # translating the carton laterally to the door centreline.
            self.suffix = [
                (time, 7.07 if time in (32.0 - SUFFIX_SHIFT, DOOR_START) else x, y, yaw)
                for time, x, y, yaw in self.suffix
            ]
        self.suffix_times = [row[0] for row in self.suffix]
        self.phase_markers = (
            (0.0, "approach"), (0.81, "crouch"), (1.76, "grasp"), (1.90, "lift"),
            (3.05, "entry"), (7.65, "entry_turn"), (END_WALK, "living_carry"),
            (ALIGN_START, "bedroom_align"), (DOOR_START, "bedroom_door"),
            (40.66464178848265 - SUFFIX_SHIFT, "target_align"), (LOWER_START, "lower"),
            (RELEASE_START, "release"), (LEAD_RETREAT_START, "lead_retreat"),
            (FOLLOW_RETREAT_START, "follow_retreat"), (RETREAT_END, "complete"),
        )
        self.phase_times = [time for time, _ in self.phase_markers]
        super().__init__(box_size)
        self.events = tuple(sorted({
            *self.phase_times, *self.suffix_times, *(row[0] for row in ROUTE),
            1.86, 2.95, RELEASE_END, self.duration,
            *(time for role in self.steps.values() for side in role.values() for step in side for time in step[:2]),
        }))
        self.parameters = {
            "variant": variant,
            "coordinate_system": "USD world, +Z up, metres and degrees, right-handed",
            "duration_s": self.duration,
            "entry_waypoints_s_xy_yaw": ROUTE,
            "entry_reused_until_s": END_WALK,
            "suffix_waypoints_s_xy_yaw": self.suffix,
            "suffix_interpolation": "smoothstep along each preserved straight pose segment",
            "phase_starts_s": {phase: time for time, phase in self.phase_markers},
            "four_hand_hold_s": (1.86, RELEASE_START),
            "nominal_standoff_m": box_size[0] / 2 + 0.29,
            "local_lead_standoff_m": lead_standoff_override,
            "local_lead_standoff_transition_s": ((ALIGN_START, DOOR_START),
                                                  (DOOR_START + 3.5, DOOR_START + 4.5))
            if lead_standoff_override is not None else None,
            "carry_bottom_m": LIFT,
            "retreat_distances_m": {"Lead": 0.42, "Follow": 0.32},
        }

    def phase(self, seconds):
        return self.phase_markers[max(0, bisect_right(self.phase_times, seconds) - 1)][1]

    def grasp_active(self, seconds, role):
        return (1.76 if role == "Lead" else 1.86) <= seconds <= RELEASE_START

    def handle_contact(self, seconds, role):
        start = 1.55 if role == "Lead" else 1.65
        return start <= seconds <= RELEASE_END

    def support_at(self, seconds, role):
        return {side: not any(start < seconds < end for start, end, _ in steps)
                for side, steps in self.steps[role].items()}

    def carton(self, seconds):
        if seconds <= END_WALK:
            return super().carton(seconds)
        i = min(bisect_right(self.suffix_times, seconds) - 1, len(self.suffix) - 2)
        a, b = self.suffix[i:i + 2]
        amount = ease(seconds, a[0], b[0])
        x, y, yaw = (blend(p, q, amount) for p, q in zip(a[1:], b[1:]))
        bottom = LIFT * (1 - ease(seconds, LOWER_START, RELEASE_START))
        return (x, y, self.box_size[2] / 2 + bottom), yaw

    def _stance(self, seconds, role):
        if seconds <= END_WALK:
            return super()._stance(seconds, role)
        center, yaw = self.carton(seconds)
        sign = ROLES[role]
        standoff = self.box_size[0] / 2 + 0.29
        if sign < 0 and self.lead_standoff_override is not None:
            bedroom_approach = ease(seconds, ALIGN_START, DOOR_START) - ease(seconds, DOOR_START + 3.5, DOOR_START + 4.5)
            standoff = blend(standoff, self.lead_standoff_override, bedroom_approach)
        start = LEAD_RETREAT_START if sign < 0 else FOLLOW_RETREAT_START
        standoff += (0.42 if sign < 0 else 0.32) * ease(seconds, start, start + 1.20)
        crouch = ease(seconds, LOWER_START, RELEASE_START) - ease(seconds, RELEASE_START, LEAD_RETREAT_START)
        root = offset((*center[:2], 0.747), yaw, (sign * standoff, 0, -0.065 * crouch))
        return root, yaw + (180 if sign > 0 else 0), crouch

    def _plan_steps(self, role):
        steps = super()._plan_steps(role)
        # Both entry feet have already reached their stance targets at END_WALK.
        # Plan the next swing from those very same supports.
        sides = tuple(SIDES) if role == "Follow" else tuple(reversed(SIDES))
        retreat_start = LEAD_RETREAT_START if role == "Lead" else FOLLOW_RETREAT_START
        windows = ((END_WALK, LOWER_START), (retreat_start, retreat_start + 1.20))
        for start, end in windows:
            times = np.linspace(start, end, ceil((end - start) * 60) + 1)
            stances = [self._stance(t, role) for t in times]
            travel = np.cumsum([0.0] + [
                dist(a[0][:2], b[0][:2]) + 0.16 * abs(radians(a[1] - b[1]))
                for a, b in zip(stances, stances[1:])
            ])
            count = max(2, ceil(travel[-1] / 0.16))
            bounds = np.interp(np.linspace(0.0, travel[-1], count + 1), travel, times)
            for i, (swing_start, interval_end) in enumerate(zip(bounds, bounds[1:])):
                side = sides[i % 2]
                next_contact = end if i + 2 >= count else blend(interval_end, bounds[i + 2], 0.40)
                steps[side].append((swing_start, blend(swing_start, interval_end, 0.95),
                                    self._foot_at(next_contact, role, side)))
        return steps

    def sample(self, seconds, role):
        sample = super().sample(seconds, role)
        if seconds <= RELEASE_START:
            return sample
        return replace(sample, grip_weight=1 - ease(seconds, RELEASE_START, RELEASE_END))
