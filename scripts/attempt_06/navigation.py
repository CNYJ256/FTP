"""World-frame pose feedback for the frozen 50 Hz NVIDIA gait policy."""

import math

import numpy as np


REVISION = 2
WALK_THRESHOLD = 0.05
SETTINGS = {
    "position_gain_per_s": 0.95,
    "cross_track_gain_per_s": 1.6,
    "heading_gain_per_s": 2.4,
    "walk_heading_bias_rad_s": 0.025,
    "linear_acceleration_mps2": 0.45,
    "angular_acceleration_rad_s2": 0.75,
    "prediction_s": 0.15,
    "position_capture_m": 0.041,
    "heading_capture_rad": math.radians(3.0),
    "capture_time_s": 0.06,
    "walk_floor": 0.055,
    "walk_boundary_hold_s": 0.10,
    "yaw_limit_rad_s": 0.30,
}


def wrap_angle(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def yaw_from_xyzw(quaternion):
    x, y, z, w = quaternion
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def limit_norm(vector, maximum):
    norm = np.linalg.norm(vector)
    return vector * (maximum / norm) if norm > maximum else vector


class Navigator:
    """Step once per policy tick using measured world pose and velocity.

    Updates use a stopping prediction and latch capture after consecutive ticks.
    The command norm remains above WBC's mode boundary during pursuit after the
    initial ramp and crosses it once more during the terminal ramp.
    """

    def __init__(self, start_xy, goal_xy, goal_yaw_rad, translation_speed_mps=0.20,
                 *, turn_only=False, dt=0.02):
        self.start_xy = np.asarray(start_xy, dtype=float).copy()
        self.goal_xy = np.asarray(goal_xy, dtype=float).copy()
        self.goal_yaw = float(goal_yaw_rad)
        self.speed = translation_speed_mps
        self.turn_only = turn_only
        self.dt = dt
        delta = self.goal_xy - self.start_xy
        self.axis = delta / np.linalg.norm(delta) if np.any(delta) else np.zeros(2)
        self.command = np.zeros(3)
        self.active = False
        self.braking = False
        self.finished = False
        self.captured_for = 0.0
        self.near_walk_boundary_s = 0.0

    def update(self, base_xy, yaw_rad, world_velocity_xy, world_yaw_rate):
        cfg = SETTINGS
        predict = cfg["prediction_s"]
        error = self.goal_xy - np.asarray(base_xy)
        yaw_error = wrap_angle(self.goal_yaw - yaw_rad)
        predicted_position_error = error - predict * np.asarray(world_velocity_xy)
        predicted_yaw_error = wrap_angle(yaw_error - predict * world_yaw_rate)
        captured = (abs(predicted_yaw_error) <= cfg["heading_capture_rad"]
                    and (self.turn_only or np.linalg.norm(predicted_position_error) <= cfg["position_capture_m"]))
        self.captured_for = self.captured_for + self.dt if captured else 0.0
        self.braking |= self.captured_for >= cfg["capture_time_s"]

        desired = np.zeros(3)
        if not self.braking:
            if not self.turn_only:
                along = self.axis * (self.axis @ predicted_position_error)
                cross = predicted_position_error - along
                velocity = (cfg["position_gain_per_s"] * along + cfg["cross_track_gain_per_s"] * cross)
                c, s = math.cos(yaw_rad), math.sin(yaw_rad)
                desired[:2] = limit_norm(np.array(((c, s), (-s, c))) @ velocity, self.speed)
            yaw_bias = cfg["walk_heading_bias_rad_s"] if not self.turn_only else 0.0
            desired[2] = np.clip(cfg["heading_gain_per_s"] * predicted_yaw_error + yaw_bias,
                                 -cfg["yaw_limit_rad_s"], cfg["yaw_limit_rad_s"])
            norm = np.linalg.norm(desired)
            if 0 < norm < cfg["walk_floor"]:
                desired *= cfg["walk_floor"] / norm

        step = desired - self.command
        linear_limit = cfg["linear_acceleration_mps2"] * self.dt
        angular_limit = cfg["angular_acceleration_rad_s2"] * self.dt
        candidate = self.command + np.r_[limit_norm(step[:2], linear_limit),
                                        np.clip(step[2], -angular_limit, angular_limit)]
        if self.active and not self.braking and np.linalg.norm(candidate) <= WALK_THRESHOLD:
            self.near_walk_boundary_s += self.dt
            if self.near_walk_boundary_s <= cfg["walk_boundary_hold_s"]:
                candidate = self.command.copy()
            else:
                # Continue correcting after the brief dwell. Move one component
                # first when that can preserve Walk within both rate limits.
                alternatives = (np.r_[candidate[:2], self.command[2]], np.r_[self.command[:2], candidate[2]])
                walk_steps = [option for option in alternatives if np.linalg.norm(option) > WALK_THRESHOLD
                              and np.any(option != self.command)]
                if walk_steps:
                    candidate = min(walk_steps, key=lambda option: np.linalg.norm(desired - option))
        else:
            self.near_walk_boundary_s = 0.0
        self.command = candidate
        self.active |= np.linalg.norm(candidate) > WALK_THRESHOLD
        self.finished = self.braking and not np.any(candidate)
        return candidate.copy()
