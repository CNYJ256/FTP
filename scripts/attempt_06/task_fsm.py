"""Feedback gates and timeouts for the light-load experiment."""

import numpy as np


class Task:
    def __init__(self, mode, hold_s, transfer_s, distance_m, loaded, staged_release=False, floor_release=False,
                 settle_placement=False, finish_after_retreat=False, stop_hold_s=1.0):
        self.mode = mode
        self.hold_s = hold_s
        self.transfer_s = transfer_s
        self.distance_m = distance_m
        self.loaded = loaded
        self.staged_release = staged_release
        self.floor_release = floor_release
        self.settle_placement = settle_placement
        self.finish_after_retreat = finish_after_retreat
        self.stop_hold_s = stop_hold_s
        self.payload_quiet_since = None
        self.phase = "approach" if loaded else "hold"
        self.since = 0.0
        self.healthy_since = None
        self.ground_since = None
        self.last_floor_load = -np.inf
        self.loaded_floor_since = None
        self.last_loaded_floor = -np.inf
        self.stable_since = None
        self.last_hand_contact = np.full(2, -np.inf)
        self.events = [{"phase": self.phase, "time_s": 0.0}]
        self.failure = None

    def set_phase(self, phase, time_s):
        self.phase = phase
        self.since = time_s
        self.events.append({"phase": phase, "time_s": time_s})
        print(f"{time_s:6.3f} s {phase}", flush=True)

    def observe(self, row, command_finished, retreat_finished=True):
        now = row["time_s"]
        age = now - self.since
        stable_base = (row["ground_normal_force_xyz_n"][:, 2].min() >= 10
                       and np.linalg.norm(row["base_velocity_xyz_m_s"][:2]) <= 0.075)
        self.stable_since = (self.stable_since if self.stable_since is not None else now) if stable_base else None
        stable_for = 0.0 if self.stable_since is None else now - self.stable_since
        supported = row["filtered_support_n"].min() >= 0.20
        self.last_hand_contact[row["hand_bar_contact"]] = now
        both_hands_engaged = np.max(now - self.last_hand_contact) <= 0.35
        airborne = row["box_bottom_height_m"] >= 0.030 and not row["box_ground_contact"]
        healthy = stable_base and (not self.loaded or (supported and airborne))
        self.healthy_since = (self.healthy_since if self.healthy_since is not None else now) if healthy else None
        if row["box_ground_normal_force_xyz_n"][2] >= 2.0:
            self.last_floor_load = now
        if row["box_ground_normal_force_xyz_n"][2] >= 3.6:
            self.last_loaded_floor = now
        loaded_floor = now - self.last_loaded_floor <= 0.025 and row["box_bottom_height_m"] <= 0.002
        self.loaded_floor_since = (self.loaded_floor_since if self.loaded_floor_since is not None else now) if loaded_floor else None
        load_transferred = self.loaded_floor_since is not None and now - self.loaded_floor_since >= 0.15
        floor_reported = now - self.last_floor_load <= (0.080 if self.staged_release else 1e-9)
        grounded = (floor_reported and row["box_bottom_height_m"] <= 0.002
                    and np.linalg.norm(row["box_velocity_xyz_m_s"]) <= 0.035)
        self.ground_since = (self.ground_since if self.ground_since is not None else now) if grounded else None
        healthy_for = 0.0 if self.healthy_since is None else now - self.healthy_since
        ground_for = 0.0 if self.ground_since is None else now - self.ground_since
        x, y, z, w = row["box_quaternion_xyzw"]
        pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
        quiet_payload = (healthy and abs(pitch) <= np.deg2rad(3)
                         and abs(row["box_angular_velocity_xyz_rad_s"][1]) <= .10)
        self.payload_quiet_since = (self.payload_quiet_since if self.payload_quiet_since is not None else now) if quiet_payload else None
        payload_quiet_for = 0.0 if self.payload_quiet_since is None else now - self.payload_quiet_since
        if row["fell"]:
            self.failure = "fell"
        elif self.phase in {"handover", "balance", "walk", "stop", "place_settle"} and self.loaded and row["box_ground_contact"]:
            self.failure = "box_ground_before_lower"
        elif self.phase == "approach" and now >= 5.10 and both_hands_engaged:
            self.set_phase("lift", now)
        elif self.phase == "lift" and age >= 0.80 and airborne and supported:
            self.set_phase("hold", now)
        elif self.phase == "hold" and age >= self.hold_s and healthy_for >= 0.25:
            self.set_phase("lower" if self.mode == "static" else "handover", now)
        elif self.phase == "handover" and age >= self.transfer_s and healthy_for >= 0.15:
            self.set_phase("balance", now)
        elif self.phase == "balance" and age >= (self.hold_s if not self.distance_m else 0.6) and healthy_for >= 0.15:
            if self.distance_m:
                self.set_phase("walk", now)
            else:
                self.set_phase("lower" if self.loaded else "complete", now)
        elif self.phase == "walk" and command_finished:
            self.set_phase("stop", now)
        elif self.phase == "stop" and age >= self.stop_hold_s and healthy_for >= 0.65:
            self.set_phase("place_settle" if self.settle_placement else "lower", now)
        elif self.phase == "place_settle" and age >= 1.0 and payload_quiet_for >= 0.25:
            self.set_phase("lower", now)
        elif (self.phase == "lower" and (load_transferred if self.floor_release else ground_for >= 0.25)
              and stable_base and (not self.staged_release or stable_for >= 0.20)):
            self.set_phase("open", now)
        elif self.phase == "open" and age >= (1.65 if self.staged_release else 1.25) and not row["hand_bar_contact"].any():
            self.set_phase("withdraw", now)
        elif (self.phase == "withdraw" and age >= 3.75 and ground_for >= 0.25 and retreat_finished
              and (not (self.staged_release or self.finish_after_retreat) or stable_for >= 1.0)):
            self.set_phase("complete", now)
        elif age > {"approach": 6.1, "lift": 2.6, "hold": self.hold_s + 4, "handover": self.transfer_s + 4,
                    "balance": self.hold_s + 4, "walk": 32, "stop": self.stop_hold_s + 4,
                    "place_settle": 8, "lower": 6, "open": 4,
                    "withdraw": 10 if self.staged_release or self.finish_after_retreat else 5}.get(self.phase, np.inf):
            self.failure = f"{self.phase}_timeout"
