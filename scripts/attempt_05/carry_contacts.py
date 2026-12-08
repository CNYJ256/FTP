"""Read PhysX shape-pair reports without introducing virtual grasp constraints."""

import re
from functools import lru_cache

import numpy as np


HAND_LINK = re.compile(r"(left|right)_hand_(palm|index|middle|thumb)(?:_[0-9]+)?_link")
SIDES = ("left", "right")
FINGERS = ("index", "middle")
GROUND = "/World/Ground"
ROBOT = "/World/Robot/G1"
PAYLOAD = "/World/Payload"
MIN_IMPULSE_NS = 1e-9
SURFACE_MARGIN_M = 0.002
FACE_NORMAL_MIN_COMPONENT = 0.5


def hand_link(actor, collider):
    # The palm can be welded into the wrist actor while retaining its collider path.
    for path in (collider, actor):
        for name in path.split("/"):
            match = HAND_LINK.fullmatch(name)
            if match:
                return match.groups()
    return None


class ContactRecorder:
    def __init__(self, dt, parts, allowed_parts, thumb_guard):
        from pxr import PhysicsSchemaTools

        self.dt = dt
        self.bars = {
            f"{PAYLOAD}/{part['name']}": (side, np.asarray(part["center_xyz_m"]),
                                         np.asarray(part["size_xyz_m"]) / 2)
            for side in SIDES for part in parts if part["name"] == f"{side}_bar"
        }
        self.rows = []
        self.allowed_parts = allowed_parts
        self.thumb_guard = thumb_guard
        self.force_sign = None
        self.decode = lru_cache(None)(lambda encoded: str(PhysicsSchemaTools.intToSdfPath(encoded)))

    def read(self, simulation, step, payload_xyz, world_to_payload, foot_normal_force):
        headers, normal_contacts, friction_anchors = simulation.get_full_contact_report()
        hands_normal = np.zeros((2, 3))
        hands_friction = np.zeros((2, 3))
        hand_contact = np.zeros(2, dtype=bool)
        finger_normals = [[[] for finger in FINGERS] for side in SIDES]
        guard_normals = [[], []]
        foot_report = np.zeros((2, 3))
        box_ground_force = np.zeros(3)
        box_ground = unexpected_box = unexpected_ground = False
        for header in headers:
            actor0, actor1 = self.decode(header.actor0), self.decode(header.actor1)
            collider0, collider1 = self.decode(header.collider0), self.decode(header.collider1)
            paths = (actor0, actor1, collider0, collider1)
            payload_slot = 0 if actor0 == PAYLOAD else 1 if actor1 == PAYLOAD else None
            ground_slot = 0 if GROUND in (actor0, collider0) else 1 if GROUND in (actor1, collider1) else None
            ground_actor = paths[1 - ground_slot] if ground_slot is not None else ""
            ground_hand = hand_link(ground_actor, paths[3 - ground_slot]) if ground_slot is not None else None
            foot_side = next((i for i, side in enumerate(SIDES)
                              if ground_actor == f"{ROBOT}/{side}_ankle_roll_link"), None)
            if payload_slot is not None:
                box_collider = paths[2 + payload_slot]
                partner = hand_link(paths[1 - payload_slot], paths[3 - payload_slot])
                bar = self.bars.get(box_collider)
                own_bar = bool(partner and bar and partner[0] == bar[0])
            else:
                own_bar = False
            for index in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data):
                sample = normal_contacts[index]
                point = np.asarray(tuple(sample.position))
                normal = np.asarray(tuple(sample.normal))
                # The full report uses a world vector, unlike the tensor per-point scalar.
                impulse = np.asarray(tuple(sample.impulse))
                self.rows.append((step, *paths, "normal", point, impulse, normal, float(sample.separation)))
                if np.linalg.norm(impulse) <= MIN_IMPULSE_NS:
                    continue
                if foot_side is not None:
                    foot_report[foot_side] += (-1 if ground_slot == 0 else 1) * impulse / self.dt
                if ground_actor.startswith(ROBOT + "/") and foot_side is None:
                    unexpected_ground |= ground_hand is None
                if payload_slot is None:
                    continue
                force = (1 if payload_slot == 0 else -1) * impulse / self.dt
                if ground_slot is not None:
                    box_ground = True
                    box_ground_force += force
                    continue
                unexpected_box |= not own_bar or partner[1] not in self.allowed_parts
                if not own_bar:
                    continue
                side, center, half_size = bar
                i = SIDES.index(side)
                hand_contact[i] = True
                hands_normal[i] += force
                local_point = world_to_payload.apply(point - payload_xyz) - center
                local_force_normal = world_to_payload.apply(force / np.linalg.norm(force))
                # Resolve true underside loads separately from vertical friction.
                on_underside = local_point[2] <= -half_size[2] + SURFACE_MARGIN_M
                if partner[1] in FINGERS and on_underside:
                    finger_normals[i][FINGERS.index(partner[1])].append((local_force_normal[2], force[2]))
                if partner[1] == "thumb":
                    axis, direction = self.thumb_guard
                    on_guard = direction * local_point[axis] >= half_size[axis] - SURFACE_MARGIN_M
                    if on_guard:
                        guard_normals[i].append(-direction * local_force_normal[axis])
            for index in range(header.friction_anchors_offset,
                               header.friction_anchors_offset + header.num_friction_anchors_data):
                anchor = friction_anchors[index]
                point = np.asarray(tuple(anchor.position))
                impulse = np.asarray(tuple(anchor.impulse))
                self.rows.append((step, *paths, "friction", point, impulse, np.zeros(3), 0.0))
                if own_bar:
                    i = SIDES.index(bar[0])
                    hands_friction[i] += (1 if payload_slot == 0 else -1) * impulse / self.dt

        if self.force_sign is None and np.linalg.norm(foot_normal_force) > 1.0:
            dot = np.sum(foot_normal_force * foot_report)
            if abs(dot) < 1.0:
                raise RuntimeError("PhysX full contact report could not be oriented using the loaded feet")
            self.force_sign = 1 if dot > 0 else -1
        sign = self.force_sign or 1
        return {
            "hand_bar_contact": hand_contact,
            "hand_bar_force_xyz_n": sign * (hands_normal + hands_friction),
            "hand_bar_normal_force_xyz_n": sign * hands_normal,
            "hand_bar_friction_force_xyz_n": sign * hands_friction,
            "finger_support_force_z_n": np.array([
                [sum(max(0, sign * force_z) for normal_z, force_z in samples
                     if sign * normal_z >= FACE_NORMAL_MIN_COMPONENT) for samples in side]
                for side in finger_normals
            ], dtype=float),
            "thumb_guard_contact": np.array([
                any(sign * value >= FACE_NORMAL_MIN_COMPONENT for value in normals) for normals in guard_normals
            ]),
            "box_ground_contact": box_ground,
            "box_ground_normal_force_xyz_n": sign * box_ground_force,
            "unexpected_box_contact": unexpected_box,
            "unexpected_robot_ground_contact": unexpected_ground,
            "feet_report_normal_force_xyz_n": sign * foot_report,
        }

    def archive(self):
        sign = self.force_sign or 1
        columns = list(zip(*self.rows)) if self.rows else [()] * 10
        step, actor0, actor1, collider0, collider1, kind, points, impulses, normals, separation = columns
        oriented_impulse = sign * np.asarray(impulses, dtype=float).reshape(-1, 3)
        return {
            "step": np.asarray(step, dtype=int),
            "actor0_path": np.asarray(actor0, dtype=str),
            "actor1_path": np.asarray(actor1, dtype=str),
            "collider0_path": np.asarray(collider0, dtype=str),
            "collider1_path": np.asarray(collider1, dtype=str),
            "kind": np.asarray(kind, dtype=str),
            "point_xyz_m": np.asarray(points, dtype=float).reshape(-1, 3),
            "impulse_on_actor0_xyz_ns": oriented_impulse,
            "force_on_actor0_xyz_n": oriented_impulse / self.dt,
            "normal_on_actor0_xyz": sign * np.asarray(normals, dtype=float).reshape(-1, 3),
            "separation_m": np.asarray(separation, dtype=float),
        }
