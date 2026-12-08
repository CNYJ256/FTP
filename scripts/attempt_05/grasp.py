"""Construct and sweep a single G1 rod-grasp reference using the authored colliders."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import fcl
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom


SCRIPTS = Path(__file__).resolve().parents[1]
ROOT = SCRIPTS.parent
sys.path.extend(str(SCRIPTS / f"attempt_0{i}") for i in (4, 3, 1))

from collision import PHYSICS, PairIndices, PosedParts, physical_parts
from g1_pose import G1Pose, chain_poses, to_usd
from geometry import Shape, _pair_distance
from replay import apply_robot_pose
from standing import G1, standing_target


SIDES = ("left", "right")
DATA = ROOT / "data/attempt_05"
BAR_SIZE = np.array((0.011, 0.124, 0.019))
BAR_HEIGHT = 0.860
HALF_SPAN = 0.172
LIFT = 0.050
BAR_X = 0.360
GEOMETRY_TOLERANCE = 0.0001
WRIST_TOLERANCE_M = 0.001
WRIST_TOLERANCE_DEG = 0.5
WRAP_SUPPORT = ("index_0", "index_1", "middle_0", "middle_1")
WRAP_ALLOWED = (*WRAP_SUPPORT, "thumb_2")
PINCH_ALLOWED = ("index_1", "thumb_2")
PAD_GAP_M = 0.003
PAD_EMBED_M = 0.001
WITNESS = fcl.DistanceRequest(enable_nearest_points=True, gjk_solver_type=fcl.GJKSolverType.GST_LIBCCD)
CONTACT = fcl.CollisionRequest(num_max_contacts=1, enable_contact=True)


def values(angles, chain):
    return [angles[joint.name] for joint in chain]


def distance(first, second, fallbacks):
    gap_by_axis = np.maximum(0, np.maximum(first.lower - second.upper, second.lower - first.upper))
    return _pair_distance(first, second, np.linalg.norm(gap_by_axis), fallbacks)


def hand_part_name(part):
    return part.owner.GetName().split("_hand_", 1)[1].removesuffix("_link")


class Hand:
    def __init__(self, robot, side, physical):
        self.side = side
        self.arm = robot.arms[side]
        self.hand_offset = robot.hands[side][1]
        cache = UsdGeom.XformCache()
        asset_root = robot.asset_path
        hand_root = robot.stage.GetPrimAtPath(asset_root.AppendChild(f"{side}_hand"))
        palm = robot.stage.GetPrimAtPath(hand_root.GetPath().AppendChild(f"{side}_hand_palm_link"))
        self.palm_offset = np.asarray(cache.GetLocalToWorldTransform(palm)
                                      * cache.GetLocalToWorldTransform(hand_root).GetInverse()).T
        self.chains = [item[0] for item in robot.fingers[side]]
        self.joints = sum(self.chains, [])
        self.parts = {hand_part_name(p): p for p in physical if p.shape.hand == ("G1", side)}

    def posed(self, angles, wrist_rotation, wrist_center):
        wrist = np.eye(4)
        wrist[:3, :3] = wrist_rotation
        wrist[:3, 3] = wrist_center
        hand = wrist @ self.hand_offset
        body_poses = {f"{self.side}_hand_palm_link": hand @ self.palm_offset}
        for chain in self.chains:
            for joint, body_pose in zip(chain, chain_poses(hand, chain, values(angles, chain))):
                body_poses[joint.child.rsplit("/", 1)[-1]] = body_pose
        result = {}
        for name, part in self.parts.items():
            collider = body_poses[part.owner.GetName()] @ part.local.T
            result[name] = part.shape.pose(collider[:3, :3] / part.scale, collider[:3, 3])
        return result


def make_robot():
    stage = Usd.Stage.CreateInMemory()
    robot = G1Pose(stage, G1)
    parts, adjacent, explicit = physical_parts("G1", robot, PHYSICS)
    return robot, parts, adjacent | explicit


def box_parts(geometry):
    new = geometry == "new"
    # All coordinates are relative to the midpoint between the rods at ground level.
    # The anchored rod and near strap faces are 100 and 28 mm apart.
    back_clearance = 0.100 if new else 0.028
    strap_center_x = BAR_SIZE[0] / 2 + back_clearance + 0.0025
    front_x = strap_center_x + 0.0025

    def part(name, x, y, z, dimensions):
        return {"name": name, "center_xyz_m": [x, y, z], "size_xyz_m": list(dimensions)}

    parts = [
        part("base", 0.050, 0, 0.015, (0.270, 0.500, 0.030)),
        part("box_face", front_x + 0.035, 0, 0.445, (0.070, 0.500, 0.890)),
    ]
    for side, y in zip(SIDES, (HALF_SPAN, -HALF_SPAN)):
        parts.append(part(f"{side}_bar", 0., y, BAR_HEIGHT, BAR_SIZE))
        parts.append(part(f"{side}_strap", strap_center_x, y, 0.445, (0.005, 0.043, 0.890)))
        # The old geometry follows experiment 3 at anchors ±59 mm from the rod center.
        depth = BAR_SIZE[0] / 2 + back_clearance + 0.0025
        for suffix, delta_y in (("a", -0.059), ("b", 0.059)):
            parts.append(part(f"{side}_anchor_{suffix}", depth / 2, y + delta_y, BAR_HEIGHT,
                              (depth, 0.013, 0.019)))
    return parts


def arm_ik(torso, arm, seed, desired_xyz, desired_rotation, shoulder_roll=None):
    lower, upper = np.asarray([joint.limits for joint in arm]).T

    def residual(angles):
        wrist = chain_poses(torso, arm, angles)[-1]
        error = np.concatenate((
            wrist[:3, 3] - desired_xyz,
            0.12 * Rotation.from_matrix(desired_rotation.T @ wrist[:3, :3]).as_rotvec(),
            0.0007 * (angles - seed),
        ))
        if shoulder_roll is not None:
            error = np.r_[error, 0.25 * (angles[1] - shoulder_roll)]
        return error

    fit = least_squares(residual, np.clip(seed, lower + 1e-9, upper - 1e-9),
                        bounds=(lower, upper), max_nfev=90, ftol=1e-7)
    error = residual(fit.x)
    return fit.x, np.linalg.norm(error[:3]), np.rad2deg(np.linalg.norm(error[3:6]) / 0.12)


def named_fingers(hand, radians):
    return dict(zip((j.name for j in hand.joints), map(float, radians), strict=True))


def wrap_target(hand, profile):
    sign = 1 if hand.side == "left" else -1
    rotation = Rotation.from_euler("x", -sign * 90, degrees=True).as_matrix()
    offset = np.array((-0.16050346, 0, -0.03639683))
    # Equal index and middle curl produces two lower-face witnesses. Thumb
    # opposition reaches the front (-X) face. Its abduction axis is not mirrored.
    closed = named_fingers(hand, (-sign * 0.41826144, -sign * 0.13251874,
                                 -sign * 0.41826144, -sign * 0.13251874,
                                 -0.06042141, sign * 0.98053094, sign * 0.63110825))
    if profile != "simultaneous_thumb":
        # A free-base trial measured +2–4 mm wrist X, −1.5–2.5 mm wrist
        # Z and +0.5–0.8 deg pitch near the grasp; account for those biases
        # before moving the fingers toward the fixed rod.
        rotation = Rotation.from_euler("y", -0.6, degrees=True).as_matrix() @ rotation
        offset += (-0.0027, 0, 0.0022)
    return offset, rotation, named_fingers(hand, np.zeros(7)), closed


def pinch_target(robot, hand):
    # Reuse the measured wrist relative to the bar and fingertip angles from the
    # accepted Attempt 04 Lead reference, in the robot-forward, Z-up frame.
    with np.load(ROOT / "data/attempt_04/accepted/reference_motion.npz", allow_pickle=False) as archive:
        i = int(np.argmin(abs(archive["time_s"] - 87.5)))
        role = archive["role"].tolist().index("Lead")
        side = archive["side"].tolist().index(hand.side)
        angles = dict(zip(archive["joint_name"].tolist(), archive["joint_angle_rad"][i, role]))
        yaw = Rotation.from_euler("z", archive["root_yaw_deg"][i, role], degrees=True).as_matrix()
        root, marker = archive["root_xyz_m"][i, role], archive["hand_target_xyz_m"][i, role, side]
    torso = chain_poses(np.eye(4), robot.waist, values(angles, robot.waist))[-1]
    wrist = chain_poses(torso, hand.arm, values(angles, hand.arm))[-1]
    offset = wrist[:3, 3] - yaw.T @ (marker - root)
    # Open the original pinch by only retracting its contact digits. The middle
    # finger stays tucked for the old handle's shallower fixture cavity.
    closed = {joint.name: float(angles[joint.name]) for joint in hand.joints}
    opened = closed.copy()
    opened[f"{hand.side}_hand_index_1_joint"] *= 0.55
    opened[f"{hand.side}_hand_thumb_2_joint"] *= 0.35
    return offset, wrist[:3, :3], opened, closed


def build_reference(robot, hands, geometry, grip, bar_x, support_offset=0.0, profile="delayed_thumb",
                    lift_offset=0.0, hold_extension=0.0, release_retreat=0.0):
    target_deg, height = standing_target()
    baseline = {name: float(np.deg2rad(angle)) for name, angle in target_deg.items()}
    home = np.array((0, 0, height))
    pelvis = np.eye(4)
    pelvis[:3, 3] = home
    torso = chain_poses(pelvis, robot.waist, values(baseline, robot.waist))[-1]
    payload_origin = np.array((bar_x, 0, 0))
    wrists, poses = {}, {}
    for side, y in zip(SIDES, (HALF_SPAN, -HALF_SPAN)):
        hand = hands[side]
        offset, rotation, opened, closed = (wrap_target(hand, profile) if grip == "wrap"
                                             else pinch_target(robot, hand))
        wrist = payload_origin + np.array((0., y, BAR_HEIGHT + support_offset)) + offset
        wrists[side] = wrist, rotation, opened, closed
        poses[side] = chain_poses(torso, hand.arm, values(baseline, hand.arm))[-1]
    keyframes, failures = [], []
    seed = {side: np.asarray(values(baseline, hands[side].arm)) for side in SIDES}

    def add(time, phase, shift, closure, lift, *, at_home=False, blend=1.0, thumb=None):
        command = baseline.copy()
        for side, hand in hands.items():
            target, rotation, opened, closed = wrists[side]
            if at_home:
                seed[side] = np.asarray(values(baseline, hand.arm))
                continue
            start = poses[side]
            desired = (1 - blend) * start[:3, 3] + blend * (target + shift)
            delta = Rotation.from_matrix(start[:3, :3].T @ rotation).as_rotvec()
            orientation = start[:3, :3] @ Rotation.from_rotvec(blend * delta).as_matrix()
            shoulder_roll = None
            if profile == "clear_shoulders":
                # Move each shoulder onto the clearance branch during the early
                # approach while the wrist is still far from the test piece.
                shoulder_roll = (1 - min(1.0, blend / 0.35)) * baseline[hand.arm[1].name]
            angles, position_error, rotation_error = arm_ik(
                torso, hand.arm, seed[side], desired, orientation, shoulder_roll)
            seed[side] = angles
            if position_error > WRIST_TOLERANCE_M or rotation_error > WRIST_TOLERANCE_DEG:
                joint = min(zip(hand.arm, angles), key=lambda pair: min(abs(pair[0].limits[0] - pair[1]),
                                                                     abs(pair[0].limits[1] - pair[1])))
                failures.append({
                    "time_s": float(time), "phase": phase, "side": side,
                    "wrist_position_error_m": float(position_error), "wrist_rotation_error_deg": float(rotation_error),
                    "joint_nearest_limit": joint[0].name,
                    "distance_to_nearer_limit_rad": float(min(abs(joint[1] - v) for v in joint[0].limits)),
                })
            command.update((joint.name, float(angle)) for joint, angle in zip(hand.arm, angles))
            for name, opening in opened.items():
                amount = thumb if thumb is not None and "_thumb_" in name else closure
                finger = (1 - amount) * opening + amount * closed[name]
                command[name] = (1 - blend) * baseline[name] + blend * finger
        keyframes.append({
            "time_s": float(time), "phase": phase, "joint_angle_rad": command, "payload_lift_m": float(lift),
        })

    clear = np.array((-0.080, 0, -0.028))
    below = np.array((0, 0, -0.018))
    engaged = np.zeros(3)
    above = np.array((0., 0., LIFT + lift_offset))
    add(0, "settle", clear, 0, 0, at_home=True)
    add(1, "approach", clear, 0, 0, at_home=True)
    for u in np.linspace(0.1, 1.0, 10):
        add(1 + 1.4 * u, "approach", clear, 0, 0, blend=u)
    for u in np.linspace(0.1, 1.0, 10):
        add(2.4 + 0.85 * u, "close" if u == 1 else "approach", (1 - u) * clear + u * below, 0, 0)
    delayed = grip == "wrap" and profile != "simultaneous_thumb"
    # Form the loose wrap below the bar, then bring the two fingers up first.
    thumb = 0.0 if delayed else None
    add(3.80, "close", below, 1, 0, thumb=thumb)
    for u in np.linspace(0.1, 1.0, 10):
        add(3.8 + 0.50 * u, "lift" if u == 1 and not delayed else "close",
            (1 - u) * below, 1, 0, thumb=thumb)
    t_shift = 0.0
    if delayed:
        add(4.65, "close", engaged, 1, 0, thumb=0.0)
        add(5.10, "lift", engaged, 1, 0, thumb=0.96)
        t_shift = 0.8
    for u in np.linspace(0.1, 1.0, 10):
        add(4.30 + 0.80 * u + t_shift, "hold" if u == 1 else "lift", u * above, 1, u * LIFT,
            thumb=0.96 if delayed else None)
    t_shift += hold_extension
    add(8.20 + t_shift, "lower", above, 1, LIFT, thumb=0.96 if delayed else None)
    for u in np.linspace(0.1, 1.0, 10):
        add(8.20 + 0.80 * u + t_shift, "land" if u == 1 else "lower",
            (1 - u) * above, 1, (1 - u) * LIFT, thumb=0.96 if delayed else None)
    add(9.50 + t_shift, "open", engaged, 1, 0, thumb=0.96 if delayed else None)
    if release_retreat:
        # The grounded specimen can rotate toward the wrists as the thumbs
        # unload. Pull the still-curled fingers out of that swept envelope
        # before extending them back to their relaxed angles.
        retract = below + (-release_retreat, 0, 0)
        for u in np.linspace(0.1, 1.0, 10):
            add(9.50 + 0.30 * u + t_shift, "open", u * retract, 1, 0, thumb=0.96 * (1 - u))
        add(9.95 + t_shift, "open", retract, 1, 0, thumb=0.0)
        add(10.35 + t_shift, "open", retract, 0, 0)
        open_shift = 0.35
    elif delayed:
        add(9.85 + t_shift, "open", engaged, 1, 0, thumb=0.0)
        open_shift = 0.35
    else:
        open_shift = 0.0
    if not release_retreat:
        retract = below
        for u in np.linspace(0.1, 1.0, 10):
            add(9.50 + 0.40 * u + t_shift + open_shift, "open", u * below, 1, 0, thumb=thumb)
    add(10.40 + t_shift + open_shift, "withdraw", retract, 0, 0)
    for u in np.linspace(0.1, 1.0, 10):
        add(10.40 + 0.85 * u + t_shift + open_shift, "withdraw", (1 - u) * retract + u * clear, 0, 0)
    for u in np.linspace(0.9, 0.1, 9):
        add(11.25 + 1.4 * (1 - u) + t_shift + open_shift, "withdraw", clear, 0, 0, blend=u)
    add(12.65 + t_shift + open_shift, "released", clear, 0, 0, at_home=True)
    add(13.25 + t_shift + open_shift, "released", clear, 0, 0, at_home=True)

    reference = {
        "geometry": geometry, "grip": grip, "profile": profile,
        "wrist_lift_offset_m": lift_offset,
        "pelvis_z_m": height, "robot_xy_m": home[:2].tolist(),
        "payload_origin_xyz_m": payload_origin.tolist(),
        "payload_center_of_mass_xyz_m": [0.0, 0.0, 0.65],
        "coordinate_frame": "USD +X toward specimen, +Y left, +Z up. Parts in the payload frame; "
                            "pelvis and payload origin in world. Joint targets in radians.",
        "parts": box_parts(geometry), "keyframes": keyframes,
        "thumb_guard": {"axis": "x", "sign": -1},
        "wrist_targets": {side: {"wrist_center_xyz_m": wrist.tolist(), "world_from_wrist": rotation.tolist(),
                                 "finger_open_rad": opened, "finger_closed_rad": closed}
                          for side, (wrist, rotation, opened, closed) in wrists.items()},
        "ik_failures": failures,
    }
    if hold_extension or release_retreat:
        reference["release_diagnostic"] = {
            "hold_extension_s": hold_extension,
            "wrist_retreat_before_finger_extension_m": release_retreat,
        }
    return reference


def pad_record(part, bar, fallbacks):
    gap = distance(part, bar, fallbacks)
    record = {"gap_m": float(gap), "witness_world_xyz_m": None, "normal_rod_to_hand_world": None}
    if not -PAD_EMBED_M <= gap <= PAD_GAP_M:
        return record
    if gap > 0:
        near = fcl.DistanceResult()
        fcl.distance(part.object, bar.object, WITNESS, near)
        if len(near.nearest_points) != 2 or any(p is None for p in near.nearest_points):
            return record
        point = np.asarray(near.nearest_points[1])
        normal = np.asarray(near.nearest_points[0]) - point
        length = np.linalg.norm(normal)
        if length <= 1e-10:
            return record
        normal /= length
    else:
        collision = fcl.CollisionResult()
        fcl.collide(part.object, bar.object, CONTACT, collision)
        if not collision.contacts:
            return record
        point = np.asarray(collision.contacts[0].pos)
        normal = -np.asarray(collision.contacts[0].normal)
    record.update(witness_world_xyz_m=point.tolist(), normal_rod_to_hand_world=normal.tolist())
    return record


def rod_support(pads, bar, grip):
    def on_face(key, axis, sign, minimum_cosine):
        pad = pads[key]
        point, normal = pad["witness_world_xyz_m"], pad["normal_rod_to_hand_world"]
        face = bar.upper[axis] if sign > 0 else bar.lower[axis]
        return (point is not None and abs(point[axis] - face) <= PAD_EMBED_M
                and normal[axis] * sign >= minimum_cosine)

    if grip == "wrap":
        digits = {digit: any(on_face(f"{digit}_{part}", 2, -1, 0.7) for part in (0, 1))
                  for digit in ("index", "middle")}
        return {**digits, "thumb_guard": on_face("thumb_2", 0, -1, 0.7)}
    for axis in (0, 2):
        for sign in (-1, 1):
            if on_face("index_1", axis, sign, 0.7) and on_face("thumb_2", axis, -sign, 0.7):
                return {"opposing_thumb_and_index": True}
    return {"opposing_thumb_and_index": False}


def sweep(robot, physical, filtered, reference, hz, observed=None):
    """Check left-only, right-only, and simultaneous prescribed poses on a sampled grid."""
    has_payload = bool(reference.get("parts"))
    grip = reference.get("grip")
    permit = set(WRAP_ALLOWED if grip == "wrap" else PINCH_ALLOWED)
    keyframes = reference["keyframes"]
    names = tuple(keyframes[0]["joint_angle_rad"])
    baseline = np.array([keyframes[0]["joint_angle_rad"][name] for name in names])
    home = (*reference.get("robot_xy_m", (0., 0.)), reference["pelvis_z_m"])
    times = np.array([row["time_s"] for row in keyframes])
    targets = np.array([[row["joint_angle_rad"][name] for name in names] for row in keyframes])
    interpolation = PchipInterpolator(times, targets, axis=0)
    lift_interpolation = PchipInterpolator(times, [row.get("payload_lift_m", 0.) for row in keyframes])
    sample_times = np.unique(np.round(np.r_[np.arange(0, times[-1], 1 / hz), times], 9))
    # The nearest check is denser around the grip, rod lift-off, landing and release.
    contact_segments, checks = [], ()
    if has_payload:
        phase_times = {p: min(row["time_s"] for row in keyframes if row["phase"] == p)
                       for p in ("close", "lift", "hold", "lower", "withdraw")}
        contact_segments = [(phase_times["close"], phase_times["hold"]),
                            (phase_times["lower"], phase_times["withdraw"])]
        dense = np.concatenate([np.arange(a, b, 1 / (2 * hz)) for a, b in contact_segments])
        sample_times = np.unique(np.r_[sample_times, np.round(dense, 9)])
        checks = (phase_times["lift"], phase_times["hold"], phase_times["lower"])
    phases = [keyframes[i]["phase"] for i in np.searchsorted(times + 1e-10, sample_times + 1e-10,
                                                             side="right") - 1]
    commands = interpolation(sample_times)
    reference_z = lift_interpolation(sample_times)
    origin = np.asarray(reference.get("payload_origin_xyz_m", (0., 0., 0.)))
    base_rotations, box_rotations, base_xyz, box_xyz = None, None, None, None
    active_modes = (("left",), ("right",), SIDES) if has_payload else ((),)
    if observed is not None:
        rows, run = observed
        active_modes = (tuple(run["active_hands"]),)
        hz = round(1 / float(run["time_step_s"]), 9)
        names = rows["joint_name"].tolist()
        sample_times = rows["time_s"]
        commands = rows["joint_angle_rad"]
        phases = rows["phase"].tolist()
        base_xyz, box_xyz = rows["base_xyz_m"], rows["box_xyz_m"]
        base_rotations = Rotation.from_quat(rows["base_quaternion_xyzw"]).as_matrix()
        box_rotations = Rotation.from_quat(rows["box_quaternion_xyzw"]).as_matrix()
        contact_segments = []
        checks = tuple(sample_times[i] for i, phase in enumerate(phases)
                       if phase in ("lift", "contact_hold", "hold", "lower") and (i == 0 or phase != phases[i - 1]))
    shapes = [Shape.box(item["name"], item["size_xyz_m"]) for item in reference.get("parts", [])]
    centers = [np.asarray(item["center_xyz_m"]) for item in reference.get("parts", [])]
    self_pairs = PairIndices([(i, j) for j, a in enumerate(physical) for i, b in enumerate(physical[:j])
                              if a.shape.link != b.shape.link
                              and frozenset((a.shape.link, b.shape.link)) not in filtered])
    shoulder_pairs = [(i, j) for i, j in zip(self_pairs.i, self_pairs.j)
                      if (physical[i].owner.GetName() == "torso_link"
                          and physical[j].owner.GetName().endswith("_shoulder_yaw_link"))]
    part_zones = [(part.shape.hand[-1], hand_part_name(part)) if part.shape.hand else (None, None)
                  for part in physical]
    bar_index = {side: next(i for i, p in enumerate(shapes) if p.name == f"{side}_bar")
                 for side in SIDES} if has_payload else {}
    full_cross = [(i, j) for i in range(len(physical)) for j in range(len(shapes))]
    exempt = {(i, bar_index[side]) for i, (side, zone) in enumerate(part_zones) if side in bar_index and zone in permit}
    with_pads = PairIndices([pair for pair in full_cross if pair not in exempt])
    no_pads = PairIndices(full_cross)
    fallbacks = Counter()
    frame = Usd.TimeCode.Default()
    outputs = {}

    def remember(row, key, value, pair, time, phase):
        if row.get(key) is None or value < row[key]["distance_m"]:
            row[key] = {"distance_m": float(value), "pair": pair, "time_s": float(time), "phase": phase}

    for active in active_modes:
        mode = "+".join(active) or "unloaded"
        disabled = np.array([any(name.startswith(side + "_") and
                                 ("_hand_" in name or any(name == j.name for j in robot.arms[side]))
                                 for side in SIDES if side not in active) for name in names], dtype=bool)
        first_failure = None
        first_fixture_failure = None
        support_keyframes = []
        carried_samples = 0
        carry_pad_gap, carry_unloaded_pad_gap = {}, {}
        by_phase = {}
        first_standing_intersections = {}
        standing_intersections = {}
        max_observed_wrist_origin_error_m = 0.0
        for i, (time, phase) in enumerate(zip(sample_times, phases)):
            q = commands[i].copy()
            if observed is None:
                q[disabled] = baseline[disabled]
                apply_robot_pose(robot, home, 0, dict(zip(names, q)), frame)
                probe_rotation = np.eye(3)
                probe_origin = origin + (0, 0, reference_z[i])
            else:
                apply_robot_pose(robot, base_xyz[i], 0, dict(zip(names, q)), frame)
                root = np.eye(4)
                root[:3, :3] = base_rotations[i]
                root[:3, 3] = base_xyz[i]
                robot.root_motion.Set(to_usd(root), frame)
                probe_rotation = box_rotations[i]
                probe_origin = box_xyz[i]
            cache = UsdGeom.XformCache(frame)
            wrist_origins = {}
            for side in SIDES:
                wrist_link = robot.stage.GetPrimAtPath(robot.arms[side][-1].child)
                wrist_origins[side] = np.asarray(cache.GetLocalToWorldTransform(wrist_link).ExtractTranslation())
            if observed is not None:
                measured_wrist = rows["wrist_xyz_m"][i]
                fk_wrist = np.asarray([wrist_origins[side] for side in rows["side"]])
                max_observed_wrist_origin_error_m = max(max_observed_wrist_origin_error_m,
                                                       np.linalg.norm(measured_wrist - fk_wrist, axis=1).max())
            posed = PosedParts([part.pose(cache) for part in physical])
            row = by_phase.setdefault(phase, {})
            touch = has_payload and phase not in ("settle", "approach", "withdraw", "released")
            if has_payload:
                payload = PosedParts([shape.pose(probe_rotation, probe_rotation @ center + probe_origin)
                                      for shape, center in zip(shapes, centers)])
                pair_check = with_pads if touch else no_pads
                fixture = pair_check.summary(posed, payload, fallbacks)
                remember(row, "fixture_unexpected_clearance", fixture["distance_m"], fixture["pair"], time, phase)
                if fixture["collision"] and first_fixture_failure is None:
                    first_fixture_failure = {"time_s": float(time), "phase": phase,
                                             "category": "unexpected_fixture_overlap", "pair": fixture["collision_pair"],
                                             "distance_m": fixture["collision_distance_m"]}
                    if first_failure is None:
                        first_failure = first_fixture_failure

            for gap, pair, _ in self_pairs.distances(posed, posed, fallbacks, all_overlaps=True):
                if gap >= -GEOMETRY_TOLERANCE:
                    continue
                if i == 0:
                    first_standing_intersections[pair] = gap
                    standing_intersections[pair] = gap
                if pair in standing_intersections:
                    remember(row, "baseline_self_overlap", gap, pair, time, phase)
                    if phase in ("settle", "stand"):
                        standing_intersections[pair] = min(standing_intersections[pair], gap)
                        continue
                    if gap >= standing_intersections[pair] - GEOMETRY_TOLERANCE:
                        continue
                    reason = "increased_baseline_self_overlap"
                else:
                    reason = "new_self_overlap"
                remember(row, "unexpected_self_overlap", gap, pair, time, phase)
                if first_failure is None:
                    first_failure = {"time_s": float(time), "phase": phase, "category": reason,
                                     "pair": pair, "distance_m": float(gap)}
            for a, b in shoulder_pairs:
                part_a, part_b = posed.parts[a], posed.parts[b]
                gap = distance(part_a, part_b, fallbacks)
                remember(row, "torso_shoulder_yaw_clearance", gap, (part_a.shape.name, part_b.shape.name),
                         time, phase)

            for part, pose in zip(physical, posed.parts):
                if part.shape.foot:
                    continue
                height = float(pose.lower[2])
                remember(row, "nonfoot_ground_clearance", height, (part.shape.name, "ground"), time, phase)
                if height < -GEOMETRY_TOLERANCE and first_failure is None:
                    first_failure = {"time_s": float(time), "phase": phase, "category": "nonfoot_ground_overlap",
                                     "pair": (part.shape.name, "ground"), "distance_m": height}

            if not touch:
                continue
            check_carry = observed is not None and phase.startswith("carry_step_")
            carried_samples += int(check_carry)
            for side in active:
                bar = payload.parts[bar_index[side]]
                pads = {zone: pad_record(pose, bar, fallbacks)
                        for (part_side, zone), pose in zip(part_zones, posed.parts)
                        if part_side == side and zone in permit}
                for name, pad in pads.items():
                    gap = pad["gap_m"]
                    remember(row, "allowed_pad_clearance", gap, (f"{side}_hand_{name}", bar.shape.name), time, phase)
                    if first_failure is None and gap < -PAD_EMBED_M:
                        first_failure = {"time_s": float(time), "phase": phase, "category": "excess_pad_overlap",
                                         "pair": (f"{side}_hand_{name}", bar.shape.name), "distance_m": gap}
                if check_carry:
                    nearest = min(pads, key=lambda part: pads[part]["gap_m"])
                    gap = pads[nearest]["gap_m"]
                    evidence = {"time_s": float(time), "phase": phase, "pad": nearest, "gap_m": gap}
                    if side not in carry_pad_gap or gap > carry_pad_gap[side]["gap_m"]:
                        carry_pad_gap[side] = evidence
                    if not rows["hand_bar_contact"][i, SIDES.index(side)] and (
                            side not in carry_unloaded_pad_gap or gap > carry_unloaded_pad_gap[side]["gap_m"]):
                        carry_unloaded_pad_gap[side] = evidence
                    if first_failure is None and gap > PAD_GAP_M:
                        first_failure = {"time_s": float(time), "phase": phase, "category": "carry_hand_outside_grasp_gap",
                                         "pair": (f"{side}_hand_{nearest}", bar.shape.name), "distance_m": gap}
                if any(abs(float(time) - check_time) < 1e-8 for check_time in checks):
                    local_bar = shapes[bar_index[side]].pose(np.eye(3), centers[bar_index[side]])
                    # Face checks use the actual payload frame. Gaps remain rigid
                    # world distances and the witness and normal remain available.
                    local = {name: pad.copy() for name, pad in pads.items()}
                    for pad in local.values():
                        if pad["witness_world_xyz_m"] is not None:
                            pad["witness_world_xyz_m"] = (probe_rotation.T @
                                (np.asarray(pad["witness_world_xyz_m"]) - probe_origin)).tolist()
                            pad["normal_rod_to_hand_world"] = (
                                probe_rotation.T @ pad["normal_rod_to_hand_world"]).tolist()
                    support_keyframes.append({"time_s": float(time), "phase": phase, "side": side,
                                              "wrist_origin_world_xyz_m": wrist_origins[side].tolist(),
                                              "wrist_to_rod_center_world_xyz_m": (
                                                  probe_rotation @ centers[bar_index[side]] +
                                                  probe_origin - wrist_origins[side]).tolist(),
                                              "pads": pads, "supports": rod_support(local, local_bar, grip)})

        support_passed = bool(support_keyframes) and all(all(row["supports"].values()) for row in support_keyframes)
        outputs[mode] = {
            "path_passed": first_failure is None,
            "grasp_faces_at_keyframes_passed": support_passed if has_payload else None,
            "first_failure": first_failure,
            "first_unexpected_fixture_overlap": first_fixture_failure,
            "max_observed_wrist_origin_error_m": (float(max_observed_wrist_origin_error_m)
                                                   if observed is not None else None),
            "baseline_self_overlaps": [{"pair": pair, "distance_m": float(first_standing_intersections[pair]),
                                        "most_negative_during_settle_m": float(gap)}
                                       for pair, gap in standing_intersections.items()],
            "phase_clearance": by_phase,
            "grasp_faces_at_keyframes": support_keyframes,
        }
        if carried_samples:
            outputs[mode]["carried_grip_geometry"] = {
                "samples": carried_samples, "max_nearest_pad_gap_by_hand": carry_pad_gap,
                "max_nearest_pad_gap_when_hand_unloaded": carry_unloaded_pad_gap,
                "max_allowed_gap_m": PAD_GAP_M,
            }
        print(f"{mode}: path pass={first_failure is None}, grasp faces pass={outputs[mode]['grasp_faces_at_keyframes_passed']}, "
              f"first failure={first_failure}", flush=True)

    return {
        "geometry": reference.get("geometry"), "grip": grip,
        "profile": reference.get("profile", "simultaneous_thumb"),
        "sample_count_each_mode": len(sample_times),
        "sample_hz": hz, "contact_segment_sample_hz": 2 * hz if observed is None else None,
        "contact_segments_s": contact_segments,
        "pose_source": ("PCHIP of commanded reference, matching the PhysX runner" if observed is None
                        else "PhysX feedback at each recorded physics step, including payload and root orientation"),
        "model": ("Authored 51 PhysX colliders and fixture boxes, using G1 offline FK and FCL; "
                  "same-body/fixed clusters, adjacent revolute pairs and authored filtered pairs excluded "
                  "from the self check. Physical self-collision is off in the stock asset. "
                  "Initial self-overlaps are recorded through the unchanged settling command and audited "
                  "for growth thereafter."),
        "clearance_tolerance_m": GEOMETRY_TOLERANCE,
        "allowed_pad_embed_m": PAD_EMBED_M, "allowed_pad_gap_m": PAD_GAP_M,
        "fall_back_count": dict(fallbacks), "modes": outputs, "ik_failures": reference.get("ik_failures", []),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", choices=("new", "old"), default="new")
    parser.add_argument("--grip", choices=("wrap", "pinch"), default="wrap")
    parser.add_argument("--profile", choices=("simultaneous_thumb", "delayed_thumb", "clear_shoulders"),
                        default="clear_shoulders")
    parser.add_argument("--bar-x", default=BAR_X, type=float)
    parser.add_argument("--support-offset", default=0.0, type=float,
                        help="add a vertical wrist offset in metres for diagnostic tuning")
    parser.add_argument("--lift-offset", type=float,
                        help="add wrist height at full lift without changing the 50 mm payload reference")
    parser.add_argument("--hold-extension", default=0.0, type=float,
                        help="extend the hold by a multiple of 1/120 s for a robustness comparison")
    parser.add_argument("--release-retreat", default=0.0, type=float,
                        help="move wrists back by this distance in metres before extending support digits")
    parser.add_argument("--output-dir", default=DATA, type=Path)
    parser.add_argument("--sweep", action="store_true", help="also check sampled self and fixture geometry")
    parser.add_argument("--sweep-hz", default=120, type=int)
    parser.add_argument("--trace-dir", type=Path, help="sweep the observed feedback in a recorded carry trial")
    args = parser.parse_args()
    robot, parts, filtered = make_robot()
    if args.trace_dir is not None:
        reference = json.loads((args.trace_dir / "target.json").read_text(encoding="utf-8"))
        run = json.loads((args.trace_dir / "run.json").read_text(encoding="utf-8"))
        with np.load(args.trace_dir / "trace.npz", allow_pickle=False) as archive:
            rows = dict(archive)
        validation = sweep(robot, parts, filtered, reference, args.sweep_hz, observed=(rows, run))
        output = args.trace_dir / "feedback_geometry.json"
        output.write_text(json.dumps(validation, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Saved {output}", flush=True)
        return
    hands = {side: Hand(robot, side, parts) for side in SIDES}
    lift_offset = args.lift_offset
    if lift_offset is None:
        lift_offset = 0.006 if args.grip == "wrap" and args.profile == "clear_shoulders" else 0.0
    if (args.hold_extension < 0 or not np.isclose(args.hold_extension * 120,
                                                 round(args.hold_extension * 120))):
        parser.error("--hold-extension must be nonnegative and on the 120 Hz control grid")
    if args.release_retreat < 0 or (args.release_retreat and
                                    (args.grip != "wrap" or args.profile == "simultaneous_thumb")):
        parser.error("--release-retreat requires a nonnegative distance with delayed wrap closure")
    if (args.hold_extension or args.release_retreat) and args.output_dir.resolve() == DATA.resolve():
        parser.error("Use a separate --output-dir for the hold or release diagnostic")
    reference = build_reference(robot, hands, args.geometry, args.grip, args.bar_x, args.support_offset,
                                args.profile, lift_offset, args.hold_extension, args.release_retreat)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{args.geometry}_{args.grip}_target.json"
    output.write_text(json.dumps(reference, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(f"{output}: {len(reference['keyframes'])} keyframes, "
          f"{len(reference['ik_failures'])} wrist IK failures", flush=True)
    if reference["ik_failures"]:
        print(reference["ik_failures"][0], flush=True)
    if args.sweep:
        validation = sweep(robot, parts, filtered, reference, args.sweep_hz)
        output = args.output_dir / f"{args.geometry}_{args.grip}_geometry.json"
        output.write_text(json.dumps(validation, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
