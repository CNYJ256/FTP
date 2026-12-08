"""Measure pinch-pad clearances in frozen PhysX poses and bound a preload target."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from carry_contacts import hand_link
from grasp import DATA, PAD_EMBED_M, SIDES, Hand, Shape, chain_poses, distance, make_robot, values
from pinch import PRELOAD_DELTA_RAD


def clearances(hand, torso, angles, digit, fixture, adjustment=0.0):
    wrist = chain_poses(torso, hand.arm, values(angles, hand.arm))[-1]
    joint_name = f"{hand.side}_hand_{digit}_joint"
    adjusted = {**angles, joint_name: angles[joint_name] + adjustment}
    pad = hand.posed(adjusted, wrist[:3, :3], wrist[:3, 3])[digit]
    gauges = {part.shape.name: float(distance(pad, part, Counter())) for part in fixture}
    own_bar = f"{hand.side}_bar"
    rod_gap = gauges.pop(own_bar)
    nearest = min(gauges, key=gauges.get)
    return wrist[:3, 3], dict(rod_gap_m=rod_gap, nearest_other_part=nearest, other_gap_m=gauges[nearest])


def shapes(parts, origin, rotation):
    return [Shape.box(part["name"], part["size_xyz_m"]).pose(
        rotation.as_matrix(), origin + rotation.apply(part["center_xyz_m"]),
    ) for part in parts]


def measure_trial(robot, hands, directory):
    metadata = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    with np.load(directory / "trace.npz", allow_pickle=False) as trace:
        rows = {name: trace[name] for name in trace.files}
    measurements = []
    for requested in (4.3, 4.8, 5.1, 5.3, 5.9, 6.5, 7.5, 8.95):
        index = int(np.abs(rows["time_s"] - requested).argmin())
        base = np.eye(4)
        base[:3, :3] = Rotation.from_quat(rows["base_quaternion_xyzw"][index]).as_matrix()
        base[:3, 3] = rows["base_xyz_m"][index]
        angles = dict(zip(rows["joint_name"], rows["joint_angle_rad"][index]))
        torso = chain_poses(base, robot.waist, values(angles, robot.waist))[-1]
        rotation = Rotation.from_quat(rows["box_quaternion_xyzw"][index])
        fixture = shapes(metadata["shape_parts"], rows["box_xyz_m"][index], rotation)
        loaded = dict(
            time_s=float(rows["time_s"][index]), phase=str(rows["phase"][index]),
            box_xyz_m=rows["box_xyz_m"][index].tolist(), box_intrinsic_xyz_deg=rotation.as_euler("XYZ", degrees=True).tolist(),
            box_ground_contact=bool(rows["box_ground_contact"][index]), hands={},
        )
        for side_index, side in enumerate(SIDES):
            digits = {}
            for kind, digit in (("thumb", "thumb_2"), ("index", "index_1")):
                delta = PRELOAD_DELTA_RAD[kind][side_index]
                wrist, current = clearances(hands[side], torso, angles, digit, fixture)
                _, adjusted = clearances(hands[side], torso, angles, digit, fixture, delta)
                digits[digit] = dict(measured_pose=current, adjustment_rad=delta, adjusted_pad=adjusted)
            digits["wrist_position_readback_error_m"] = float(np.linalg.norm(wrist - rows["wrist_xyz_m"][index, side_index]))
            loaded["hands"][side] = digits
        measurements.append(loaded)

    active_contacts = {phase: {side: {} for side in SIDES} for phase in ("close", "lift", "hold", "lower", "land")}
    with np.load(directory / "contacts.npz", allow_pickle=False) as raw:
        threshold = metadata["contact_active_min_impulse_ns"]
        active = np.flatnonzero((raw["kind"] == "normal") & (np.linalg.norm(raw["impulse_on_actor0_xyz_ns"], axis=1) > threshold))
        steps = raw["step"][active]
        actors = [raw[f"actor{slot}_path"][active] for slot in (0, 1)]
        colliders = [raw[f"collider{slot}_path"][active] for slot in (0, 1)]
        for i, step in enumerate(steps):
            phase = rows["phase"][step]
            if phase not in active_contacts:
                continue
            for slot in (0, 1):
                partner = hand_link(actors[1 - slot][i], colliders[1 - slot][i])
                if partner and colliders[slot][i] == f"/World/Payload/{partner[0]}_bar":
                    counts = active_contacts[phase][partner[0]]
                    counts[partner[1]] = counts.get(partner[1], 0) + 1
    return dict(trial=directory.as_posix(), active_bar_normal_event_counts=active_contacts, measurements=measurements)


def nominal_bound(robot, hands, target):
    waypoints = target["keyframes"]
    joints = list(waypoints[0]["joint_angle_rad"])
    interpolation = PchipInterpolator([row["time_s"] for row in waypoints],
                                      [[row["joint_angle_rad"][name] for name in joints] for row in waypoints], axis=0)
    base = np.eye(4)
    base[:3, 3] = [*target["robot_xy_m"], target["pelvis_z_m"]]
    origin = np.array(target["payload_origin_xyz_m"])
    probes = [(4.85, 0.)] + [(row["time_s"], row["payload_lift_m"]) for row in waypoints if 4.85 <= row["time_s"] <= 10.3]
    configurations = []
    for time, lift in probes:
        angles = dict(zip(joints, interpolation(time)))
        torso = chain_poses(base, robot.waist, values(angles, robot.waist))[-1]
        configurations.append((time, torso, angles, shapes(target["parts"], origin + (0, 0, lift), Rotation.identity())))
    limits = []
    for side, delta in zip(SIDES, PRELOAD_DELTA_RAD["thumb"]):
        hand = hands[side]

        def min_gap(scale):
            return min((clearances(hand, torso, angles, "thumb_2", fixture, scale * delta)[1]["rod_gap_m"], time)
                       for time, torso, angles, fixture in configurations)

        allowed = float(brentq(lambda scale: min_gap(scale)[0] + PAD_EMBED_M, 0., 1., xtol=1e-6))
        limits.append(dict(hand=side, maximum_scale=allowed, limiting_time_s=min_gap(allowed)[1]))
    return dict(sampled_keyframes=len(configurations), pad_embed_limit_m=PAD_EMBED_M, by_hand=limits,
                maximum_common_scale=min(limit["maximum_scale"] for limit in limits))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    robot, physical, _ = make_robot()
    hands = {side: Hand(robot, side, physical) for side in SIDES}
    evidence = {}
    for geometry in ("old", "new"):
        target = json.loads((DATA / f"{geometry}_pinch_target.json").read_text(encoding="utf-8"))
        run = DATA / "runs" / f"{geometry}_pinch_0p5kg" / "run_01"
        evidence[geometry] = dict(physical_feedback=measure_trial(robot, hands, run.relative_to(DATA.parent.parent)),
                                  nominal_command_thumb_bound=nominal_bound(robot, hands, target))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
