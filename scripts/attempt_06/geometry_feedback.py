"""Check G1 torso, head, arms and hands on each recorded Attempt 06 PhysX pose."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from verify import SIDES, phases, read_trial, validate_trace


SCRIPTS = Path(__file__).resolve().parents[1]
STANDING_BASELINE = (SCRIPTS.parent /
                     "data/attempt_05/runs/new_wrap_0p5kg/run_01/feedback_geometry.json")
legacy_paths = [str(SCRIPTS / f"attempt_{number:02}") for number in (5, 4, 3, 1)]
# The legacy collision tool imports its own attempt_03/run.py by module name.
sys.path[:0] = legacy_paths
try:
    from grasp import (GEOMETRY_TOLERANCE, Hand, PairIndices, PosedParts, chain_poses,
                       distance, make_robot)
finally:
    del sys.path[:len(legacy_paths)]


def audit(trace, run, joint_map=None):
    if "joint_angle_rad" in trace and "torso_pose_xyzw" in trace:
        torso_pose = trace["torso_pose_xyzw"]
        torso_inverse = Rotation.from_quat(torso_pose[:, 3:]).inv()
        wrist_world_delta = trace["wrist_xyz_m"] - torso_pose[:, None, :3]
        wrists_local = np.stack([torso_inverse.apply(wrist_world_delta[:, i]) for i in range(len(SIDES))], axis=1)
        trace = {**trace, "qpos_rad": trace["joint_angle_rad"], "root_pos_m": trace["base_xyz_m"],
                 "root_quat_xyzw": trace["base_quaternion_xyzw"], "root_lin_vel_mps": trace["base_velocity_xyz_m_s"],
                 "foot_normal_n": trace["ground_normal_force_xyz_n"][:, :, 2], "foot_pos_m": trace["foot_xyz_m"],
                 "unexpected_ground_contact": trace["unexpected_robot_ground_contact"], "wrist_pos_torso_m": wrists_local}
        # The gait-only carry mode requires a fixed reference wrist target.
        run = {**run, "arm_mode": "dynamic"}
    dt = validate_trace(trace, run)
    time = trace["time_s"]
    phase = trace["phase"] if "phase" in trace else phases(time, run)
    names = run["joint_names"]
    qpos = trace["qpos_rad"]
    if (len(set(names)) != len(names) or qpos.shape != (len(time), len(names)) or
            qpos.dtype.kind not in "iuf" or not np.isfinite(qpos).all()):
        raise ValueError("qpos_rad must be finite with one column for each distinct joint_names entry")
    robot, parts, filtered = make_robot()
    hands = {side: Hand(robot, side, parts) for side in SIDES}
    torso = [part for part in parts if part.owner.GetName() == "torso_link"]
    arms = {side: [part for part in parts if str(part.owner.GetPath()) in {joint.child for joint in robot.arms[side]}]
            for side in SIDES}
    hand_parts = [part for hand in hands.values() for part in hand.parts.values()]
    moving = arms["left"] + arms["right"] + hand_parts

    def at(part, owner_in_torso):
        collider = owner_in_torso @ part.local.T
        return part.shape.pose(collider[:3, :3] / part.scale, collider[:3, 3])

    allowed = json.loads(STANDING_BASELINE.read_text(encoding="utf-8"))["modes"]["left+right"]["baseline_self_overlaps"]
    allowed = {frozenset(item["pair"]): float(item["most_negative_during_settle_m"]) for item in allowed}
    torso_pose = PosedParts([at(part, np.eye(4)) for part in torso])
    pairs = [(i, j) for i, a in enumerate(torso) for j, b in enumerate(moving)
             if a.shape.link != b.shape.link and frozenset((a.shape.link, b.shape.link)) not in filtered]
    standing_pairs = [(i, j) for i, j in pairs if frozenset((torso[i].shape.name, moving[j].shape.name)) in allowed]
    if len(standing_pairs) != len(allowed):
        raise ValueError("Authored stock standing overlap pairs did not match the Experiment 05 calibration")
    free_pairs = PairIndices([pair for pair in pairs if pair not in standing_pairs])
    fallbacks = Counter()
    minimums = {}
    first = None
    joint_index = {name: i for i, name in enumerate(names)}
    arm_indices = {side: [joint_index[joint.name] for joint in robot.arms[side]] for side in SIDES}
    leg_indices = {side: [joint_index[joint.name] for joint in robot.legs[side]] for side in SIDES}
    root_rotation = Rotation.from_quat(trace["root_quat_xyzw"]).as_matrix()
    wrist_delta = np.zeros((len(time), len(SIDES)))
    foot_delta = np.zeros_like(wrist_delta)
    wrist_orientation_error = np.zeros_like(wrist_delta)
    wrist_orientation_reference = {}
    if joint_map is not None and run["arm_mode"] == "carry":
        for side, chain in robot.arms.items():
            targets = [float(joint_map[joint.name]["posture_target_rad"]) for joint in chain]
            if not np.isfinite(targets).all():
                raise ValueError("Expected finite wrist posture angles in joint_map.json")
            wrist_orientation_reference[side] = chain_poses(np.eye(4), chain, targets)[-1][:3, :3]
    for step in range(len(time)):
        record = {"step": step, "time_s": float(time[step]), "phase": str(phase[step])}
        phase_min = minimums.setdefault(str(phase[step]), {"standing_shoulder_pairs": {}})
        hand_poses = []
        arm_poses = []
        angles = dict(zip(names, qpos[step]))
        for side_index, side in enumerate(SIDES):
            arm = robot.arms[side]
            transforms = chain_poses(np.eye(4), arm, qpos[step, arm_indices[side]])
            links = {joint.child: pose for joint, pose in zip(arm, transforms)}
            arm_poses.extend(at(part, links[str(part.owner.GetPath())]) for part in arms[side])
            wrist_rotation = transforms[-1][:3, :3]
            wrist_position = transforms[-1][:3, 3]
            if side in wrist_orientation_reference:
                difference = wrist_orientation_reference[side].T @ wrist_rotation
                wrist_orientation_error[step, side_index] = np.rad2deg(
                    np.arccos(np.clip((np.trace(difference) - 1) / 2, -1, 1)))
            if "wrist_pos_torso_m" in trace:
                wrist_delta[step, side_index] = np.linalg.norm(trace["wrist_pos_torso_m"][step, side_index] - wrist_position)
            foot_local = chain_poses(np.eye(4), robot.legs[side], qpos[step, leg_indices[side]])[-1][:3, 3]
            foot_world = trace["root_pos_m"][step] + root_rotation[step] @ foot_local
            foot_delta[step, side_index] = np.linalg.norm(trace["foot_pos_m"][step, side_index] - foot_world)
            hand_poses.extend(hands[side].posed(angles, wrist_rotation, wrist_position).values())
        posed = PosedParts(arm_poses + hand_poses)
        unexpected = free_pairs.summary(torso_pose, posed, fallbacks)
        d = unexpected["distance_m"]
        if "unexpected_pair_min" not in phase_min or d < phase_min["unexpected_pair_min"]["distance_m"]:
            phase_min["unexpected_pair_min"] = {**record, "pair": unexpected["pair"], "distance_m": d}
        if first is None and d < -GEOMETRY_TOLERANCE:
            first = {**record, "check": "new_torso_arm_overlap", "pair": unexpected["pair"],
                     "distance_m": d, "lower_limit_m": -GEOMETRY_TOLERANCE}
        for i, j in standing_pairs:
            a, b = torso_pose.parts[i], posed.parts[j]
            name = b.shape.name
            pair = [a.shape.name, name]
            d = float(distance(a, b, fallbacks))
            limit = allowed[frozenset(pair)] - GEOMETRY_TOLERANCE
            standing_min = phase_min["standing_shoulder_pairs"]
            if name not in standing_min or d < standing_min[name]["distance_m"]:
                standing_min[name] = {**record, "pair": pair, "distance_m": d, "lower_limit_m": limit}
            if first is None and d < limit:
                first = {**record, "check": "increased_standing_shoulder_overlap", "pair": pair,
                         "distance_m": d, "lower_limit_m": limit}

    result = {
        "passed": first is None, "samples": len(time), "time_step_s": dt,
        "model": "Authored PhysX colliders, with measured arm and finger joint angles evaluated in the torso frame.",
        "scope": "Torso and head against arm and hand colliders. Same rigid clusters, adjacent joints and "
                 "authored filtered pairs are excluded. Signed distances use FCL and the Experiment 05 tolerance.",
        "checked_pairs": len(pairs), "clearance_tolerance_m": GEOMETRY_TOLERANCE,
        "standing_reference": STANDING_BASELINE.relative_to(SCRIPTS.parent).as_posix(),
        "first_failure": first, "phase_minimum_clearances": minimums, "solver_fallbacks": dict(fallbacks),
        "feedback_foot_fk_max_difference_m": {side: float(foot_delta[:, i].max()) for i, side in enumerate(SIDES)},
        "feedback_wrist_fk_max_difference_m": ({side: float(wrist_delta[:, i].max()) for i, side in enumerate(SIDES)}
                                                if "wrist_pos_torso_m" in trace else None),
    }
    if wrist_orientation_reference:
        result["wrist_orientation_torso"] = {
            "source": "Wrist-yaw link rotation from the authored USD arm chain and measured named joint angles. "
                      "The constant torso-relative reference uses each named posture_target_rad in joint_map.json.",
            "reference_xyzw": {side: Rotation.from_matrix(matrix).as_quat(canonical=True).tolist()
                               for side, matrix in wrist_orientation_reference.items()},
            "maximum_error": {},
        }
        for i, side in enumerate(SIDES):
            j = int(np.argmax(wrist_orientation_error[:, i]))
            result["wrist_orientation_torso"]["maximum_error"][side] = {
                "step": j, "time_s": float(time[j]), "phase": str(phase[j]),
                "angle_deg": float(wrist_orientation_error[j, i]),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial_dir", type=Path, help="Directory containing run.json and trace.npz")
    parser.add_argument("--require-pass", action="store_true")
    args = parser.parse_args()
    try:
        trace, run = read_trial(args.trial_dir)
        map_path = args.trial_dir / "joint_map.json"
        joint_map = json.loads(map_path.read_text(encoding="utf-8")) if map_path.is_file() else None
        result = audit(trace, run, joint_map)
        with (args.trial_dir / "trace.npz").open("rb") as stream:
            result["feedback_trace_sha256"] = file_digest(stream, "sha256").hexdigest()
    except (KeyError, OSError, ValueError) as error:
        parser.exit(2, f"Invalid trial record: {error}\n")
    output = args.trial_dir / "verification_geometry.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Checked geometry in {result['samples']} observations, pass={result['passed']}: {output}")
    if result["first_failure"] is not None:
        print(json.dumps(result["first_failure"], ensure_ascii=False))
        if args.require_pass:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
