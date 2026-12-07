"""Compare wrist directions for the front right hand at the start of four-hand carry."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from pxr import UsdGeom

from grasp import (OUTPUT, CONTACT_TOLERANCE, GraspCheck, _check_pose, _part_zone,
                   Course, Experiment, PALM_CONTACT)
from g1_pose import axis_matrix, chain_poses


TIME_S = 1.86
ROLE, SIDE = "Lead", "right"
POSES_DEG = (-90, -60, -30, 0, 30, 60, 90)


def _arm_for_wrist(robot, sample, seed, desired):
    chain = robot.arms[SIDE]
    torso = chain_poses(np.eye(4), robot.waist, (0, 0, sample.waist_pitch))[-1]
    root_rotation = axis_matrix(2, np.deg2rad(sample.robot_yaw))[:3, :3]
    target = root_rotation.T @ (sample.grips[SIDE] - sample.robot_root)
    goal_rotation = root_rotation.T @ desired
    limits = np.asarray([joint.limits for joint in chain]).T

    def residual(angles):
        wrist = chain_poses(torso, chain, angles)[-1]
        return np.r_[6 * (wrist[:3, 3] + wrist[:3, :3] @ PALM_CONTACT - target),
                     (wrist[:3, :3] - goal_rotation).ravel(), 0.001 * (angles - seed)]

    result = least_squares(residual, seed, bounds=limits, max_nfev=100)
    wrist = chain_poses(torso, chain, result.x)[-1]
    error_deg = Rotation.from_matrix(goal_rotation.T @ wrist[:3, :3]).magnitude() * 180 / np.pi
    return dict(zip((joint.name for joint in chain), result.x)), float(error_deg)


def _screen(poses, bar, other_boxes):
    """Rank rigid wrists by a vertex screen, retaining exact checks for finalists."""
    forbidden_depth = 0.0
    group_gap = {"fingers": float("inf"), "thumb_or_palm": float("inf")}
    face_scores = {}
    for posed in poses:
        for box in other_boxes:
            if np.any(posed.upper < box.lower) or np.any(posed.lower > box.upper):
                continue
            depth = np.minimum(posed.points - box.lower, box.upper - posed.points).min(axis=1).max()
            forbidden_depth = max(forbidden_depth, float(depth))
        zone = _part_zone(posed.shape)
        if zone not in ("thumb_2", "palm", "index_1", "middle_1"):
            continue
        group = "thumb_or_palm" if zone in ("thumb_2", "palm") else "fingers"
        bar_depth = np.minimum(posed.points - bar.lower, bar.upper - posed.points).min(axis=1).max()
        gap = np.maximum(bar.lower - posed.points, posed.points - bar.upper)
        group_gap[group] = min(group_gap[group], float(np.linalg.norm(gap.clip(0), axis=1).min()
                                                       + max(0, bar_depth)))
        for axis in (0, 2):
            for direction in (-1, 1):
                face_coord = bar.upper[axis] if direction == 1 else bar.lower[axis]
                face_gap = gap.clip(0)
                face_gap[:, axis] = np.abs(posed.points[:, axis] - face_coord)
                center = (posed.lower[axis] + posed.upper[axis]) / 2
                score = float(np.linalg.norm(face_gap, axis=1).min() + max(0, direction * (face_coord - center)))
                key = group, axis, direction
                face_scores[key] = min(face_scores.get(key, float("inf")), score)
    opposite_score = min(face_scores["fingers", axis, d] + face_scores["thumb_or_palm", axis, -d]
                         for axis in (0, 2) for d in (-1, 1))
    return forbidden_depth, 4 * forbidden_depth + opposite_score + sum(group_gap.values())


def compare(experiment, course, checker):
    robot = experiment.robots[ROLE]
    sample = robot.apply(course.sample(TIME_S, ROLE), experiment.time_code)
    grip = sample.grips[SIDE] - sample.box_center
    wrist = np.asarray(robot.body_motion[robot.arms[SIDE][-1].child].Get(experiment.time_code)).T
    wrist_world = axis_matrix(2, np.deg2rad(sample.robot_yaw))[:3, :3] @ wrist[:3, :3]
    cache = UsdGeom.XformCache(experiment.time_code)
    local = []
    for prim, scale, shape in checker.hand_parts[ROLE, SIDE]:
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
        local.append((shape, wrist_world.T @ (matrix[:3, :3].T / scale),
                      wrist_world.T @ (matrix[3, :3] - sample.grips[SIDE])))

    bar = next(part for part in checker.carton if part.shape.name == "Carton/Lead_right_handle")
    others = [part for part in checker.carton if part is not bar]
    score_rows = []
    for roll, pitch, yaw in product(range(-180, 180, 30), POSES_DEG, POSES_DEG):
        delta = (roll, pitch, yaw)
        # Alternate rotations pivot around the same nominal grip point. This time's carton yaw is zero.
        rotation = wrist_world @ Rotation.from_euler("xyz", delta, degrees=True).as_matrix()
        poses = [shape.pose(rotation @ local_rotation, grip + rotation @ translation)
                 for shape, local_rotation, translation in local]
        depth, score = _screen(poses, bar, others)
        score_rows.append((score, delta, rotation, depth))
    score_rows.sort(key=lambda row: row[0])
    outside = [item for item in score_rows if item[3] <= CONTACT_TOLERANCE]

    original = _check_pose(experiment, course, checker, TIME_S)
    baseline = {role: experiment.robots[role].apply(course.sample(TIME_S, role), experiment.time_code).joints
                for role in experiment.robots}
    seed = np.asarray([sample.joints[joint.name] for joint in robot.arms[SIDE]])
    arm_comparisons = []
    finalists = outside[:8] or score_rows[:8]
    for score, delta, rotation, depth in finalists:
        poses = [shape.pose(rotation @ local_rotation, grip + rotation @ translation)
                 for shape, local_rotation, translation in local]
        isolated = checker.hand(poses, ROLE, SIDE, contact=True, hold=True, hand_error_m=0)
        arm, orientation_error = _arm_for_wrist(robot, sample, seed, rotation)
        angles = {**baseline, ROLE: {**baseline[ROLE], **arm}}
        actual = _check_pose(experiment, course, checker, TIME_S, angles_by_role=angles)
        arm_comparisons.append({
            "intrinsic_delta_xyz_deg": delta, "search_score_m": score, "vertex_depth_m": depth,
            "hand_only": isolated, "realized_wrist_error_deg": orientation_error,
            "updated_arm_joint_angle_rad": arm, "actual": actual["hands"][f"{ROLE}_{SIDE}"],
        })

    near_box = next(shape for shape, _, _ in local if _part_zone(shape) == "middle_0")
    prim, scale, _ = next(item for item in checker.hand_parts[ROLE, SIDE] if item[2] is near_box)
    matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
    points = near_box.vertices @ (matrix[:3, :3] / scale[:, None])
    return {
        "time_s": TIME_S, "role": ROLE, "side": SIDE,
        "scan": {"wrist_pivot": "fixed nominal grasp point",
                 "closure": "original, with all digit joints fixed",
                 "wrist_local_roll_deg": list(range(-180, 180, 30)),
                 "wrist_local_pitch_and_yaw_deg": POSES_DEG,
                 "vertex_screened": len(score_rows), "no_vertex_deeper_than_tolerance": len(outside),
                 "exact_hand_checks": len(arm_comparisons),
                 "exact_checks_with_opposed_contacts": sum(item["hand_only"]["opposing_contacts"] is not None
                                                            for item in arm_comparisons),
                 "exact_checks_passed_hand_only": sum(item["hand_only"]["passed"] for item in arm_comparisons),
                 "exact_checks_passed_realized_arm": sum(item["actual"]["passed"] for item in arm_comparisons)},
        "original": original,
        "baseline_middle_proximal_carton_normal_span_m": float(np.ptp(points[:, 0])),
        "arm_comparisons": arm_comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT.with_name("grasp_orientation.json"))
    args = parser.parse_args()
    experiment = Experiment()
    course = Course(experiment.floor.box_size)
    result = compare(experiment, course, GraspCheck(experiment.geometry))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.output}. {result['scan']}", flush=True)


if __name__ == "__main__":
    main()
