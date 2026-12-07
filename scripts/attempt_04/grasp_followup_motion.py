"""Mirror an accepted single-hand pose and test one continuous grasp and release schedule."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from pxr import UsdGeom
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from grasp import GraspCheck, Course, Experiment, SIDES, ROLES, RELEASE_START, RELEASE_END
from grasp_followup import DATA_DIR, AT_S, _wrist
from g1_pose import axis_matrix, chain_poses
from motion import ease
from replay import apply_robot_pose


MIRROR = np.diag((1, -1, 1))
SAME_ANGLE = ("shoulder_pitch_joint", "elbow_joint", "wrist_pitch_joint")
ROLE_NAMES = tuple(ROLES)
SIDE_NAMES = tuple(SIDES)
APPROACH_PREDOCK_M = 0.072
RELEASE_PREDOCK_M = 0.100
RELEASE_SLIDE_END = 38.40


def _rotation(yaw):
    return axis_matrix(2, np.deg2rad(yaw))[:3, :3]


def _named_from_verified(result_path):
    data = json.loads(result_path.read_text(encoding="utf-8"))
    for candidate in data["candidates"]:
        verified = candidate["realized"]
        if (verified and verified["kinematic"]["passed"]
                and not verified["triangle_check"]["unexpected_triangle_intersections"]):
            return verified
    raise ValueError(f"No measured right-hand grasp pose in {result_path}.")


def _for_side(values, side):
    if side == "right":
        return values.copy()
    mirrored = {}
    for name, position in values.items():
        member = name.removeprefix("right_")
        mirrored["left_" + member] = position if member in SAME_ANGLE else -position
    return mirrored


class HandMotion:
    """Form robot-local goals for the same bar-relative wrist orientation and both mirrored hands."""

    def __init__(self, robots, course, solution_path, left_solution=None, startup_path=None):
        self.robots, self.course = robots, course
        right = _named_from_verified(solution_path)
        rotation = np.asarray(right["wrist_axes_in_root"])
        marker = np.asarray(right["nominal_handle_center_in_wrist_m"])
        self.rotation = {"right": rotation, "left": MIRROR @ rotation @ MIRROR}
        self.marker = {"right": marker, "left": MIRROR @ marker}
        self.calibration = {side: _for_side(right["arm_and_fingers_joint_angle_rad"], side)
                            for side in SIDE_NAMES}
        if left_solution:
            left = _named_from_verified(left_solution)
            self.rotation["left"] = np.asarray(left["wrist_axes_in_root"])
            self.marker["left"] = np.asarray(left["nominal_handle_center_in_wrist_m"])
            self.calibration["left"] = left["arm_and_fingers_joint_angle_rad"]
        startup = {} if startup_path is None else {
            row["role"]: row["angle_rad_by_name"] for row in json.loads(startup_path.read_text(encoding="utf-8"))
            ["startup_search"]["first_pose_candidates"][0]["poses"]}
        self.rest = {(role, side): self._rest(robot, side, startup.get(role)) for role, robot in robots.items()
                     for side in SIDE_NAMES}
        self.seeds = {}

    @staticmethod
    def _rest(robot, side, startup=None):
        relaxed = (.14, SIDES[side] * .19, -.046)
        limb = robot.arms[side]
        angles = (robot._arm_angles(side, relaxed, 0., 0.) if startup is None else
                  np.asarray([startup[joint.name] for joint in limb]))
        wrist = chain_poses(np.eye(4), limb, angles)[-1]
        return wrist[:3, 3], wrist[:3, :3], angles

    def targets(self, seconds, role, side, sample):
        """Return the wrist position/rotation in root coordinates and digit blend."""
        touch, hold = (1.55, 1.76) if role == "Lead" else (1.65, 1.86)
        shift_start = .81 if role == "Lead" else .91
        grip = _rotation(sample.robot_yaw).T @ (sample.grips[side] - sample.robot_root)
        rest_xyz, rest_r, _ = self.rest[role, side]
        rotation = self.rotation[side]
        seated = grip - rotation @ self.marker[side]
        if seconds < touch:
            blend = ease(seconds, shift_start, touch)
            predock = seated - (APPROACH_PREDOCK_M, 0, 0)
            xyz = (1 - blend) * rest_xyz + blend * predock
            wrist_r = Slerp((0, 1), Rotation.from_matrix(np.stack((rest_r, rotation))))(blend).as_matrix()
            return xyz, wrist_r, blend
        if seconds <= RELEASE_START:
            shift = -APPROACH_PREDOCK_M * (1 - ease(seconds, touch, hold))
            return seated + (shift, 0, 0), rotation, 1.0
        if seconds <= RELEASE_SLIDE_END:
            shift = -RELEASE_PREDOCK_M * ease(seconds, RELEASE_START, RELEASE_SLIDE_END)
            return seated + (shift, 0, 0), rotation, 1.0
        blend = ease(seconds, RELEASE_SLIDE_END, RELEASE_END)
        predock = seated - (RELEASE_PREDOCK_M, 0, 0)
        xyz = (1 - blend) * predock + blend * rest_xyz
        wrist_r = Slerp((0, 1), Rotation.from_matrix(np.stack((rotation, rest_r))))(blend).as_matrix()
        return xyz, wrist_r, 1 - blend

    def angles(self, seconds, role, sample):
        robot = self.robots[role]
        all_angles = dict(sample.joints)
        torso = chain_poses(np.eye(4), robot.waist, [all_angles[joint.name] for joint in robot.waist])[-1]
        for side, chain in robot.arms.items():
            xyz, rotation, digit_blend = self.targets(seconds, role, side, sample)
            rest_angles = self.rest[role, side][2]
            if digit_blend == 0:
                arm_angles = rest_angles
            else:
                seed = self.seeds.get((role, side), rest_angles)
                calibrated = np.asarray([self.calibration[side][joint.name] for joint in chain])
                lower, upper = np.asarray([joint.limits for joint in chain]).T

                def residual(angles):
                    wrist = chain_poses(torso, chain, angles)[-1]
                    return np.r_[4 * (wrist[:3, 3] - xyz), (wrist[:3, :3] - rotation).ravel(),
                                 .0006 * (angles - seed)]

                result = least_squares(residual, seed.clip(lower, upper), bounds=(lower, upper), max_nfev=60)
                if np.linalg.norm(result.fun[:12]) > .0025:
                    other = least_squares(residual, calibrated.clip(lower, upper), bounds=(lower, upper), max_nfev=80)
                    if other.cost < result.cost:
                        result = other
                arm_angles = result.x
            self.seeds[role, side] = arm_angles
            all_angles.update((joint.name, float(angle)) for joint, angle in zip(chain, arm_angles))
            for fingers, _, _ in robot.fingers[side]:
                all_angles.update((joint.name, digit_blend * self.calibration[side][joint.name]) for joint in fingers)
        return all_angles


def evaluate(experiment, course, checker, motion, times, root_drop=0.):
    frames, measurements, planned_errors, worsts = [], [], [], []
    names = None
    for seconds in times:
        samples, angles = {}, {}
        error, actual, target, actual_foot, offsets = {}, {}, {}, {}, {}
        support, hold, contact, grasp = {}, {}, {}, {}
        grip_weight = {}
        for role, robot in experiment.robots.items():
            baseline = course.sample(seconds, role)
            if root_drop:
                vertical = np.array((0., 0., root_drop))
                baseline = replace(baseline, robot_root=np.asarray(baseline.robot_root) - vertical,
                                   feet={side: np.asarray(target) - vertical for side, target in baseline.feet.items()})
            baseline = robot.apply(baseline, experiment.time_code)
            named = motion.angles(seconds, role, baseline)
            apply_robot_pose(robot, baseline.robot_root, baseline.robot_yaw, named, experiment.time_code)
            samples[role], angles[role] = baseline, named
            hold[role] = course.grasp_active(seconds, role)
            contact[role] = course.handle_contact(seconds, role)
            support[role] = course.support_at(seconds, role)
            grasp[role] = baseline.grips
        cache = UsdGeom.XformCache(experiment.time_code)
        for role, robot in experiment.robots.items():
            error[role], actual[role], offsets[role] = {}, {}, {}
            target[role], actual_foot[role] = {}, {}
            for side in SIDE_NAMES:
                wrist = _wrist(cache, robot, side)
                point = wrist[:3, :3] @ motion.marker[side] + wrist[:3, 3]
                error[role][side] = float(np.linalg.norm(point - grasp[role][side]))
                actual[role][side] = point
                foot = experiment.stage.GetPrimAtPath(robot.legs[side][-1].child)
                actual_foot[role][side] = np.asarray(cache.GetLocalToWorldTransform(foot))[3, :3]
                xyz, rotation, grip_weight[role] = motion.targets(seconds, role, side, samples[role])
                origin = _rotation(samples[role].robot_yaw) @ xyz + samples[role].robot_root
                rot_world = _rotation(samples[role].robot_yaw) @ rotation
                target[role][side] = origin + rot_world @ motion.marker[side]
                offsets[role][side] = {
                    "wrist_position_error_m": float(np.linalg.norm(wrist[:3, 3] - origin)),
                    "wrist_angle_error_deg": float(np.rad2deg(Rotation.from_matrix(rot_world.T @ wrist[:3, :3])
                                                             .magnitude())),
                }
        owner = samples["Lead"]
        measured = checker.check(seconds, experiment.time_code, owner.box_center, owner.box_yaw,
                                 contact=contact, hold=hold, hand_error_m=error)
        first = {"time_s": float(seconds), "phase": course.phase(seconds), **measured}
        for hand, row in measured["hands"].items():
            pair = row["unexpected"]["collision_pair"]
            if pair is not None:
                worsts.append((float(seconds), hand, row["unexpected"]["collision_distance_m"]))
            if pair is not None and (len(worsts) <= 2 or any(abs(seconds - t) < 1e-8 for t in (AT_S, RELEASE_START))):
                row["worst_forbidden_source_triangle_intersection"] = (
                    checker.geometry.surface_intersection(pair, experiment.time_code, box=owner))
        measurements.append(first)
        planned_errors.append(offsets)
        if names is None:
            names = sorted(angles["Lead"])
        frames.append({
            "time_s": seconds, "phase": course.phase(seconds),
            "joint_angle_rad": [[angles[role][name] for name in names] for role in ROLE_NAMES],
            "root_xyz_m": [samples[role].robot_root for role in ROLE_NAMES],
            "root_yaw_deg": [samples[role].robot_yaw for role in ROLE_NAMES],
            "carton_xyz_m": owner.box_center, "carton_yaw_deg": owner.box_yaw,
            "foot_target_xyz_m": [[samples[role].feet[side] for side in SIDE_NAMES] for role in ROLE_NAMES],
            "foot_actual_xyz_m": [[actual_foot[role][side] for side in SIDE_NAMES] for role in ROLE_NAMES],
            "hand_actual_xyz_m": [[actual[role][side] for side in SIDE_NAMES] for role in ROLE_NAMES],
            "hand_target_xyz_m": [[target[role][side] for side in SIDE_NAMES] for role in ROLE_NAMES],
            "hand_grasp_xyz_m": [[grasp[role][side] for side in SIDE_NAMES] for role in ROLE_NAMES],
            "foot_support": [[support[role][side] for side in SIDE_NAMES] for role in ROLE_NAMES],
            "grip_weight": [grip_weight[role] for role in ROLE_NAMES],
            "grasp_active": [hold[role] for role in ROLE_NAMES], "hand_contact": [contact[role] for role in ROLE_NAMES],
            "sample_pass": measured["passed"],
        })
    values = {key: np.asarray([frame[key] for frame in frames]) for key in frames[0]}
    values.update(role=ROLE_NAMES, side=SIDE_NAMES, joint_name=names,
                  wrist_grasp_marker_m=[[motion.marker[side] for side in SIDE_NAMES] for _ in ROLE_NAMES],
                  joint_interpolation="PCHIP over named joint angles and time_s", carton_size_m=course.box_size,
                  coordinate_frame="USD world, +Z up; m, s, rad; root and box yaw in degree")
    return values, measurements, planned_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solution", type=Path, default=DATA_DIR / "grasp_followup_z.json")
    parser.add_argument("--left-solution", type=Path, default=DATA_DIR / "grasp_followup_left.json")
    parser.add_argument("--startup", type=Path, help="Use the independently checked collision startup arm angles.")
    parser.add_argument("--root-drop-m", type=float, default=0)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "grasp_followup_motion.json")
    parser.add_argument("--samples", type=Path, default=DATA_DIR / "grasp_followup_motion.npz")
    parser.add_argument("--mode", choices=("holds", "windows", "course"), default="holds")
    parser.add_argument("--hz", type=int, default=24)
    parser.add_argument("--summary-only", action="store_true", help="Keep event poses and the first failed frame.")
    args = parser.parse_args()
    experiment = Experiment()
    course = Course(experiment.floor.box_size)
    checker = GraspCheck(experiment.geometry)
    motion = HandMotion(experiment.robots, course, args.solution, args.left_solution, args.startup)
    events = (0., .81, .91, 1.55, 1.65, 1.76, AT_S, 2.95, 3.05, 13.25, 27.9375,
              30.3125, 32.21, 36.80, RELEASE_START, RELEASE_SLIDE_END, RELEASE_END, 42.)
    if args.mode == "holds":
        times = (1.86, 1.90, 2.45, 2.95, 3.05, 13.25, 27.9375, 30.3125, 36.80, RELEASE_START)
    elif args.mode == "windows":
        times = sorted({*events, *(i / args.hz for i in range(3 * args.hz + 1)),
                        *(i / args.hz for i in range(int(36.80 * args.hz), 39 * args.hz + 1))})
    else:
        event_grid = {round(t, 11): t for t in (*events, *course.events)}
        event_grid.update((round(i / args.hz, 11), i / args.hz) for i in range(42 * args.hz + 1))
        times = sorted(event_grid.values())
    values, measurements, target_errors = evaluate(experiment, course, checker, motion, times, args.root_drop_m)
    result = {
        "right_source": args.solution.name, "left_source": args.left_solution.name,
        "comparison": "Changed wrist-local grasp mark and arm/digit trajectory, fixed handle.",
        "root_drop_m": args.root_drop_m, "startup_source": args.startup.name if args.startup else None,
        "mode": args.mode, "hz": args.hz, "approach_slide_m": APPROACH_PREDOCK_M,
        "release_slide_m": RELEASE_PREDOCK_M, "release_slide_end_s": RELEASE_SLIDE_END,
        "wrist_grasp_point_m": {side: value.tolist() for side, value in motion.marker.items()},
        "wrist_rotations_in_root": {side: value.tolist() for side, value in motion.rotation.items()},
        "count_passed": sum(row["passed"] for row in measurements), "count_frames": len(measurements),
        "frame_first_failed": next((row["time_s"] for row in measurements if not row["passed"]), None),
        "requested_vs_actual_wrist_errors": target_errors, "frames": measurements,
    }
    if args.summary_only:
        event_times = {round(t, 11) for t in events}
        retained = [i for i, row in enumerate(measurements)
                    if round(row["time_s"], 11) in event_times or row["time_s"] == result["frame_first_failed"]]
        result["frames"] = [measurements[i] for i in retained]
        result["requested_vs_actual_wrist_errors"] = [target_errors[i] for i in retained]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(args.samples, **values)
    print(f"Saved {args.output}, {args.samples}. Pass {result['count_passed']}/{result['count_frames']}, "
          f"first failure {result['frame_first_failed']}", flush=True)


if __name__ == "__main__":
    main()
