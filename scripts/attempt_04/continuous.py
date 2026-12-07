"""Compare fixed and chronological G1 inverse kinematics on the same course."""

import argparse
from dataclasses import replace
import json
from math import radians
from pathlib import Path
import sys
from tempfile import gettempdir

import numpy as np
from pxr import Usd, UsdPhysics
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares


SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS / "attempt_03") not in sys.path:
    sys.path.append(str(SCRIPTS / "attempt_03"))

from trajectory import Course, ROLES, SIDES
from g1_pose import G1Pose, PALM_CONTACT, axis_matrix, chain_poses, to_usd
from isaac_capture import g1_asset
from motion import Timeline


ROOT = SCRIPTS.parent
OUTPUT = ROOT / "data/attempt_04"
ROLE_NAMES = tuple(ROLES)
SIDE_NAMES = tuple(SIDES)
TRACKING_TOLERANCE_M = 0.002
GROUND_TOLERANCE_M = 0.002
CONTROL_PERIOD_S = 1 / 120
ACCEL_RAMP_S = 0.10
JUMP_RAD = radians(20)
FLOOR_SPHERE_CENTERS = np.array([(x, y, -.031) for x in (-.020, .120) for y in (-.026, .026)])
FLOOR_SPHERE_RADIUS_M = .005
WINDOWS = {"grasp": (.81, 1.86), "release": (37.90, 38.65)}


def foot_sole_height(foot_xyz, foot_rotation):
    """Lowest PhysX support sphere relative to the USD ground plane."""
    return (np.asarray(foot_xyz)[..., 2] +
            np.min(np.asarray(foot_rotation)[..., 2, :] @ FLOOR_SPHERE_CENTERS.T, axis=-1) -
            FLOOR_SPHERE_RADIUS_M)


def joint_limits(robot, joint_names):
    """Read position and velocity limits in SI units and derive experiment acceleration limits."""
    body = robot.stage.GetPrimAtPath(robot.asset_path)
    joints = {prim.GetName(): prim for prim in Usd.PrimRange(body) if prim.IsA(UsdPhysics.RevoluteJoint)}
    ordered = [joints[name] for name in joint_names]
    positions = np.deg2rad([[UsdPhysics.RevoluteJoint(prim).GetLowerLimitAttr().Get(),
                            UsdPhysics.RevoluteJoint(prim).GetUpperLimitAttr().Get()] for prim in ordered])
    velocities = np.deg2rad([prim.GetAttribute("physxJoint:maxJointVelocity").Get() for prim in ordered])
    return positions, velocities, velocities / ACCEL_RAMP_S


class GroundedCourse(Course):
    """Test lowering the scheduled ankle targets while keeping the carton and root trajectories."""

    def __init__(self, *args, ankle_lowering_m=.003, **kwargs):
        super().__init__(*args, **kwargs)
        self.ankle_lowering_m = ankle_lowering_m

    def sample(self, seconds, role):
        sample = super().sample(seconds, role)
        feet = {side: (x, y, z - self.ankle_lowering_m) for side, (x, y, z) in sample.feet.items()}
        return replace(sample, feet=feet)


def wrist_contact_point(marker_callback, sample, side):
    """Resolve the point to transform from the terminal wrist frame, in metres."""
    selected = marker_callback(sample, side) if marker_callback is not None else None
    marker = PALM_CONTACT if selected is None else np.asarray(selected, dtype=float)
    if marker.shape != (3,) or not np.isfinite(marker).all():
        raise ValueError(f"Expected a finite wrist-local contact point for {side}")
    return marker


class ContinuousG1Pose(G1Pose):
    """Track the arm IK branch chronologically while reusing stock leg and finger logic."""

    def __init__(self, stage, asset_path, prim_path="/World/G1", *, continuity_weight=0.0,
                 palm_marker=None, palm_axes=None, finger_angles=None,
                 palm_orientation_weight=None, initial_arm_seeds=None):
        """Configure a wrist-local marker, root-local X/Z axes, named digit angles and optional arm seeds.

        Each callback accepts (sample, side). Seeds map sides to arm-chain angles in radians.
        An explicit orientation weight applies to both custom axis residuals at every sample.
        """
        super().__init__(stage, asset_path, prim_path)
        self.continuity_weight = continuity_weight
        self.palm_marker = palm_marker
        self.palm_axes = palm_axes
        self.finger_angles = finger_angles
        self.palm_orientation_weight = palm_orientation_weight
        self.initial_arm_seeds = {}
        for side, angles in (initial_arm_seeds or {}).items():
            if side not in self.arms:
                raise ValueError(f"Unknown initial arm seed side {side}")
            limits = np.asarray([joint.limits for joint in self.arms[side]])
            seed = np.asarray(angles, dtype=float)
            if (seed.shape != (len(limits),) or not np.isfinite(seed).all()
                    or np.any(seed < limits[:, 0]) or np.any(seed > limits[:, 1])):
                raise ValueError(f"Initial {side} arm seed must match the chain and its joint limits")
            self.initial_arm_seeds[side] = seed.copy()
        self._previous = {}
        self._last_time = None
        self._sample = None

    def apply(self, sample, time_code):
        if self._last_time is not None and sample.seconds <= self._last_time:
            raise ValueError("Continuous arm IK requires strictly increasing sample times")
        self._sample = sample
        self._markers = {side: wrist_contact_point(self.palm_marker, sample, side) for side in self.arms}
        result = super().apply(sample, time_code)
        if self.finger_angles:
            self._set_fingers(result, time_code)
        if self.palm_marker is not None:
            rotation = axis_matrix(2, radians(sample.robot_yaw))[:3, :3]
            for side, sign in SIDES.items():
                wrist = np.asarray(self.body_motion[self.arms[side][-1].child].Get(time_code)).T
                actual = wrist[:3, 3] + wrist[:3, :3] @ self._markers[side]
                goal = rotation.T @ (sample.grips[side] - sample.robot_root)
                relaxed = np.array((.14, sign * .19, -.046))
                target = (1 - sample.grip_weight) * relaxed + sample.grip_weight * goal
                result.wrist_errors[side] = float(np.linalg.norm(actual - target))
        self._last_time = sample.seconds
        return result

    def _set_fingers(self, sample, time_code):
        for side, fingers in self.fingers.items():
            angles_by_name = self.finger_angles(sample, side)
            if angles_by_name is None:
                continue
            for chain, ops, _ in fingers:
                angles = [angles_by_name.get(joint.name, sample.joints[joint.name]) for joint in chain]
                angles = np.clip(angles, *np.array([joint.limits for joint in chain]).T)
                for joint, op, pose, angle in zip(chain, ops, chain_poses(np.eye(4), chain, angles), angles):
                    op.Set(to_usd(pose), time_code)
                    sample.joints[joint.name] = float(angle)

    def _arm_angles(self, side, palm_target, contact_weight, waist_pitch):
        previous = self._previous.get(side)
        chain = self.arms[side]
        target = np.asarray(palm_target)
        torso = chain_poses(np.eye(4), self.waist, (0, 0, waist_pitch))[-1]
        sign = SIDES[side]
        rest = np.array((-.38, sign * .12, 0.0, .47, -sign * .08, -.16, 0.0))
        lower, upper = np.array([joint.limits for joint in chain]).T
        axes = self.palm_axes(self._sample, side) if self.palm_axes else None
        palm_x, palm_z = axes if axes is not None else ((1, 0, 0), (0, -sign * .86, .51))
        marker = self._markers[side]
        initial = self.initial_arm_seeds.get(side)
        key = (palm_target, contact_weight, waist_pitch, tuple(palm_x), tuple(palm_z), tuple(marker))
        if previous is not None and previous[0] == key:
            return previous[1]
        if previous is None and axes is None and initial is None and np.array_equal(marker, PALM_CONTACT):
            result = super()._arm_angles(side, palm_target, contact_weight, waist_pitch)
        else:
            seed = previous[1] if previous is not None else (initial if initial is not None else rest)
            x_weight, z_weight = .025 + .075 * contact_weight, .04 * contact_weight
            if axes is not None and self.palm_orientation_weight is not None:
                x_weight = z_weight = self.palm_orientation_weight

            def residual(angles):
                poses = chain_poses(torso, chain, angles)
                wrist = poses[-1]
                palm = wrist[:3, 3] + wrist[:3, :3] @ marker
                elbow_out = max(0.0, sign * poses[3][1, 3] - .226)
                return np.concatenate((
                    palm - target,
                    x_weight * (wrist[:3, 0] - palm_x),
                    z_weight * (wrist[:3, 2] - palm_z),
                    (.25 * elbow_out,),
                    .003 * (angles - rest),
                    self.continuity_weight * (angles - seed),
                ))

            result = least_squares(residual, seed, bounds=(lower, upper), ftol=2e-5, max_nfev=40).x
        self._previous[side] = key, result
        return result


def _make_robots(kind, weight, robot_options=None):
    stage = Usd.Stage.CreateInMemory()
    if kind == "fixed":
        return {role: G1Pose(stage, g1_asset(), f"/World/G1_{role}") for role in ROLES}
    options = robot_options or {}
    return {role: ContinuousG1Pose(stage, g1_asset(), f"/World/G1_{role}", continuity_weight=weight,
                                  **options.get(role, {})) for role in ROLES}


def _joint_names(robot):
    chains = [robot.waist, *robot.arms.values(), *robot.legs.values()]
    chains += [chain for fingers in robot.fingers.values() for chain, _, _ in fingers]
    return sorted(joint.name for chain in chains for joint in chain)


def _landmarks(robot, sample, joints, palm_marker=None):
    rotation = axis_matrix(2, radians(sample.robot_yaw))[:3, :3]
    torso = chain_poses(np.eye(4), robot.waist, [joints[j.name] for j in robot.waist])[-1]
    hand, foot, height = [], [], []
    for side in SIDES:
        arm, leg = robot.arms[side], robot.legs[side]
        wrist = chain_poses(torso, arm, [joints[j.name] for j in arm])[-1]
        ankle = chain_poses(np.eye(4), leg, [joints[j.name] for j in leg])[-1]
        marker = wrist_contact_point(palm_marker, sample, side)
        hand.append(rotation @ (wrist[:3, 3] + wrist[:3, :3] @ marker) + sample.robot_root)
        foot.append(rotation @ ankle[:3, 3] + sample.robot_root)
        height.append(foot_sole_height(foot[-1], rotation @ ankle[:3, :3]))
    return hand, foot, height


def _solve(course, times, kind, weight, robot_options=None):
    robots = _make_robots(kind, weight, robot_options)
    robot = robots[ROLE_NAMES[0]]
    names = _joint_names(robot)
    code = Usd.TimeCode.Default()
    angles = []
    for t in times:
        poses = [instance.apply(course.sample(t, role), code) for role, instance in robots.items()]
        angles.append([[pose.joints[name] for name in names] for pose in poses])
    return names, joint_limits(robot, names), np.asarray(angles)


def solve_continuous(course, times, *, continuity_weight=.08, robot_options=None):
    """Run chronological IK with per-role options for ContinuousG1Pose."""
    return _solve(course, times, "warm", continuity_weight, robot_options)


def _read_motion(course, times, names, angles, *, palm_markers=None):
    stage = Usd.Stage.CreateInMemory()
    robot = G1Pose(stage, g1_asset())
    markers = palm_markers or {}
    hands, feet, soles, holds, supports, hand_targets, foot_targets = ([] for _ in range(7))
    for t, rows in zip(times, angles):
        poses = [course.sample(t, role) for role in ROLE_NAMES]
        landmarks = [_landmarks(robot, pose, dict(zip(names, row)), markers.get(role))
                     for role, pose, row in zip(ROLE_NAMES, poses, rows)]
        hand, foot, sole = zip(*landmarks)
        hands.append(hand)
        feet.append(foot)
        soles.append(sole)
        holds.append([course.grasp_active(t, role) for role in ROLE_NAMES])
        supports.append([[course.support_at(t, role)[side] for side in SIDES] for role in ROLE_NAMES])
        hand_targets.append([[pose.grips[side] for side in SIDES] for pose in poses])
        foot_targets.append([[pose.feet[side] for side in SIDES] for pose in poses])
    return dict(zip(("joint_angle_rad", "hand_actual_xyz_m", "foot_actual_xyz_m", "foot_sole_height_m",
                     "grasp_active", "foot_support", "hand_grasp_xyz_m", "foot_target_xyz_m"),
                    map(np.asarray, (angles, hands, feet, soles, holds, supports, hand_targets, foot_targets))))


def derivatives(times, angles):
    dt = np.diff(times)
    if np.any(dt <= 0):
        raise ValueError("Derivative samples must have strictly increasing times")
    velocity = np.diff(angles, axis=0) / dt[:, None, None]
    acceleration = np.diff(velocity, axis=0) / ((dt[1:] + dt[:-1]) / 2)[:, None, None]
    return velocity, acceleration


def _record(times, values, labels, part, offset, course):
    i, r, j = part
    time = times[i + offset]
    return {"value": float(values[part]), "time_s": float(time),
            "interval_s": [float(times[i]), float(time)], "phase": course.phase(time),
            "role": ROLE_NAMES[r], "part": labels[j]}


def _excess_statistics(times, values, limits, names, offset, course):
    indices = np.argwhere(values > limits + 1e-12)
    peak = np.unravel_index(values.argmax(), values.shape)
    exceedances = []
    for r, j in sorted({(r, j) for _, r, j in indices}):
        offending = indices[(indices[:, 1] == r) & (indices[:, 2] == j), 0]
        runs = np.split(offending, np.flatnonzero(np.diff(offending) != 1) + 1)
        for run in runs:
            worst = (run[np.argmax(values[run, r, j])], r, j)
            exceedances.append({
                "range_s": [float(times[run[0]]), float(times[run[-1] + offset])],
                "samples_or_intervals": len(run),
                "peak": _record(times, values, names, worst, offset, course),
                "limit": float(np.broadcast_to(limits, values.shape)[worst]),
            })
    return {"peak": _record(times, values, names, peak, offset, course),
            "intervals_over_limit": len(np.unique(indices[:, 0])),
            "first_over_limit": (_record(times, values, names, tuple(indices[0]), offset, course)
                                 if len(indices) else None),
            "exceedance_ranges": sorted(exceedances, key=lambda item: item["range_s"])}


def _support_drift(feet, support):
    anchor, previous = feet[0].copy(), np.zeros_like(support[0])
    drift = []
    for foot, supported in zip(feet, support):
        began = supported & ~previous
        anchor[began] = foot[began]
        drift.append(np.where(supported, np.linalg.norm(foot - anchor, axis=-1), 0))
        previous = supported
    return np.array(drift)


def _summary(course, times, names, limits, motion):
    bounds, velocity_limit, acceleration_limit = limits
    angles = motion["joint_angle_rad"]
    velocity, acceleration = derivatives(times, angles)
    support = motion["foot_support"]
    heights = motion["foot_sole_height_m"]
    position_excess = np.maximum(0, np.maximum(bounds[:, 0] - angles, angles - bounds[:, 1]))
    hand_error = np.linalg.norm(motion["hand_actual_xyz_m"] - motion["hand_grasp_xyz_m"], axis=-1)
    hand_error = np.where(motion["grasp_active"][:, :, None], hand_error, 0)
    foot = motion["foot_actual_xyz_m"]
    foot_error = np.linalg.norm(foot - motion["foot_target_xyz_m"], axis=-1)
    drift = _support_drift(foot, support)
    stats = {"hand_grasp_error_m": (hand_error, TRACKING_TOLERANCE_M),
             "foot_target_error_m": (foot_error, TRACKING_TOLERANCE_M),
             "foot_support_drift_m": (drift, TRACKING_TOLERANCE_M),
             "foot_support_absolute_height_m": (np.where(support, np.abs(heights), 0), GROUND_TOLERANCE_M),
             "foot_ground_penetration_m": (np.maximum(0, -heights), GROUND_TOLERANCE_M)}
    return {
        "sample_count": len(times),
        "start_s": float(times[0]),
        "end_s": float(times[-1]),
        "min_step_s": float(np.min(np.diff(times))),
        "max_step_s": float(np.max(np.diff(times))),
        **{key: _excess_statistics(times, values, limit, SIDE_NAMES, 0, course)
           for key, (values, limit) in stats.items()},
        "joint_limit_excess_rad": _excess_statistics(times, position_excess, 1e-7, names, 0, course),
        "joint_step_rad": _excess_statistics(times, np.abs(np.diff(angles, axis=0)), JUMP_RAD, names, 1, course),
        "joint_speed_rad_s": _excess_statistics(times, np.abs(velocity), velocity_limit, names, 1, course),
        "joint_acceleration_rad_s2": _excess_statistics(times, np.abs(acceleration), acceleration_limit,
                                                       names, 2, course),
    }


def _phase_joint_peaks(course, times, angles):
    delta = np.abs(np.diff(angles, axis=0))
    velocity, acceleration = derivatives(times, angles)
    labels = list(dict.fromkeys(course.phase(t) for t in times))
    bundle = {"peak_phase": labels}
    for key, metric, offset in (("joint_step_rad", delta, 1),
                                ("joint_speed_rad_s", np.abs(velocity), 1),
                                ("joint_acceleration_rad_s2", np.abs(acceleration), 2)):
        phases = np.asarray([course.phase(t) for t in times[offset:]])
        values, peak_times = [], []
        for label in labels:
            indices = np.flatnonzero(phases == label)
            if len(indices):
                maxima = indices[np.argmax(metric[indices], axis=0)]
                value = np.take_along_axis(metric, maxima[None], axis=0)[0]
                values.append(value)
                peak_times.append(times[maxima + offset])
            else:
                values.append(np.full(metric.shape[1:], np.nan))
                peak_times.append(np.full(metric.shape[1:], np.nan))
        bundle[f"peak_{key}"] = np.asarray(values)
        bundle[f"peak_{key}_time_s"] = np.asarray(peak_times)
    return bundle


def _save(output, samples, evidence, arrays):
    output.parent.mkdir(parents=True, exist_ok=True)
    samples.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(samples, **arrays)
    with np.load(samples, allow_pickle=False) as readback:
        if set(readback.files) != set(arrays) or any(
                not np.array_equal(readback[key], val, equal_nan=np.asarray(val).dtype.kind == "f")
                for key, val in arrays.items()):
            raise ValueError("Saved continuous IK comparison does not match the generated samples")
    evidence["npz_readback_equal"] = True
    output.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _full_course(course, source_times, args):
    native_times = np.arange(round(course.duration / CONTROL_PERIOD_S) + 1) * CONTROL_PERIOD_S
    names, limits, angles = _solve(course, native_times, "control_grounded", args.control_weight)
    print(f"Full course: solved {len(native_times)} poses, reconstructing named FK", flush=True)
    interpolate = PchipInterpolator(native_times, angles, axis=0)
    arrays = {"joint_name": names, "time_s": native_times, "role": ROLE_NAMES, "side": SIDE_NAMES,
              "phase": [course.phase(t) for t in native_times]}
    samples = [[course.sample(t, role) for role in ROLE_NAMES] for t in native_times]
    arrays["root_xyz_m"] = [[sample.robot_root for sample in pair] for pair in samples]
    arrays["root_yaw_deg"] = [[sample.robot_yaw for sample in pair] for pair in samples]
    arrays["carton_xyz_m"], arrays["carton_yaw_deg"] = zip(*(course.carton(t) for t in native_times))
    arrays["carton_size_m"] = course.box_size
    arrays["grip_weight"] = [[sample.grip_weight for sample in pair] for pair in samples]
    evidence = _method_evidence(args, names, limits)
    evidence["scope"] = "Full-course kinematics only; collision and grasp geometry have separate verification"
    for grid, times in (("native", native_times), ("archive", source_times)):
        motion = _read_motion(course, times, names, interpolate(times))
        summary = _summary(course, times, names, limits, motion)
        for record in summary.values():
            if isinstance(record, dict):
                record.pop("exceedance_ranges")
        evidence[grid] = summary
        if grid == "native":
            arrays.update(motion)
            arrays.update(_phase_joint_peaks(course, times, motion["joint_angle_rad"]))
    _save(args.output or OUTPUT / "continuous_course_validation.json",
          args.samples or Path(gettempdir()) / "isaac-attempt04-continuous-course.npz", evidence, arrays)
    print("Full-course kinematics written and read back", flush=True)


def _method_evidence(args, names, limits):
    bounds, velocities, accelerations = limits
    return {"course": "Attempt 03 candidate with unchanged carton, root, waist and finger timing",
            "velocity_source": "Composed stock USD physxJoint:maxJointVelocity, degrees/s converted to rad/s",
            "acceleration_source": f"Experiment assumption of {ACCEL_RAMP_S:.2f} s from rest to the speed limit",
            "control_period_s": CONTROL_PERIOD_S,
            "support_ground_tolerance_m": GROUND_TOLERANCE_M,
            "support_height_shape": "Stock PhysX ankle-roll foot spheres, radius 5 mm",
            "tracking_tolerance_m": TRACKING_TOLERANCE_M,
            "continuity_weight_m_per_rad": args.continuity_weight,
            "control_weight_m_per_rad": args.control_weight,
            "control_interpolation": "120 Hz solve and shape-preserving piecewise cubic joint interpolation",
            "control_grounded_ankle_lowering_m": args.ankle_lowering_m,
            "limits": {name: {"position_rad": bound.tolist(), "velocity_rad_s": speed,
                              "acceleration_rad_s2": accel}
                       for name, bound, speed, accel in zip(names, bounds, velocities, accelerations)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continuity-weight", type=float, default=0.02,
                        help="Metre/radian residual weight for the irregular-grid comparison")
    parser.add_argument("--control-weight", type=float, default=0.08,
                        help="Metre/radian residual weight for the control-grid comparison")
    parser.add_argument("--ankle-lowering-m", type=float, default=.003)
    parser.add_argument("--full", action="store_true", help="Follow the grounded branch through the whole course")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--samples", type=Path)
    args = parser.parse_args()
    box_size = Timeline().box_size
    course = Course(box_size)
    grounded_course = GroundedCourse(box_size, ankle_lowering_m=args.ankle_lowering_m)
    source_path = ROOT / "data/attempt_03/reference_motion.npz"
    output, arrays = {}, {}
    with np.load(source_path, allow_pickle=False) as source:
        source_times = source["time_s"]
        if args.full:
            _full_course(grounded_course, source_times, args)
            return
        names = source["joint_name"].tolist()
        for label, (start, end) in WINDOWS.items():
            first = max(0, int(np.searchsorted(source_times, start)) - 1)
            last = int(np.searchsorted(source_times, end, side="right"))
            ids = np.arange(first, min(last + 1, len(source_times)))
            times = source_times[ids]
            arrays[f"{label}_time_s"] = times
            results = output[label] = {}
            for kind, weight in (("fixed", 0), ("warm", 0), ("regularized", args.continuity_weight)):
                solved_names, limits, angles = _solve(course, times, kind, weight)
                if solved_names != names:
                    raise ValueError("Joint names differ from the archived reference")
                motion = _read_motion(course, times, names, angles)
                for key, value in motion.items():
                    arrays[f"{label}_{kind}_{key}"] = value
                results[kind] = _summary(course, times, names, limits, motion)
                if kind == "fixed":
                    delta = np.max(np.abs(angles - source["joint_angle_rad"][ids]))
                    results[kind]["max_joint_angle_difference_vs_archive_rad"] = float(delta)

            lo = int(np.ceil((times[0] + 1e-10) / CONTROL_PERIOD_S))
            hi = int(np.floor((times[-1] - 1e-10) / CONTROL_PERIOD_S))
            native_times = np.r_[times[0], np.arange(lo, hi + 1) * CONTROL_PERIOD_S, times[-1]]
            arrays[f"{label}_control_time_s"] = native_times
            for kind, test_course in (("control", course), ("control_grounded", grounded_course)):
                solved_names, limits, angles = _solve(test_course, native_times, kind, args.control_weight)
                if solved_names != names:
                    raise ValueError("Joint names differ from the archived reference")
                interpolate = PchipInterpolator(native_times, angles, axis=0)
                for grid, grid_times in (("native", native_times), ("archive", times)):
                    motion = _read_motion(test_course, grid_times, names, interpolate(grid_times))
                    for key, value in motion.items():
                        arrays[f"{label}_{kind}_{grid}_{key}"] = value
                    results[f"{kind}_{grid}"] = _summary(test_course, grid_times, names, limits, motion)
            print(f"{label}: " + ", ".join(
                f"{key}={result['joint_step_rad']['intervals_over_limit']} jumps" for key, result in results.items()),
                flush=True)
    arrays.update(joint_name=names, role=ROLE_NAMES, side=SIDE_NAMES)
    evidence = _method_evidence(args, names, limits)
    evidence["windows"] = output
    _save(args.output or OUTPUT / "continuous_validation.json",
          args.samples or OUTPUT / "continuous_windows.npz", evidence, arrays)


if __name__ == "__main__":
    main()
