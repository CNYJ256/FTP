"""Read saved dual-G1 motion and check forward kinematics on three time grids."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib.metadata import version
import json
from math import isclose, isfinite
from pathlib import Path
import sys

import numpy as np
from pxr import Usd

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS / "attempt_03"))

from run import (DENSE_PHASES, FPS, GEOMETRY_STEP_DEG, GEOMETRY_STEP_M, ROLE_NAMES,
                 SIDE_NAMES, Experiment, Frame, motion_metrics, summarize, terminal)
from g1_pose import PALM_CONTACT, axis_matrix
from continuous import FLOOR_SPHERE_CENTERS
from continuous_followup import RetimedCourse, control_grid
from replay import apply_robot_pose
from trajectory import Course


REPO = SCRIPTS.parent
ARCHIVE = REPO / "data/attempt_03/reference_motion.npz"
OUTPUT = REPO / "data/attempt_04"
CONTROL_HZ = 120
TRACKING_TOLERANCE_M = 0.002
SOLE_TOLERANCE_M = 0.002
SOLE_CENTER = FLOOR_SPHERE_CENTERS.mean(axis=0)
JUMP_TOLERANCE_RAD = float(np.deg2rad(20))
POSE_FIELDS = {
    "root_xyz_m": (2, 3), "root_yaw_deg": (2,), "joint_angle_rad": (2, 43),
    "carton_xyz_m": (3,), "carton_yaw_deg": (),
    "hand_target_xyz_m": (2, 2, 3), "hand_grasp_xyz_m": (2, 2, 3),
    "foot_target_xyz_m": (2, 2, 3), "hand_actual_xyz_m": (2, 2, 3),
    "foot_actual_xyz_m": (2, 2, 3), "grip_weight": (2,),
    "grasp_active": (2,), "foot_support": (2, 2),
}
INTERPOLATED = (
    "root_xyz_m", "root_yaw_deg", "joint_angle_rad", "carton_xyz_m", "carton_yaw_deg",
    "hand_target_xyz_m", "hand_grasp_xyz_m", "foot_target_xyz_m", "grip_weight",
)


@dataclass
class MeasuredFrame(Frame):
    sole_center_xy_m: np.ndarray


def joint_names(robot):
    chains = [robot.waist, *robot.arms.values(), *robot.legs.values()]
    chains.extend(chain for fingers in robot.fingers.values() for chain, _, _ in fingers)
    return sorted(joint.name for chain in chains for joint in chain)


def names_in_order(stored, expected):
    names = list(stored)
    if sorted(names) != sorted(expected):
        raise ValueError(f"Expected names {list(expected)} and found {names}")
    return [names.index(name) for name in expected]


def read_motion(path, names, course):
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    times = data["time_s"]
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all() or times[0] != 0
            or not isclose(times[-1], course.duration, rel_tol=0, abs_tol=1e-9)
            or np.any(np.diff(times) <= 0)):
        raise ValueError(f"Expected finite, strictly increasing timestamps on the 0–{course.duration:g} s course.")
    roles = names_in_order(data["role"], ROLE_NAMES)
    sides = names_in_order(data["side"], SIDE_NAMES)
    joints = names_in_order(data["joint_name"], names)
    for field, dimensions in POSE_FIELDS.items():
        values = data[field]
        if values.shape != (len(times), *dimensions) or not np.isfinite(values).all():
            raise ValueError(f"Invalid shape or non-finite values for {field}")
        if field.startswith(("root_", "joint_", "hand_", "foot_", "grip_", "grasp_")):
            values = values[:, roles]
        if field.startswith(("hand_", "foot_")):
            values = values[:, :, sides]
        if field == "joint_angle_rad":
            values = values[:, :, joints]
        data[field] = values
    if data["phase"].shape != times.shape:
        raise ValueError("Phase and time counts differ")
    if "event_time_s" in data:
        events = data["event_time_s"]
        if events.ndim != 1 or not np.isfinite(events).all() or np.any(events < 0) or np.any(events > times[-1] + 1e-9):
            raise ValueError("Invalid source event times")
    if not np.allclose(data["carton_size_m"], course.box_size, atol=1e-9, rtol=0):
        raise ValueError("Reference changes the carton dimensions")
    data["joint_interpolation"] = str(data.get("joint_interpolation", "linear"))
    if data["joint_interpolation"] not in ("linear", "PCHIP over named joint angles and time_s"):
        raise ValueError(f"Unsupported joint interpolation: {data['joint_interpolation']}")
    if "wrist_grasp_marker_m" in data:
        markers = data["wrist_grasp_marker_m"]
        if markers.shape != (len(roles), len(sides), 3) or not np.isfinite(markers).all():
            raise ValueError("Expected one finite wrist-local grasp marker per hand")
        data["wrist_grasp_marker_m"] = markers[roles][:, sides]
    data.update(role=np.asarray(ROLE_NAMES), side=np.asarray(SIDE_NAMES), joint_name=np.asarray(names))
    return data


def rows_at(data, times):
    source = data["time_s"]
    if np.array_equal(source, times):
        return {name: data[name] for name in INTERPOLATED}
    rows = {}
    for field in INTERPOLATED:
        values = data[field]
        if field == "joint_angle_rad" and data["joint_interpolation"].startswith("PCHIP"):
            from scipy.interpolate import PchipInterpolator

            rows[field] = PchipInterpolator(source, values, axis=0)(times)
            continue
        if field.endswith("_yaw_deg"):
            values = np.rad2deg(np.unwrap(np.deg2rad(values), axis=0))
        columns = values.reshape(len(source), -1).T
        rows[field] = np.stack([np.interp(times, source, col) for col in columns], axis=1)
        rows[field] = rows[field].reshape(len(times), *values.shape[1:])
    return rows


def time_grids(data, course, control_hz, contact_check_hz=None):
    coarse = control_grid(course.duration, FPS)
    control = control_grid(course.duration, control_hz)
    native = data["time_s"]
    lookup = {round(float(t), 11): float(t) for t in native}

    def add(times):
        return {lookup.setdefault(round(float(t), 11), float(t)) for t in times}

    dense = add((*native, *coarse, *course.events, *data.get("event_time_s", ())))
    rows = rows_at(data, coarse)
    xyz = np.column_stack((rows["carton_xyz_m"][:, None], rows["root_xyz_m"]))
    yaw = np.column_stack((rows["carton_yaw_deg"], rows["root_yaw_deg"]))
    displacement = np.linalg.norm(np.diff(xyz, axis=0), axis=-1).max(axis=1)
    angle = np.abs(np.rad2deg(np.diff(np.unwrap(np.deg2rad(yaw), axis=0), axis=0))).max(axis=1)
    for i, (start, end) in enumerate(zip(coarse, coarse[1:])):
        phase = {course.phase(start), course.phase(end)}
        subdivisions = max(2 if phase & DENSE_PHASES else 1,
                           int(np.ceil(displacement[i] / GEOMETRY_STEP_M)),
                           int(np.ceil(angle[i] / GEOMETRY_STEP_DEG)))
        dense.update(add(np.linspace(start, end, subdivisions + 1)[1:-1]))
    if contact_check_hz:
        # Preserve a finer physical clock during approach, closing and retraction.
        for start, end in ((.81, 1.9), (37.9, 38.95)):
            lo, hi = np.asarray((start, end)) * course.scale * contact_check_hz
            dense.update(add(np.arange(np.ceil(lo), np.floor(hi) + 1) / contact_check_hz))
    return {"native": set(native), "coarse_24hz": add(coarse), "refined": dense, "control": add(control)}


def check_frame(exp, course, grasp, sole_height, t, row, markers=None):
    center, yaw = row["carton_xyz_m"], float(row["carton_yaw_deg"])
    root, root_yaw, angles = (row[name] for name in ("root_xyz_m", "root_yaw_deg", "joint_angle_rad"))
    support = {role: course.support_at(t, role) for role in ROLE_NAMES}
    contact = {role: course.handle_contact(t, role) for role in ROLE_NAMES}
    hold = {role: course.grasp_active(t, role) for role in ROLE_NAMES}
    hand_actual, foot_actual = np.empty((2, 2, 3)), np.empty((2, 2, 3))
    sole, foot_yaw = np.empty((2, 2)), np.empty((2, 2))
    sole_centers = np.empty((2, 2, 2))
    samples = {}
    for r, role in enumerate(ROLE_NAMES):
        robot = exp.robots[role]
        by_name = dict(zip(exp.joints, angles[r]))
        samples[role] = replace(course.sample(t, role), box_center=center, box_yaw=yaw, joints=by_name)
        apply_robot_pose(robot, root[r], root_yaw[r], by_name, exp.time_code)
        rotation = axis_matrix(2, np.deg2rad(root_yaw[r]))[:3, :3]
        for s, side in enumerate(SIDE_NAMES):
            wrist = np.asarray(robot.body_motion[robot.arms[side][-1].child].Get(exp.time_code)).T
            ankle = np.asarray(robot.body_motion[robot.legs[side][-1].child].Get(exp.time_code)).T
            marker = PALM_CONTACT if markers is None else markers[r, s]
            hand_actual[r, s] = rotation @ (wrist[:3, 3] + wrist[:3, :3] @ marker) + root[r]
            foot_actual[r, s] = rotation @ ankle[:3, 3] + root[r]
            foot_rotation = rotation @ ankle[:3, :3]
            sole[r, s] = sole_height(foot_actual[r, s], foot_rotation)
            foot_yaw[r, s] = np.arctan2(foot_rotation[1, 0], foot_rotation[0, 0])
            sole_centers[r, s] = (foot_actual[r, s] + foot_rotation @ SOLE_CENTER)[:2]
    geometry = exp.geometry.check(exp.time_code, samples, allow_grip=contact, support_feet=support,
                                  allow_box_floor=center[2] - course.box_size[2] / 2 <= 1e-9)
    errors = np.linalg.norm(hand_actual - row["hand_grasp_xyz_m"], axis=-1)
    hand_error = {role: dict(zip(SIDE_NAMES, errors[r])) for r, role in enumerate(ROLE_NAMES)}
    grip = grasp.check(course.original_time(t), exp.time_code, center, yaw,
                       contact=contact, hold=hold, hand_error_m=hand_error)
    frame = MeasuredFrame(
        t, course.phase(t), center, yaw, root, root_yaw, angles, row["grip_weight"],
        np.array(list(hold.values())), np.array([[support[r][s] for s in SIDE_NAMES] for r in ROLE_NAMES]),
        row["hand_target_xyz_m"], row["hand_grasp_xyz_m"], row["foot_target_xyz_m"], hand_actual, foot_actual,
        geometry, {name: np.array(points) for name, points in exp.geometry.bounds.items()}, sole_centers,
    )
    return frame, sole, foot_yaw, grip


def finite_differences(frames):
    times = np.asarray([frame.time for frame in frames])
    dt = np.diff(times)
    midpoint = times[:-1] + dt / 2
    angles = np.stack([frame.angles for frame in frames])
    velocity = np.diff(angles, axis=0) / dt[:, None, None]
    acceleration = np.diff(velocity, axis=0) / np.diff(midpoint)[:, None, None]
    return velocity, acceleration, times, midpoint


def rate_summary(key, values, times, first_index, limit, frames, joints, mask):
    absolute = np.abs(values)
    exceed = np.argwhere(absolute > limit)

    def record(index):
        i, role, joint = index
        return {
            "check": key, "value": float(values[i, role, joint]), "limit": float(limit[joint]),
            "time_s": float(times[i + first_index]), "interval_s": [float(times[i]), float(times[i + first_index])],
            "phase": frames[i + first_index].phase, "role": ROLE_NAMES[role], "part": joints[joint],
        }

    bad = np.unique(exceed[:, 0])
    mask[bad + first_index] = False
    return {
        "peak": record(np.unravel_index(absolute.argmax(), absolute.shape)),
        "exceeded_intervals": len(bad),
        "first_failure": record(exceed[0]) if len(exceed) else None,
    }


def measure_stance(frames, support, foot_yaw):
    """Measure a footprint center when flat and a projected ankle pivot during planned turns."""
    centers = np.stack([frame.sole_center_xy_m for frame in frames])
    ankles = np.stack([frame.foot_actual[:, :, :2] for frame in frames])
    planned_yaw = np.unwrap(np.deg2rad(np.stack([frame.root_yaw for frame in frames])), axis=0)
    yaw = np.unwrap(np.stack(foot_yaw), axis=0)
    flat_drift, pivot_drift, yaw_change = (np.zeros(support.shape) for _ in range(3))
    for r, s in np.ndindex(support.shape[1:]):
        edges = np.flatnonzero(np.diff(np.r_[False, support[:, r, s], False]))
        for start, end in edges.reshape(-1, 2):
            section = slice(start, end)
            yaw_change[section, r, s] = yaw[section, r, s] - yaw[start, r, s]
            if np.ptp(planned_yaw[section, r]) <= 1e-7:
                flat_drift[section, r, s] = np.linalg.norm(centers[section, r, s] - centers[start, r, s], axis=-1)
            else:
                pivot_drift[section, r, s] = np.linalg.norm(ankles[section, r, s] - ankles[start, r, s], axis=-1)
    return flat_drift, pivot_drift, yaw_change


def inspect_grid(exp, course, checked, velocity_limit, acceleration_limit):
    frames, sole, yaw, grip = zip(*checked)
    sole = np.stack(sole)
    tolerances = {
        "hand_error_m": TRACKING_TOLERANCE_M, "foot_error_m": TRACKING_TOLERANCE_M,
        "support_drift_m": TRACKING_TOLERANCE_M, "joint_delta_rad": JUMP_TOLERANCE_RAD,
        "joint_limit_excess_rad": 1e-7,
    }
    result, mask = summarize(exp, frames, tolerances)
    metric = motion_metrics(frames, exp.limits)
    velocity, acceleration, times, midpoint = finite_differences(frames)
    result["kinematics"].pop("joint_rate_rad_s")
    rates = {
        "velocity_rad_s": rate_summary("velocity_rad_s", velocity, times, 1, velocity_limit,
                                       frames, exp.joints, mask),
        "acceleration_rad_s2": rate_summary("acceleration_rad_s2", acceleration, times, 2, acceleration_limit,
                                           frames, exp.joints, mask),
    }
    result["finite_difference"] = rates
    result["failure_by_check"].extend(check["first_failure"] for check in rates.values() if check["first_failure"])
    support = np.stack([frame.support for frame in frames])
    gap = np.where(support, np.abs(sole), np.maximum(0, -sole))
    failed_sole = np.argwhere(gap > SOLE_TOLERANCE_M)

    def sole_record(i, r, s):
        return {"time_s": float(times[i]), "phase": frames[i].phase, "check": "sole_height_m",
                "role": ROLE_NAMES[r], "part": SIDE_NAMES[s], "value": float(sole[i, r, s]),
                "supported": bool(support[i, r, s]), "limit": SOLE_TOLERANCE_M}

    if len(failed_sole):
        mask[failed_sole[:, 0]] = False
        result["failure_by_check"].append(sole_record(*failed_sole[0]))
    flat_drift, pivot_drift, yaw_drift = measure_stance(frames, support, yaw)
    for name, drift in (("flat_sole_center_drift_m", flat_drift), ("turn_pivot_drift_m", pivot_drift)):
        invalid = np.argwhere(drift > TRACKING_TOLERANCE_M)
        if len(invalid):
            mask[invalid[:, 0]] = False
            i, r, s = invalid[0]
            result["failure_by_check"].append({"check": name, "time_s": float(times[i]), "phase": frames[i].phase,
                                               "role": ROLE_NAMES[r], "part": SIDE_NAMES[s],
                                               "value": float(drift[i, r, s]), "limit": TRACKING_TOLERANCE_M})
    result["sole_height"] = {
        "worst": sole_record(*np.unravel_index(gap.argmax(), gap.shape)),
        "failed_samples": len(np.unique(failed_sole[:, 0])),
        "minimum_swing_height_m": float(sole[~support].min()),
        "max_supported_yaw_change_deg": float(np.rad2deg(np.abs(yaw_drift).max())),
        "flat_sole_center_drift_peak_m": float(flat_drift.max()),
        "turn_pivot_drift_peak_m": float(pivot_drift.max()),
        "stance_tolerance_m": SOLE_TOLERANCE_M,
    }
    grip_failures = [i for i, check in enumerate(grip) if not check["passed"]]
    result["grasp"] = {"failed_samples": len(grip_failures)}
    if grip_failures:
        i = grip_failures[0]
        result["grasp"]["first_detail"] = grip[i]
        result["failure_by_check"].append({"check": "four_hand_geometry", "time_s": frames[i].time,
                                           "phase": frames[i].phase})
        mask[grip_failures] = False
    result["failure_by_check"].sort(key=lambda event: event["time_s"])
    result["first_failure"] = next(iter(result["failure_by_check"]), None)
    bad = np.flatnonzero(~mask)
    prefix_end = int(bad[0]) - 1 if len(bad) else len(mask) - 1
    result["passed_prefix_s"] = [float(times[0]), float(times[prefix_end])] if prefix_end >= 0 else None
    result["sample_pass_count"] = int(mask.sum())
    result.update(terminal(exp, course, frames))
    result["task_passed"] = bool(mask.all() and result["completion_poses_reached"])
    metric["joint_rate_rad_s"] = np.concatenate((np.zeros_like(velocity[:1]), np.abs(velocity)))
    return result, mask, metric, {"velocity_rad_s": velocity, "velocity_time_s": midpoint,
                                  "acceleration_rad_s2": acceleration, "acceleration_time_s":
                                  (midpoint[:-1] + midpoint[1:]) / 2, "foot_sole_height_m": sole,
                                  "flat_sole_center_drift_m": flat_drift, "turn_pivot_drift_m": pivot_drift}


def write_reference(path, source, checked, result, mask, metric, extra):
    frames = [item[0] for item in checked]
    fields = {
        name: np.stack([getattr(f, key) for f in frames])
        for name, key in {
            "time_s": "time", "phase": "phase", "joint_angle_rad": "angles", "root_xyz_m": "root",
            "root_yaw_deg": "root_yaw", "carton_xyz_m": "carton", "carton_yaw_deg": "carton_yaw",
            "hand_target_xyz_m": "hand_target", "hand_grasp_xyz_m": "grasp_target",
            "foot_target_xyz_m": "foot_target", "hand_actual_xyz_m": "hand_actual",
            "foot_actual_xyz_m": "foot_actual", "grip_weight": "grip_weight", "grasp_active": "hold",
            "foot_support": "support",
        }.items()
    }
    fields.update({name: source[name] for name in ("role", "side", "joint_name", "carton_size_m", "coordinate_frame")})
    fields["joint_interpolation"] = source["joint_interpolation"]
    for name in ("event_time_s", "event_original_time_s", "original_time_s"):
        if name in source:
            fields[name] = source[name]
    if "wrist_grasp_marker_m" in source:
        fields["wrist_grasp_marker_m"] = source["wrist_grasp_marker_m"]
    categories = tuple(frames[0].geometry)
    fields.update(
        geometry_category=categories,
        clearance_m=np.asarray([[f.geometry[k]["distance_m"] for k in categories] for f in frames], dtype=float),
        collision=np.asarray([[f.geometry[k]["collision"] for k in categories] for f in frames], dtype=bool),
        four_hand_geometry_pass=np.asarray([item[3]["passed"] for item in checked], dtype=bool),
        sample_pass=mask,
        first_failure_time_s=result["first_failure"]["time_s"] if result["first_failure"] else np.nan,
        validated_time_range_s=result["passed_prefix_s"] or [np.nan, np.nan],
        task_passed=result["task_passed"],
        source="named kinematic joint angles and root poses, rebuilt by USD forward kinematics",
        route="candidate",
    )
    pending = path.with_suffix(".pending.npz")
    np.savez_compressed(pending, **fields, **metric, **extra)
    pending.replace(path)


def make_verifier(time_scale, certificate_path=None):
    from collision import CollisionGeometry
    from continuous import foot_sole_height, joint_limits
    from grasp import GraspCheck

    exp = Experiment()
    grasp = GraspCheck(exp.geometry)
    course = RetimedCourse(Course(exp.floor.box_size), time_scale)
    if certificate_path is None:
        exp.geometry = CollisionGeometry(exp.floor, course.box_size, exp.robots)
    else:
        from collision_followup_waist_cert import CertifiedWaistGeometry

        exp.geometry = CertifiedWaistGeometry(exp.floor, course.box_size, exp.robots,
                                              certificate_path=certificate_path)
    robot = exp.robots[ROLE_NAMES[0]]
    exp.joints = joint_names(robot)
    exp.limits, velocity, acceleration = joint_limits(robot, exp.joints)
    return exp, course, grasp, foot_sole_height, velocity, acceleration


def init_worker(time_scale, certificate_path):
    global worker_verifier
    worker_verifier = make_verifier(time_scale, certificate_path)


def check_batch(verifier, batch):
    exp, course, grasp, sole_height, _, _ = verifier
    times, rows, markers = batch
    exp.geometry.solver_fallbacks.clear()
    computed = {}
    for i, t in enumerate(times):
        row = {name: values[i] for name, values in rows.items()}
        computed[t] = check_frame(exp, course, grasp, sole_height, float(t), row, markers)
    return computed, exp.geometry.solver_fallbacks.copy()


def worker_batch(batch):
    return check_batch(worker_verifier, batch)


def run_checks(verifier, times, rows, markers, workers, certificate_path=None):
    size = 32
    batches = ((times[start:start + size], {key: value[start:start + size] for key, value in rows.items()}, markers)
               for start in range(0, len(times), size))

    def collect(results):
        computed, fallbacks = {}, Counter()
        for index, (frames, counts) in enumerate(results, 1):
            computed.update(frames)
            fallbacks.update(counts)
            if index % 16 == 0:
                print(f"Checked {len(computed)}/{len(times)} poses through {next(reversed(computed)):.3f} s",
                      flush=True)
        return computed, fallbacks

    if workers == 1:
        return collect(check_batch(verifier, batch) for batch in batches)
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker,
                             initargs=(verifier[1].scale, certificate_path)) as pool:
        return collect(pool.map(worker_batch, batches))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", type=Path, default=ARCHIVE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--control-hz", type=int, default=CONTROL_HZ)
    parser.add_argument("--contact-check-hz", type=int, help="Densify the grasp and release windows at this rate")
    parser.add_argument("--time-scale", type=float, default=1.0, help="Apply the same clock scale to all stage events")
    parser.add_argument("--waist-certificate", type=Path, help="Use the calibrated waist/torso certificate where valid")
    parser.add_argument("--workers", type=int, default=1, help="Independent workloads for the pose checks")
    args = parser.parse_args()
    if min(args.control_hz, args.workers) < 1:
        parser.error("Control rate and worker count must be positive")
    if args.contact_check_hz is not None and args.contact_check_hz <= args.control_hz:
        parser.error("Contact check rate must exceed the control rate")
    if not isfinite(args.time_scale) or args.time_scale <= 0:
        parser.error("Time scale must be finite and positive")
    if args.motion.resolve() == (args.output_dir / "reference_motion.npz").resolve():
        parser.error("Use a separate output directory when rereading an exported reference")
    verifier = make_verifier(args.time_scale, args.waist_certificate)
    exp, course, _, _, velocity, acceleration = verifier
    source = read_motion(args.motion, exp.joints, course)
    grids = time_grids(source, course, args.control_hz, args.contact_check_hz)
    times = np.array(sorted(set.union(*grids.values())))
    rows = rows_at(source, times)
    print(f"Reconstructing {len(times)} unique poses from {args.motion} using {args.workers} worker(s)", flush=True)
    computed, fallbacks = run_checks(verifier, times, rows, source.get("wrist_grasp_marker_m"), args.workers,
                                     args.waist_certificate)
    checks = {}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, members in grids.items():
        checked = [computed[t] for t in sorted(members)]
        checks[name], mask, metric, extra = inspect_grid(exp, course, checked, velocity, acceleration)
        print(f"{name}: {checks[name]['sample_pass_count']}/{len(checked)} samples passed", flush=True)
        if name == "native":
            native = checked
            native_mask = mask
            native_metric, native_extra = metric, extra
    result = checks["native"].copy()
    all_failures = [grid["first_failure"] for grid in checks.values() if grid["first_failure"]]
    result["first_failure"] = min(all_failures, key=lambda item: item["time_s"], default=None)
    first_bad = result["first_failure"]
    if first_bad is not None:
        passed = source["time_s"][source["time_s"] < first_bad["time_s"]]
        result["passed_prefix_s"] = [0., float(passed[-1])] if len(passed) else None
    result["task_passed"] = all(grid["task_passed"] for grid in checks.values())
    path = args.output_dir / "reference_motion.npz"
    write_reference(path, source, native, result, native_mask, native_metric, native_extra)
    readback = read_motion(path, exp.joints, course)
    np.testing.assert_array_equal(readback["time_s"], source["time_s"])
    for name in ("joint_angle_rad", "root_xyz_m", "root_yaw_deg", "carton_xyz_m", "carton_yaw_deg"):
        np.testing.assert_allclose(readback[name], source[name], rtol=0, atol=1e-11)
    result.update(
        grids=checks, unique_pose_checks=len(computed), input_sha256=sha256(args.motion.read_bytes()).hexdigest(),
        output_sha256=sha256(path.read_bytes()).hexdigest(), control_hz=args.control_hz, time_scale=args.time_scale,
        contact_check_hz=args.contact_check_hz,
        derivative_method="signed velocity over real intervals, acceleration between interval midpoints",
        resampling={"position": "linear", "yaw": "unwrapped linear",
                    "joint": source["joint_interpolation"], "contact_labels": "Course with the same time scale"},
        asset_collision_model="Attempt 04-A", geometry_solver_fallbacks=dict(fallbacks),
        waist_certificate_sha256=sha256(args.waist_certificate.read_bytes()).hexdigest()
        if args.waist_certificate is not None else None,
        joint_velocity_limit_rad_s=dict(zip(exp.joints, velocity)),
        joint_acceleration_limit_rad_s2=dict(zip(exp.joints, acceleration)),
        python_fcl_version=version("python-fcl"), openusd_version=".".join(map(str, Usd.GetVersion())),
        forward_readback_max_error_m={
            name: float(np.abs(readback[name] - source[name]).max())
            for name in ("hand_actual_xyz_m", "foot_actual_xyz_m")
        },
    )
    validation = args.output_dir / "validation.json"
    validation.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"task_passed={result['task_passed']}. Saved {path} and {validation}", flush=True)


if __name__ == "__main__":
    main()
