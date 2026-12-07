"""Compare and validate the two Attempt 03 routes and export the candidate motion."""

import argparse
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
import json
from math import ceil
from pathlib import Path

import numpy as np
from pxr import Usd

from trajectory import Course, END_WALK, FPS, ROLES, SIDES
from g1_pose import G1Pose, PALM_CONTACT, axis_matrix
from isaac_capture import g1_asset
from motion import Timeline


REPO = Path(__file__).resolve().parents[2]
OUTPUT = REPO / "data/attempt_03"
ROLE_NAMES, SIDE_NAMES = tuple(ROLES), tuple(SIDES)
OBJECT_NAMES = ("Carton", *ROLE_NAMES)
WALL_HEIGHT, DOOR_HEIGHT = 2.4, 2.0
TARGET_XY, TARGET_YAW = (2.70, -2.05), -90.0
NEAR_WALL = 0.030
GEOMETRY_STEP_M, GEOMETRY_STEP_DEG = 0.018, 0.8
DENSE_PHASES = {
    "entry", "entry_turn", "bedroom_align", "bedroom_door", "target_align",
    "lower", "release", "lead_retreat", "follow_retreat",
}


@dataclass
class Frame:
    time: float
    phase: str
    carton: np.ndarray
    carton_yaw: float
    root: np.ndarray
    root_yaw: np.ndarray
    angles: np.ndarray
    grip_weight: np.ndarray
    hold: np.ndarray
    support: np.ndarray
    hand_target: np.ndarray
    grasp_target: np.ndarray
    foot_target: np.ndarray
    hand_actual: np.ndarray
    foot_actual: np.ndarray
    geometry: dict
    bounds: dict


class Experiment:
    def __init__(self, *, bedroom_width=None, ground_tolerance=0.002):
        from geometry import Geometry

        self.floor = Timeline()
        self.stage = Usd.Stage.CreateInMemory()
        self.time_code = Usd.TimeCode.Default()
        self.robots = {role: G1Pose(self.stage, g1_asset(), f"/World/G1_{role}") for role in ROLE_NAMES}
        self.geometry = Geometry(self.floor, self.floor.box_size, self.robots, wall_height=WALL_HEIGHT,
                                 door_height=DOOR_HEIGHT, bedroom_width=bedroom_width,
                                 ground_tolerance=ground_tolerance)
        self.bedroom_width = bedroom_width
        self.ground_tolerance = ground_tolerance
        self.joints = None
        self.limits = None

    def solve(self, course, t):
        posed = {role: robot.apply(course.sample(t, role), self.time_code) for role, robot in self.robots.items()}
        if self.joints is None:
            robot = self.robots[ROLE_NAMES[0]]
            chains = [robot.waist, *robot.arms.values(), *robot.legs.values()]
            chains += [chain for fingers in robot.fingers.values() for chain, _, _ in fingers]
            limits = {joint.name: joint.limits for chain in chains for joint in chain}
            self.joints = sorted(posed[ROLE_NAMES[0]].joints)
            self.limits = np.array([limits[name] for name in self.joints])

        support = {role: course.support_at(t, role) for role in ROLE_NAMES}
        centre, yaw = course.carton(t)
        geometry = self.geometry.check(
            self.time_code, posed, allow_grip={role: course.handle_contact(t, role) for role in ROLE_NAMES},
            allow_box_floor=centre[2] - course.box_size[2] / 2 <= 1e-9,
            support_feet={role: {side for side, supported in support[role].items() if supported}
                          for role in ROLE_NAMES},
        )
        hand_actual, foot_actual, hand_target = [], [], []
        for role, robot in self.robots.items():
            sample = posed[role]
            rotation = axis_matrix(2, np.deg2rad(sample.robot_yaw))[:3, :3]
            hand_actual.append([])
            foot_actual.append([])
            hand_target.append([])
            for side in SIDE_NAMES:
                wrist = np.asarray(robot.body_motion[robot.arms[side][-1].child].Get(self.time_code)).T
                foot = np.asarray(robot.body_motion[robot.legs[side][-1].child].Get(self.time_code)).T
                hand_actual[-1].append(rotation @ (wrist[:3, 3] + wrist[:3, :3] @ PALM_CONTACT) + sample.robot_root)
                foot_actual[-1].append(rotation @ foot[:3, 3] + sample.robot_root)
                relaxed = rotation @ (0.14, SIDES[side] * 0.19, -0.046) + sample.robot_root
                hand_target[-1].append((1 - sample.grip_weight) * relaxed + sample.grip_weight * sample.grips[side])

        return Frame(
            t, course.phase(t), np.asarray(centre), yaw,
            np.asarray([s.robot_root for s in posed.values()]), np.asarray([s.robot_yaw for s in posed.values()]),
            np.asarray([[s.joints[k] for k in self.joints] for s in posed.values()]),
            np.asarray([s.grip_weight for s in posed.values()]),
            np.asarray([course.grasp_active(t, role) for role in ROLE_NAMES]),
            np.asarray([[support[role][side] for side in SIDE_NAMES] for role in ROLE_NAMES]),
            np.asarray(hand_target), np.asarray([[s.grips[side] for side in SIDE_NAMES] for s in posed.values()]),
            np.asarray([[s.feet[side] for side in SIDE_NAMES] for s in posed.values()]),
            np.asarray(hand_actual), np.asarray(foot_actual), geometry,
            {k: np.array(points) for k, points in self.geometry.bounds.items()},
        )

    def sample(self, course):
        print(f"{course.variant}: solve through {course.duration:.2f} s", flush=True)
        coarse_times = np.arange(round(course.duration * FPS) + 1) / FPS
        coarse = []
        for t in coarse_times:
            coarse.append(self.solve(course, float(t)))
            if t and t % 10 == 0:
                print(f"{course.variant}: coarse through {t:.0f} s", flush=True)
        print(f"{course.variant}: {len(coarse)} coarse samples, checking refinements", flush=True)
        times = set(coarse_times)
        for a, b in zip(coarse, coarse[1:]):
            wall_gap = min(frame.geometry[k]["distance_m"] for frame in (a, b)
                           for k in ("Carton_wall", "Lead_wall", "Follow_wall"))
            translation = max(np.linalg.norm(b.carton - a.carton),
                              *np.linalg.norm(b.root - a.root, axis=1))
            rotation = max(abs(b.carton_yaw - a.carton_yaw), *np.abs(b.root_yaw - a.root_yaw))
            count = max(1, ceil(translation / GEOMETRY_STEP_M), ceil(rotation / GEOMETRY_STEP_DEG))
            if wall_gap < NEAR_WALL or DENSE_PHASES.intersection((a.phase, b.phase)):
                count = max(2, count)
            times.update(np.linspace(a.time, b.time, count + 1)[1:-1])
        solved = {f.time: f for f in coarse}
        for event in course.events:
            if all(abs(t - event) > 1e-7 for t in times):
                times.add(event)
        added = sorted(times.difference(solved))
        for i, t in enumerate(added, 1):
            solved[t] = self.solve(course, float(t))
            if i % (FPS * 10) == 0:
                print(f"{course.variant}: refined {i}/{len(added)} added poses", flush=True)
        print(f"{course.variant}: {len(solved)} total poses", flush=True)
        return coarse, [solved[t] for t in sorted(solved)]


def motion_metrics(frames, limits):
    angles = np.stack([f.angles for f in frames])
    times = np.asarray([f.time for f in frames])
    hand_error = np.linalg.norm(np.stack([f.hand_actual - f.grasp_target for f in frames]), axis=-1)
    hand_error = np.where(np.stack([f.hold for f in frames])[:, :, None], hand_error, 0)
    foot_error = np.linalg.norm(np.stack([f.foot_actual - f.foot_target for f in frames]), axis=-1)
    drift = np.zeros_like(foot_error)
    target_drift = np.zeros_like(foot_error)
    anchor, anchor_target = frames[0].foot_actual.copy(), frames[0].foot_target.copy()
    previous = np.zeros((len(ROLE_NAMES), len(SIDE_NAMES)), dtype=bool)
    for i, f in enumerate(frames):
        began = f.support & ~previous
        anchor[began], anchor_target[began] = f.foot_actual[began], f.foot_target[began]
        drift[i] = np.where(f.support, np.linalg.norm(f.foot_actual - anchor, axis=-1), 0)
        target_drift[i] = np.where(f.support, np.linalg.norm(f.foot_target - anchor_target, axis=-1), 0)
        previous = f.support.copy()
    delta = np.concatenate((np.zeros_like(angles[:1]), np.abs(np.diff(angles, axis=0))))
    # Treat samples less than 1/240 s apart as one 240 Hz interval for the rate
    # diagnostic. The raw angle difference is reported as well.
    dt = np.concatenate(([1 / FPS], np.maximum(np.diff(times), 1 / 240)))
    rate = delta / dt[:, None, None]
    excess = np.maximum(0, np.maximum(limits[:, 0] - angles, angles - limits[:, 1]))
    return {"hand_error_m": hand_error, "foot_error_m": foot_error, "support_drift_m": drift,
            "support_target_drift_m": target_drift, "joint_delta_rad": delta,
            "joint_rate_rad_s": rate, "joint_limit_excess_rad": excess}


FOOTPRINT_METRICS = {"hand_error_m", "foot_error_m", "support_drift_m", "support_target_drift_m"}


def metric_record(frames, key, values, index, joints):
    i, role, member = index
    labels = SIDE_NAMES if key in FOOTPRINT_METRICS else joints
    return {"value": float(values[index]), "time_s": frames[i].time, "phase": frames[i].phase,
            "role": ROLE_NAMES[role], "part": labels[member]}


def maxima(frames, metrics, joints):
    return {key: metric_record(frames, key, values, np.unravel_index(values.argmax(), values.shape), joints)
            for key, values in metrics.items()}


def calibrate(entry):
    """Freeze limits from the reused entry before looking at either bedroom route."""
    def rounded_limit(key, minimum, resolution):
        return max(minimum, ceil(1.20 * entry[key]["value"] / resolution) * resolution)

    return {"hand_error_m": rounded_limit("hand_error_m", .002, .0005),
            "foot_error_m": rounded_limit("foot_error_m", .002, .0005),
            "support_drift_m": rounded_limit("support_drift_m", .002, .0005),
            "support_target_drift_m": 1e-7,
            # A 20 degree adjacent-pose jump is discontinuity evidence on this
            # sampling grid, even if the reused entry IK already exhibits it.
            "joint_delta_rad": float(np.deg2rad(20.0)),
            "joint_limit_excess_rad": 1e-7}


def crossings(frames, floor, bedroom_width):
    results = {}
    for door in floor.floor["doors"]:
        door_id = door["id"]
        if door_id not in ("d01", "d02"):
            continue
        (x, ya), (_, yb) = door["clear_start"], door["clear_end"]
        ya, yb = sorted((-ya, -yb))
        if door_id == "d02" and bedroom_width is not None:
            midpoint = (ya + yb) / 2
            ya, yb = midpoint - bedroom_width / 2, midpoint + bedroom_width / 2
        outer_edge = x + door["wall_thickness_m"] / 2
        inner_edge = x - door["wall_thickness_m"] / 2
        passes = {}
        for k, name in enumerate(OBJECT_NAMES):
            positions = np.array([f.carton if k == 0 else f.root[k - 1] for f in frames])
            crossed = None
            for i in range(1, len(frames)):
                p, q = positions[i - 1], positions[i]
                if p[0] > x >= q[0]:
                    fraction = (p[0] - x) / (p[0] - q[0])
                    if ya <= p[1] + fraction * (q[1] - p[1]) <= yb:
                        crossed = i, float(frames[i - 1].time + fraction * (frames[i].time - frames[i - 1].time))
                        break
            if crossed is None:
                passes[name] = {"first_overlap_s": None, "center_s": None, "fully_inside_s": None}
                continue
            i, center_s = crossed
            first = next((f.time for f in reversed(frames[:i]) if f.bounds[name][0, 0] > outer_edge), None)
            overlap = next((f.time for f in frames[:i + 1]
                            if (first is None or f.time > first) and f.bounds[name][0, 0] <= outer_edge), None)
            end = next((f.time for f in frames[i:] if f.bounds[name][1, 0] < inner_edge), None)
            passes[name] = {"first_overlap_s": overlap, "center_s": center_s, "fully_inside_s": end}
        results[door_id] = passes
    return results


def timing(frames):
    dt = np.diff([f.time for f in frames])
    xyz = np.stack([np.vstack((f.carton, f.root)) for f in frames])
    yaw = np.stack([np.r_[f.carton_yaw, f.root_yaw] for f in frames])
    return {"sample_count": len(frames), "min_dt_s": float(dt.min()), "max_dt_s": float(dt.max()),
            "max_center_or_root_step_m": float(np.linalg.norm(np.diff(xyz, axis=0), axis=-1).max()),
            "max_yaw_step_deg": float(np.abs(np.diff(yaw, axis=0)).max())}


def summarize(experiment, frames, tolerances):
    metrics = motion_metrics(frames, experiment.limits)
    clearances, failures = {}, []
    pass_mask = np.ones(len(frames), dtype=bool)
    for category in frames[0].geometry:
        hits = 0
        minimum, first = None, None
        for i, f in enumerate(frames):
            measurement = f.geometry[category]
            distance = measurement["distance_m"]
            if distance is not None and np.isfinite(distance) and (minimum is None or distance < minimum["distance_m"]):
                minimum = {"time_s": f.time, "phase": f.phase, "distance_m": float(distance),
                           "pair": measurement["pair"]}
            if measurement["collision"]:
                hits += 1
                pass_mask[i] = False
                if first is None:
                    first = {"time_s": f.time, "phase": f.phase, "check": category,
                             "pair": measurement.get("collision_pair") or measurement["pair"],
                             "distance_m": float(measurement.get("collision_distance_m") if
                                                 measurement.get("collision_distance_m") is not None else distance)}
        if first is not None:
            failures.append(first)
        clearances[category] = {"minimum": minimum, "collision_samples": hits, "first_collision": first}

    for key, limit in tolerances.items():
        indices = np.argwhere(metrics[key] > limit)
        if len(indices):
            pass_mask[indices[:, 0]] = False
            first = metric_record(frames, key, metrics[key], tuple(indices[0]), experiment.joints)
            failures.append(dict(first, check=key, limit=limit, out_of_tolerance_samples=len(np.unique(indices[:, 0]))))
    failures.sort(key=lambda event: event["time_s"])
    bad_indices = np.flatnonzero(~pass_mask)
    prefix = (None if len(bad_indices) and not bad_indices[0] else
              [frames[0].time, frames[bad_indices[0] - 1 if len(bad_indices) else -1].time])
    return {"sampling": timing(frames), "clearances": clearances, "kinematics": maxima(frames, metrics, experiment.joints),
            "first_failure": failures[0] if failures else None, "failure_by_check": failures,
            "sample_pass_count": int(pass_mask.sum()), "passed_prefix_s": prefix,
            "phase_sample_counts": dict(Counter(f.phase for f in frames))}, pass_mask


def terminal(experiment, course, frames):
    doors = crossings(frames, experiment.floor, experiment.bedroom_width)
    last = frames[-1]
    final_box_floor = last.carton[2] - course.box_size[2] / 2
    final_xy_error = float(np.linalg.norm(last.carton[:2] - TARGET_XY))
    final_yaw_error = abs(last.carton_yaw - TARGET_YAW)
    final_distances = {role: last.geometry[f"{role}_package"]["distance_m"] for role in ROLE_NAMES}
    inside = all(result["fully_inside_s"] is not None for door in doors.values() for result in door.values())
    door_windows = {}
    for name, passes in doors.items():
        if not all(r["first_overlap_s"] is not None and r["fully_inside_s"] is not None for r in passes.values()):
            continue
        start = min(r["first_overlap_s"] for r in passes.values())
        end = max(r["fully_inside_s"] for r in passes.values())
        local = [f for f in frames if start <= f.time <= end]
        wall = {}
        for key in ("Carton_wall", "Lead_wall", "Follow_wall", f"{name}_lintel"):
            frame = min(local, key=lambda f: f.geometry[key]["distance_m"])
            wall[key] = {"distance_m": frame.geometry[key]["distance_m"], "time_s": frame.time,
                         "pair": frame.geometry[key]["pair"],
                         "collision_samples": sum(f.geometry[key]["collision"] for f in local)}
        door_windows[name] = {"interval_s": [start, end], "checks": wall}
    return {"door_pass_times_s": doors, "door_windows": door_windows, "all_objects_fully_through_both_doors": inside,
            "final_xy_error_m": final_xy_error, "final_yaw_error_deg": final_yaw_error,
            "final_carton_bottom_m": final_box_floor, "final_carton_clearance_m": final_distances,
            "final_grip_weight": list(last.grip_weight),
            "completion_poses_reached": bool(inside and final_xy_error <= 1e-6 and final_yaw_error <= 1e-6 and
                                             abs(final_box_floor) <= 1e-6 and not last.grip_weight.any() and
                                             all(value > 0 for value in final_distances.values()))}


def join_check(course):
    """Measure one-sided pose limits and target speeds at the entry-to-living splice."""
    def positions(t):
        carton, _ = course.carton(t)
        robots = [course.sample(t, role) for role in ROLE_NAMES]
        return np.array([carton, *[r.robot_root for r in robots],
                         *[r.feet[side] for r in robots for side in SIDE_NAMES]])

    h = .001
    l2, l1, mid, r1, r2 = (positions(END_WALK + i * h) for i in range(-2, 3))
    left, right = 2 * l1 - l2, 2 * r1 - r2
    labels = (*OBJECT_NAMES, *(f"{role}_{side}_foot_target" for role in ROLE_NAMES for side in SIDE_NAMES))
    return {label: {"one_sided_position_difference_m": float(np.linalg.norm(left[i] - right[i])),
                    "incoming_speed_m_s": float(np.linalg.norm((3 * mid[i] - 4 * l1[i] + l2[i]) / (2 * h))),
                    "outgoing_speed_m_s": float(np.linalg.norm((-3 * mid[i] + 4 * r1[i] - r2[i]) / (2 * h)))}
            for i, label in enumerate(labels)}


def export_motion(path, course, experiment, frames, result, pass_mask):
    def series(field):
        return np.asarray([getattr(f, field) for f in frames])

    categories = tuple(frames[0].geometry)
    first = result["first_failure"]
    fields = dict(
        time_s=series("time"), phase=series("phase"), role=ROLE_NAMES, side=SIDE_NAMES,
        joint_name=experiment.joints, joint_angle_rad=series("angles"), root_xyz_m=series("root"),
        root_yaw_deg=series("root_yaw"), carton_xyz_m=series("carton"), carton_yaw_deg=series("carton_yaw"),
        carton_size_m=course.box_size, hand_target_xyz_m=series("hand_target"),
        hand_grasp_xyz_m=series("grasp_target"), foot_target_xyz_m=series("foot_target"),
        hand_actual_xyz_m=series("hand_actual"), foot_actual_xyz_m=series("foot_actual"),
        grip_weight=series("grip_weight"), grasp_active=series("hold"), foot_support=series("support"),
        geometry_category=categories,
        clearance_m=np.asarray([[f.geometry[k]["distance_m"] for k in categories] for f in frames], dtype=float),
        collision=np.asarray([[f.geometry[k]["collision"] for k in categories] for f in frames], dtype=bool),
        sample_pass=pass_mask, first_failure_time_s=first["time_s"] if first is not None else np.nan,
        validated_time_range_s=result["passed_prefix_s"] or [np.nan, np.nan],
        task_passed=result["task_passed"],
        coordinate_frame="USD world right-handed, +Z up; X is floor-plan X, Y is negated floor-plan Y",
        source="scripted kinematic reference and solved forward kinematics",
        route=course.variant,
    )
    fields.update(motion_metrics(frames, experiment.limits))
    temp = path.with_suffix(".pending.npz")
    np.savez_compressed(temp, **fields)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("both", "baseline", "candidate"), default="both")
    parser.add_argument("--bedroom-width", type=float, help="Change only d02 clear width around its center, in m")
    parser.add_argument("--lead-standoff", type=float, help="Local lead station offset on the selected route, in m")
    parser.add_argument("--ground-tolerance", type=float, default=.002, help="Floor penetration tolerance in m")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not hasattr(Usd, "Stage"):
        parser.exit(2, "OpenUSD Python bindings are required. See the Attempt 03 report for setup.\n")
    if args.bedroom_width is not None and args.lead_standoff is not None:
        parser.error("Change one sensitivity variable per run.")
    if args.lead_standoff is not None and args.variant == "both":
        parser.error("Select one route for the lead station sensitivity run.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    exp = Experiment(bedroom_width=args.bedroom_width, ground_tolerance=args.ground_tolerance)
    variants = ("candidate", "baseline") if args.variant == "both" else (args.variant,)
    for variant in variants:
        exp.geometry.solver_fallbacks.clear()
        course = Course(exp.floor.box_size, variant, lead_standoff_override=args.lead_standoff)
        coarse, refined = exp.sample(course)
        entry = [frame for frame in refined if frame.time <= END_WALK]
        fixed = calibrate(maxima(entry, motion_metrics(entry, exp.limits), exp.joints))
        coarse_result, _ = summarize(exp, coarse, fixed)
        result, mask = summarize(exp, refined, fixed)
        entry_result, _ = summarize(exp, entry, fixed)
        result.update(terminal(exp, course, refined))
        result["task_passed"] = result["first_failure"] is None and result["completion_poses_reached"]
        result.update({"course": course.parameters, "entry": entry_result, "coarse": coarse_result,
                       "entry_to_living_join_at_13_25_s": join_check(course),
                       "limits": fixed, "wall_height_m": WALL_HEIGHT, "door_clear_height_m": DOOR_HEIGHT,
                       "carton_size_m": course.box_size,
                       "floor_source": "data/attempt_01/floorplan.json",
                       "carton_source": "data/attempt_01/sofa.json",
                       "openusd_version": ".".join(map(str, Usd.GetVersion())),
                       "python_fcl_version": version("python-fcl"),
                       "geometry_solver_fallbacks": dict(exp.geometry.solver_fallbacks),
                       "d02_clear_width_override_m": args.bedroom_width,
                       "ground_penetration_tolerance_m": args.ground_tolerance})
        prefix = f"width_{args.bedroom_width:g}_" if args.bedroom_width is not None else (
            f"lead_{args.lead_standoff:g}_" if args.lead_standoff is not None else "")
        path = args.output_dir / f"{prefix}{variant}_validation.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if variant == "candidate" and not prefix:
            export_motion(args.output_dir / "reference_motion.npz", course, exp, refined, result, mask)
        print(f"{variant}: task_passed={result['task_passed']} first_failure={result['first_failure']}", flush=True)
        print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
