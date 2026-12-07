"""Connect the seated hand branch to the calibrated startup in joint space."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from tempfile import gettempdir

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

from continuous import OUTPUT, derivatives, joint_limits, _read_motion, _save, _summary
from continuous_followup import RetimedCourse, control_grid, segment_rate_peaks
from grasp_followup_motion import (HandMotion, Course, Experiment, GraspCheck, ROLE_NAMES, SIDE_NAMES,
                                  APPROACH_PREDOCK_M, RELEASE_PREDOCK_M, RELEASE_START, RELEASE_SLIDE_END,
                                  RELEASE_END, _rotation, chain_poses, ease, evaluate)


class LoweredCourse(Course):
    """Use the same vertical offset for the root and each planned ankle."""

    def __init__(self, box_size, root_drop_m):
        super().__init__(box_size)
        self.drop = np.array((0., 0., root_drop_m))

    def sample(self, t, role):
        source = super().sample(t, role)
        return replace(source, robot_root=np.asarray(source.robot_root) - self.drop,
                       feet={side: np.asarray(foot) - self.drop for side, foot in source.feet.items()})


class SplicedHandMotion(HandMotion):
    """Keep the package-facing slide branch and interpolate the free-arm transitions."""

    def prepare(self, times, exit_rest_s, arm_seed_rows, approach_m, release_m, release_slide_end_s):
        self.rows = {}
        self.exit_rest_s = exit_rest_s
        self.approach_m, self.release_m = approach_m, release_m
        self.release_slide_end_s = release_slide_end_s
        for role, robot in self.robots.items():
            touch, hold = (1.55, 1.76) if role == "Lead" else (1.65, 1.86)
            backward = sorted({touch, *(t for t in times if touch <= t < hold)}, reverse=True)
            forward = sorted({hold, release_slide_end_s, *(t for t in times if hold <= t <= release_slide_end_s)})

            for side, chain in robot.arms.items():
                seed_joints = arm_seed_rows[role][side] if arm_seed_rows else self.calibration[side]
                start = np.asarray([seed_joints[joint.name] for joint in chain])
                seated = self._track(robot, chain, self.course.sample(hold, role), role, side, start)
                entries = {hold: seated}
                for segment in (backward, forward[1:]):
                    seed = seated
                    previous = None
                    for t in segment:
                        sample = self.course.sample(t, role)
                        xyz, _, _ = self.slide_goal(t, role, side, sample)
                        key = (*np.round(xyz, 9), round(sample.waist_pitch, 9))
                        if key != previous:
                            seed = self._track(robot, chain, sample, role, side, seed)
                        previous = key
                        entries[t] = seed
                self.rows[role, side] = entries

    def slide_goal(self, t, role, side, sample):
        touch, hold = (1.55, 1.76) if role == "Lead" else (1.65, 1.86)
        grip = _rotation(sample.robot_yaw).T @ (sample.grips[side] - sample.robot_root)
        rotation = self.rotation[side]
        displacement = (-self.approach_m * (1 - ease(t, touch, hold)) if t <= RELEASE_START else
                        -self.release_m * ease(t, RELEASE_START, self.release_slide_end_s))
        return grip - rotation @ self.marker[side] + (displacement, 0, 0), rotation, 1.

    def digit_weight(self, t, role):
        touch, start = (1.55, .81) if role == "Lead" else (1.65, .91)
        return ease(t, start, touch) * (1 - ease(t, self.release_slide_end_s, RELEASE_END))

    def _track(self, robot, chain, sample, role, side, seed):
        torso = chain_poses(np.eye(4), robot.waist, (0, 0, sample.waist_pitch))[-1]
        xyz, rotation, _ = self.slide_goal(sample.seconds, role, side, sample)
        lower, upper = np.asarray([joint.limits for joint in chain]).T

        def residual(angles):
            wrist = chain_poses(torso, chain, angles)[-1]
            return np.r_[4 * (wrist[:3, 3] - xyz), (wrist[:3, :3] - rotation).ravel(),
                         .0006 * (angles - seed)]

        return least_squares(residual, np.clip(seed, lower, upper),
                             bounds=(lower, upper), max_nfev=75).x

    def _arm_at(self, t, role, side):
        touch = 1.55 if role == "Lead" else 1.65
        start = .81 if role == "Lead" else .91
        rows = self.rows[role, side]
        rest = self.rest[role, side][2]
        if t < touch:
            blend = ease(t, start, touch)
            return (1 - blend) * rest + blend * rows[touch]
        if t > self.release_slide_end_s:
            blend = ease(t, self.release_slide_end_s, self.exit_rest_s)
            return (1 - blend) * rows[self.release_slide_end_s] + blend * rest
        return rows[t]

    def targets(self, seconds, role, side, sample):
        touch = 1.55 if role == "Lead" else 1.65
        if touch <= seconds <= self.release_slide_end_s:
            return self.slide_goal(seconds, role, side, sample)
        robot = self.robots[role]
        torso = chain_poses(np.eye(4), robot.waist, (0, 0, sample.waist_pitch))[-1]
        wrist = chain_poses(torso, robot.arms[side], self._arm_at(seconds, role, side))[-1]
        return wrist[:3, 3], wrist[:3, :3], self.digit_weight(seconds, role)

    def angles(self, seconds, role, sample):
        robot = self.robots[role]
        angles = dict(sample.joints)
        for side, chain in robot.arms.items():
            blend = self.digit_weight(seconds, role)
            angles.update((joint.name, float(q)) for joint, q in zip(chain, self._arm_at(seconds, role, side)))
            for fingers, _, _ in robot.fingers[side]:
                angles.update((joint.name, blend * self.calibration[side][joint.name]) for joint in fingers)
        return angles


def continuity(values, parts, limits):
    result = {}
    for label, indices in parts.items():
        times = values["time_s"][indices]
        angles = values["joint_angle_rad"][indices]
        delta = np.abs(np.diff(angles, axis=0))
        i, r, j = np.unravel_index(delta.argmax(), delta.shape)
        velocity, acceleration = derivatives(times, angles)
        result[label] = {
            "max_joint_step_deg": float(np.rad2deg(delta[i, r, j])),
            "max_joint_step_interval_s": times[i:i + 2].tolist(),
            "max_joint_step_joint": str(values["joint_name"][j]), "max_joint_step_role": ROLE_NAMES[r],
            "speed_exceeded_intervals": int((np.abs(velocity) > limits[1]).any(axis=(1, 2)).sum()),
            "acceleration_exceeded_intervals": int((np.abs(acceleration) > limits[2]).any(axis=(1, 2)).sum()),
            "pchip_peaks": segment_rate_peaks(PchipInterpolator(times, angles, axis=0), 1.,
                                              values["joint_name"], *limits[1:]),
        }
    return result


def complete_fields(result, course, motion):
    times, names, angles = (result[key] for key in ("time_s", "joint_name", "joint_angle_rad"))
    marker = lambda sample, side: motion.marker[side]
    kinematics = _read_motion(course, times, names, angles, palm_markers=dict.fromkeys(ROLE_NAMES, marker))
    targets, closure = [], []
    for t in times:
        targets.append([])
        closure.append([])
        for role in ROLE_NAMES:
            pose = course.sample(t, role)
            rotation = _rotation(pose.robot_yaw)
            wrist_goals = [motion.targets(t, role, side, pose) for side in SIDE_NAMES]
            targets[-1].append([pose.robot_root + rotation @ (x + r @ motion.marker[side])
                                for side, (x, r, _) in zip(SIDE_NAMES, wrist_goals)])
            closure[-1].append(wrist_goals[0][2])
    result.update(carton_size_m=course.box_size, hand_target_xyz_m=targets, grip_weight=closure,
                  foot_actual_xyz_m=kinematics["foot_actual_xyz_m"], root_drop_m=course.drop[2])
    return kinematics


def trim_exceedances(summary):
    for record in summary.values():
        if isinstance(record, dict):
            record.pop("exceedance_ranges")
    return summary


def stretch_reference(result, course, motion, caps, minimum_scale, actual_hz):
    original = result["time_s"]
    angles, names = result["joint_angle_rad"], result["joint_name"]
    path = PchipInterpolator(original, angles, axis=0)
    base = segment_rate_peaks(path, 1., names, *caps[1:])
    required = max(base["velocity_rad_s"]["limit_ratio"],
                   np.sqrt(base["acceleration_rad_s2"]["limit_ratio"]))
    scale = max(minimum_scale, float(np.ceil(100 * 1.02 * required) / 100))
    retimed = RetimedCourse(course, scale)
    marker = lambda sample, side: motion.marker[side]
    events = result["event_time_s"]
    control = control_grid(retimed.duration, actual_hz)
    result.update(time_s=original * scale, original_time_s=original, time_scale=scale,
                  event_time_s=np.asarray(events) * scale, event_original_time_s=events,
                  sample_pass_scope="Four-hand geometry at original spatial source knots",
                  task_passed=False, validated_time_range_s=np.full(2, np.nan))
    print(f"Rechecking {len(control)} timed control samples at scale {scale:.2f}", flush=True)
    angles_control = path(control / scale)
    kinematics = _read_motion(retimed, control, names, angles_control,
                              palm_markers=dict.fromkeys(ROLE_NAMES, marker))
    summary = trim_exceedances(_summary(retimed, control, names, caps, kinematics))
    return {"scale": scale, "minimum_rate_scale_without_margin": required,
            "control_hz": actual_hz, "duration_s": retimed.duration,
            "pchip_peaks": segment_rate_peaks(path, scale, names, *caps[1:]),
            "control_grid": summary,
            "kinematics_passed": all(record["intervals_over_limit"] == 0 for record in summary.values()
                                     if isinstance(record, dict))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--right", type=Path, default=OUTPUT / "grasp_followup_z.json")
    parser.add_argument("--left", type=Path, default=OUTPUT / "grasp_followup_left.json")
    parser.add_argument("--startup", type=Path, default=OUTPUT / "collision_followup.json")
    parser.add_argument("--baseline", type=Path, default=OUTPUT / "grasp_followup_windows.npz")
    parser.add_argument("--arm-calibration", type=Path, help="Source of independently checked held arm seeds")
    parser.add_argument("--root-drop-m", type=float, default=.003)
    parser.add_argument("--exit-rest-s", type=float, default=39.)
    parser.add_argument("--approach-m", type=float, default=APPROACH_PREDOCK_M)
    parser.add_argument("--release-m", type=float, default=RELEASE_PREDOCK_M)
    parser.add_argument("--release-slide-end-s", type=float, default=RELEASE_SLIDE_END)
    parser.add_argument("--course-hz", type=int, default=0, help="Solve the entire course on a uniform grid")
    parser.add_argument("--minimum-time-scale", type=float, default=0.,
                        help="Retime a full candidate with at least this clock factor, checking 120 Hz")
    parser.add_argument("--windows-hz", type=int, default=0, help="Add this many samples per second in both windows")
    parser.add_argument("--output", type=Path, default=OUTPUT / "continuous_followup_splice.json")
    parser.add_argument("--samples", type=Path,
                        default=Path(gettempdir()) / "isaac-attempt04-continuous-splice.npz")
    args = parser.parse_args()
    if (not RELEASE_START < args.release_slide_end_s < RELEASE_END
            or not args.release_slide_end_s < args.exit_rest_s <= 42 or min(args.windows_hz, args.course_hz) < 0
            or min(args.approach_m, args.release_m) <= 0
            or not np.isfinite(args.minimum_time_scale) or args.minimum_time_scale < 0):
        parser.error("The arm transition and the requested sampling rate must fit the course clock")
    if args.minimum_time_scale and not args.course_hz:
        parser.error("A stretched candidate requires a uniform full-course solve")
    exp = Experiment()
    course = LoweredCourse(exp.floor.box_size, args.root_drop_m)
    checker = GraspCheck(exp.geometry)
    motion = SplicedHandMotion(exp.robots, course, args.right, args.left, args.startup)
    seed_rows = None
    if args.arm_calibration:
        rows = json.loads(args.arm_calibration.read_text(encoding="utf-8"))["poses"]["1.86"]
        seed_rows = {role: {side: rows[role][side]["best"]["angle_by_name_rad"] for side in SIDE_NAMES}
                     for role in ROLE_NAMES}
    with np.load(args.baseline, allow_pickle=False) as archive:
        baseline = {name: archive[name] for name in ("time_s", "joint_angle_rad", "joint_name", "sample_pass")}
    original_times = baseline["time_s"]
    times = original_times
    if args.course_hz:
        times = np.arange(round(course.duration * args.course_hz) + 1) / args.course_hz
    elif args.windows_hz:
        hz = args.windows_hz
        regular = np.r_[np.arange(round(3.05 * hz) + 1) / hz,
                        np.arange(round(36.8 * hz), round(args.exit_rest_s * hz) + 1) / hz]
        canonical = {round(float(t), 11): t for t in times}
        for t in regular:
            canonical.setdefault(round(float(t), 11), t)
        times = np.array(sorted(canonical.values()))
    print(f"Preparing seated branches and checking {len(times)} original-clock poses", flush=True)
    motion.prepare(times, args.exit_rest_s, seed_rows, args.approach_m, args.release_m, args.release_slide_end_s)
    result, measured, _ = evaluate(exp, course, checker, motion, times)
    parts = {"grasp": np.flatnonzero(times <= 3.05),
             "release": np.flatnonzero((times >= 36.8) & (times <= max(args.exit_rest_s, RELEASE_END)))}
    original_parts = {"grasp": np.flatnonzero(original_times <= 3.05),
                      "release": np.flatnonzero((original_times >= 36.8) & (original_times <= 39.))}
    caps = joint_limits(exp.robots["Lead"], result["joint_name"])
    kinematics = complete_fields(result, course, motion)
    result.update(joint_interpolation="PCHIP over named joint angles and time_s",
                  event_time_s=sorted({*course.events, .81, .91, 1.55, 1.65,
                                       args.release_slide_end_s, args.exit_rest_s}))
    measured_failures = [row for row in measured if not row["passed"]]
    evidence = {
        "root_drop_m": args.root_drop_m,
        "exit_rest_s": args.exit_rest_s, "windows_hz": args.windows_hz, "course_hz": args.course_hz,
        "approach_m": args.approach_m, "release_m": args.release_m,
        "release_slide_end_s": args.release_slide_end_s,
        "held_arm_seed_source": args.arm_calibration.name if args.arm_calibration else None,
        "original": continuity(baseline, original_parts, caps), "spliced": continuity(result, parts, caps),
        "original_four_hand_pass": int(baseline["sample_pass"].sum()),
        "original_sample_count": len(original_times),
        "spliced_four_hand_pass": int(result["sample_pass"].sum()),
        "sample_count": len(times),
        "first_grasp_failure": measured_failures[0] if measured_failures else None,
        "failing_time_s": [row["time_s"] for row in measured_failures],
    }
    if args.course_hz:
        part = np.arange(len(times))
        evidence["whole_course_rates"] = continuity(result, {"course": part}, caps)["course"]
        evidence["whole_course_kinematics"] = trim_exceedances(
            _summary(course, times, result["joint_name"], caps, kinematics))
    if args.minimum_time_scale:
        evidence["retiming"] = stretch_reference(result, course, motion, caps, args.minimum_time_scale, 120)
    _save(args.output, args.samples, evidence, result)
    print(f"Four hands {evidence['spliced_four_hand_pass']}/{len(times)} passed. "
          f"Jump peaks {evidence['spliced']['grasp']['max_joint_step_deg']:.2f}° and "
          f"{evidence['spliced']['release']['max_joint_step_deg']:.2f}°", flush=True)


if __name__ == "__main__":
    main()
