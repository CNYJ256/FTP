"""Stretch the time of the grounded dual-G1 course and repeat kinematic checks."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import gettempdir

import numpy as np
from pxr import Usd
from scipy.interpolate import PchipInterpolator

from continuous import (ACCEL_RAMP_S, GroundedCourse, OUTPUT, ROOT, ROLE_NAMES, SIDE_NAMES,
                        G1Pose, Timeline, axis_matrix, g1_asset, joint_limits,
                        _joint_names, _read_motion, _save, _summary)
from motion import SIDES


SOURCE = Path(gettempdir()) / "isaac-attempt04-continuous-course.npz"
ARCHIVE = ROOT / "data/attempt_03/reference_motion.npz"
DEFAULT_SCALE = 3.70


class RetimedCourse:
    """Evaluate the original spatial course and its event labels on a new clock."""

    def __init__(self, course, scale):
        self.course = course
        self.scale = scale
        self.box_size = course.box_size
        self.duration = course.duration * scale
        self.original_events = np.array(sorted({*course.events, 1.55, 1.65}))
        self.events = self.original_events * scale

    def original_time(self, elapsed_s):
        original = elapsed_s / self.scale
        index = int(np.searchsorted(self.original_events, original))
        for event in self.original_events[max(0, index - 1):index + 1]:
            if abs(original - event) <= 1e-11:
                return float(event)
        return original

    def carton(self, elapsed_s):
        return self.course.carton(self.original_time(elapsed_s))

    def sample(self, elapsed_s, role):
        sample = self.course.sample(self.original_time(elapsed_s), role)
        return replace(sample, seconds=elapsed_s)

    def phase(self, elapsed_s):
        return self.course.phase(self.original_time(elapsed_s))

    def support_at(self, elapsed_s, role):
        return self.course.support_at(self.original_time(elapsed_s), role)

    def grasp_active(self, elapsed_s, role):
        return self.course.grasp_active(self.original_time(elapsed_s), role)

    def handle_contact(self, elapsed_s, role):
        return self.course.handle_contact(self.original_time(elapsed_s), role)


def segment_rate_peaks(spline, scale, names, velocity_limit, acceleration_limit):
    """Check exact extrema on each cubic joint segment, including one-sided accelerations."""
    cubic, quadratic, linear, _ = spline.c
    widths = np.diff(spline.x)[:, None, None]
    stationary = np.clip(np.divide(-quadratic, 3 * cubic, out=np.zeros_like(cubic), where=cubic != 0),
                         0, widths)
    speed = np.abs(np.stack((linear, (3 * cubic * widths + 2 * quadratic) * widths + linear,
                             (3 * cubic * stationary + 2 * quadratic) * stationary + linear)))
    acceleration = np.abs(np.stack((2 * quadratic, 6 * cubic * widths + 2 * quadratic)))
    speed_times = np.broadcast_arrays(np.zeros_like(widths), widths, stationary)
    acceleration_times = (np.zeros_like(widths), widths)

    def peak(values, limits, offsets, power):
        ratio = values / limits
        endpoint, segment, role, joint = np.unravel_index(ratio.argmax(), ratio.shape)
        offset = np.broadcast_to(offsets[endpoint], cubic.shape)[segment, role, joint]
        original = float(spline.x[segment] + offset)
        return {"original_time_s": original, "time_s": original * scale,
                "original_segment_s": spline.x[segment:segment + 2].tolist(),
                "role": ROLE_NAMES[role], "joint": names[joint],
                "magnitude": float(values[endpoint, segment, role, joint] / scale**power),
                "limit": float(limits[joint]), "limit_ratio": float(ratio.max() / scale**power)}

    return {"velocity_rad_s": peak(speed, velocity_limit, speed_times, 1),
            "acceleration_rad_s2": peak(acceleration, acceleration_limit, acceleration_times, 2)}


def export_pose_fields(course, times, motion):
    samples = [[course.sample(t, role) for role in ROLE_NAMES] for t in times]
    phase = [course.phase(t) for t in times]
    carton_xyz, carton_yaw = zip(*(course.carton(t) for t in times))
    hand_targets = []
    for pair in samples:
        hand_targets.append([])
        for sample in pair:
            rotation = axis_matrix(2, np.deg2rad(sample.robot_yaw))[:3, :3]
            relaxed = [rotation @ (.14, sign * .19, -.046) + sample.robot_root for sign in SIDES.values()]
            weight = sample.grip_weight
            hand_targets[-1].append([(1 - weight) * base + weight * sample.grips[side]
                                     for side, base in zip(SIDE_NAMES, relaxed)])
    return {"phase": phase, "carton_xyz_m": carton_xyz, "carton_yaw_deg": carton_yaw,
            "carton_size_m": course.box_size,
            "root_xyz_m": [[sample.robot_root for sample in pair] for pair in samples],
            "root_yaw_deg": [[sample.robot_yaw for sample in pair] for pair in samples],
            "grip_weight": [[sample.grip_weight for sample in pair] for pair in samples],
            "handle_contact": [[course.handle_contact(t, role) for role in ROLE_NAMES] for t in times],
            "hand_target_xyz_m": hand_targets, **motion}


def control_grid(duration, frequency_hz):
    count = int(np.floor(duration * frequency_hz + 1e-10))
    times = np.arange(count + 1) / frequency_hz
    if abs(times[-1] - duration) <= 1e-10:
        times[-1] = duration
        return times
    return np.r_[times, duration]


def read_source(path, course, names):
    with np.load(path, allow_pickle=False) as data:
        native, angles = data["time_s"], data["joint_angle_rad"]
        if (list(data["role"]) != list(ROLE_NAMES) or list(data["side"]) != list(SIDE_NAMES)
                or list(data["joint_name"]) != names
                or angles.shape != (len(native), len(ROLE_NAMES), len(names))
                or native.ndim != 1 or native[0] != 0 or native[-1] != course.duration
                or not np.isfinite(native).all() or not np.isfinite(angles).all()
                or not np.all(np.diff(native) > 0)):
            raise ValueError("Expected the named grounded reference on the original course clock")
        return native, angles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--time-scale", type=float, default=DEFAULT_SCALE)
    parser.add_argument("--ankle-lowering-m", type=float, default=.003)
    parser.add_argument("--control-hz", type=int, default=120)
    parser.add_argument("--output", type=Path, default=OUTPUT / "continuous_followup.json")
    parser.add_argument("--samples", type=Path,
                        default=Path(gettempdir()) / "isaac-attempt04-continuous-followup.npz")
    args = parser.parse_args()
    if not np.isfinite(args.time_scale) or args.time_scale <= 0 or args.control_hz < 1:
        parser.error("The time scale and control frequency must be positive and finite")

    original = GroundedCourse(Timeline().box_size, ankle_lowering_m=args.ankle_lowering_m)
    course = RetimedCourse(original, args.time_scale)
    robot = G1Pose(Usd.Stage.CreateInMemory(), g1_asset())
    names = _joint_names(robot)
    limits = joint_limits(robot, names)
    if not args.source.is_file():
        parser.error(f"Missing {args.source}. Generate it with continuous.py --full.")
    native, angles = read_source(args.source, original, names)
    spline = PchipInterpolator(native, angles, axis=0, extrapolate=False)
    with np.load(ARCHIVE, allow_pickle=False) as archive:
        original_archive = archive["time_s"]
    times_by_grid = {"scaled_source_knots": native * course.scale,
                     "scaled_attempt03_samples": original_archive * course.scale,
                     "control": control_grid(course.duration, args.control_hz)}

    tests = {}
    arrays = {"role": ROLE_NAMES, "side": SIDE_NAMES, "joint_name": names, "time_scale": course.scale,
              "time_s": times_by_grid["scaled_source_knots"], "original_time_s": native,
              "event_time_s": course.events, "event_original_time_s": course.original_events,
              "control_hz": args.control_hz, "ankle_lowering_m": args.ankle_lowering_m,
              "joint_interpolation": "PCHIP over named joint angles and time_s",
              "coordinate_frame": "USD right-handed world, +Z up. Positions m, yaw deg, joint angles rad.",
              "source": "grounded Attempt 04-B kinematic reference, uniform retiming of the spatial course"}
    for label, times in times_by_grid.items():
        source_times = np.clip(times / course.scale, native[0], native[-1])
        posed_angles = angles if label == "scaled_source_knots" else spline(source_times)
        motion = _read_motion(course, times, names, posed_angles)
        tests[label] = _summary(course, times, names, limits, motion)
        for record in tests[label].values():
            if isinstance(record, dict):
                record.pop("exceedance_ranges")
        if label == "scaled_source_knots":
            arrays.update(export_pose_fields(course, times, motion))
        print(f"{label}: {len(times)} poses, "
              f"{tests[label]['joint_acceleration_rad_s2']['intervals_over_limit']} acceleration violations", flush=True)

    unscaled_rates = segment_rate_peaks(spline, 1, names, *limits[1:])
    scaled_rates = segment_rate_peaks(spline, course.scale, names, *limits[1:])
    passed = (all(record["intervals_over_limit"] == 0 for grid in tests.values()
                  for record in grid.values() if isinstance(record, dict))
              and all(peak["limit_ratio"] <= 1 for peak in scaled_rates.values()))
    evidence = {
        "source_npz": args.source.name, "source_sha256": sha256(args.source.read_bytes()).hexdigest(),
        "scope": "Joint limits, acceleration, tracking and support under a common clock",
        "original_duration_s": original.duration, "duration_s": course.duration,
        "elapsed_time_formula": "retimed time = original time * time_scale",
        "time_scale": course.scale, "kinematics_passed": passed,
        "control_hz": args.control_hz, "ankle_lowering_m": args.ankle_lowering_m,
        "acceleration_limit_source": f"Stock joint velocity divided by a {ACCEL_RAMP_S} s ramp",
        "continuous_pchip_unscaled": unscaled_rates, "continuous_pchip_retimed": scaled_rates,
        "grids": tests,
    }
    arrays["kinematics_passed"] = passed
    _save(args.output, args.samples, evidence, arrays)
    print(f"Retimed course {course.duration:.2f} s, kinematics_passed={passed}", flush=True)


if __name__ == "__main__":
    main()
