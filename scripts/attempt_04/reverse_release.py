"""Construct a retimed candidate that ungrips by reversing the measured approach."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from verify import ROLE_NAMES, SIDE_NAMES, make_verifier
from continuous import _landmarks
from continuous_followup import segment_rate_peaks
from g1_pose import axis_matrix
from trajectory import LEAD_RETREAT_START, RELEASE_END, RELEASE_START


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def rotation(degrees):
    return axis_matrix(2, np.deg2rad(degrees))[:3, :3]


def ease(amount):
    return amount**3 * (10 + amount * (-15 + 6 * amount))


def approach_curve(approach, field):
    selected = approach["time_s"] <= 3.05
    return PchipInterpolator(approach["time_s"][selected], approach[field][selected], axis=0)


def build(baseline_path, approach_path, turn_scale, reverse_end):
    data, approach = load(baseline_path), load(approach_path)
    exp, course, _, _, velocity, acceleration = make_verifier(1.0)
    names = exp.joints
    if (list(data["joint_name"]) != names or list(approach["joint_name"]) != names
            or tuple(data["role"]) != ROLE_NAMES or tuple(approach["role"]) != ROLE_NAMES
            or tuple(data["side"]) != SIDE_NAMES or tuple(approach["side"]) != SIDE_NAMES):
        raise ValueError("Expected matching named G1 pose columns for the baseline and approach")
    times = data["original_time_s"].copy()
    if times[0] != 0 or times[-1] != 42 or not np.allclose(np.diff(times), 1 / 120):
        raise ValueError("Expected a complete source on the original uniform 120 Hz grid")
    data["wrist_grasp_marker_m"] = approach["wrist_grasp_marker_m"]
    curves = {field: approach_curve(approach, field) for field in
              ("joint_angle_rad", "grip_weight", "root_xyz_m", "root_yaw_deg", "carton_xyz_m", "carton_yaw_deg")}
    early = times <= 3.05
    for field in ("joint_angle_rad", "grip_weight"):
        data[field][early] = curves[field](times[early])

    joint_index = {name: i for i, name in enumerate(names)}
    # Preserve the current leg support plan. Only the root and upper-body pose
    # are carried over from the known approach relative to the final carton.
    upper = [i for i, name in enumerate(names) if not any(part in name for part in ("hip", "knee", "ankle"))]
    final_pose = None
    for i in np.flatnonzero((times >= RELEASE_START) & (times <= LEAD_RETREAT_START)):
        t = float(times[i])
        if t <= RELEASE_END:
            amount = ease(np.clip((t - RELEASE_START) / (RELEASE_END - RELEASE_START), 0, 1))
            source_t = 1.9 + (reverse_end - 1.9) * amount
            source_angles = curves["joint_angle_rad"](source_t)
            source_yaw = curves["carton_yaw_deg"](source_t)
            yaw_change = data["carton_yaw_deg"][i] - source_yaw
            source_position = curves["root_xyz_m"](source_t) - curves["carton_xyz_m"](source_t)
            root = source_position @ rotation(yaw_change).T + data["carton_xyz_m"][i]
            root_yaw = curves["root_yaw_deg"](source_t) + yaw_change
            upper_angles = source_angles[:, upper]
            closed = curves["grip_weight"](source_t)
            final_pose = root, root_yaw, upper_angles, closed
        else:
            if final_pose is None:
                raise ValueError("No sampled endpoint of the reversed reach")
            amount = ease(np.clip((t - RELEASE_END) / (LEAD_RETREAT_START - RELEASE_END), 0, 1))
            root, root_yaw, upper_angles, closed = final_pose
            root = (1 - amount) * root + amount * data["root_xyz_m"][i]
            root_yaw = (1 - amount) * root_yaw + amount * data["root_yaw_deg"][i]
            upper_angles = (1 - amount) * upper_angles + amount * data["joint_angle_rad"][i][:, upper]
            closed = (1 - amount) * closed
        data["root_xyz_m"][i], data["root_yaw_deg"][i], data["grip_weight"][i] = root, root_yaw, closed
        data["joint_angle_rad"][i][:, upper] = upper_angles
        for r, role in enumerate(ROLE_NAMES):
            robot = exp.robots[role]
            for s, side in enumerate(SIDE_NAMES):
                target = rotation(root_yaw[r]).T @ (data["foot_target_xyz_m"][i, r, s] - root[r])
                indices = [joint_index[j.name] for j in robot.legs[side]]
                data["joint_angle_rad"][i, r, indices] = robot._leg_angles(side, tuple(np.round(target, 5)))

    for i in np.flatnonzero(early | ((times >= RELEASE_START) & (times <= LEAD_RETREAT_START))):
        for r, role in enumerate(ROLE_NAMES):
            sample = replace(course.sample(times[i], role), robot_root=data["root_xyz_m"][i, r],
                             robot_yaw=data["root_yaw_deg"][i, r])
            markers = dict(zip(SIDE_NAMES, data["wrist_grasp_marker_m"][r]))
            hand, foot, _ = _landmarks(exp.robots[role], sample, dict(zip(names, data["joint_angle_rad"][i, r])),
                                      lambda _sample, side: markers[side])
            data["hand_actual_xyz_m"][i, r], data["foot_actual_xyz_m"][i, r] = hand, foot
            data["hand_target_xyz_m"][i, r] = hand

    angle_path = PchipInterpolator(times, data["joint_angle_rad"], axis=0)
    extremes = segment_rate_peaks(angle_path, 1., names, velocity, acceleration)
    required = max(extremes["velocity_rad_s"]["limit_ratio"], np.sqrt(extremes["acceleration_rad_s2"]["limit_ratio"]))
    scale = max(turn_scale, np.ceil(100 * 1.03 * required) / 100)
    events = np.unique(np.r_[data["event_original_time_s"], RELEASE_START, RELEASE_END, LEAD_RETREAT_START])
    data.update(time_scale=scale, time_s=times * scale, original_time_s=times, event_time_s=events * scale,
                event_original_time_s=events, task_passed=False, sample_pass=np.zeros(len(times), bool),
                sample_pass_scope="Pending independent verification",
                validated_time_range_s=np.full(2, np.nan))
    info = {"time_scale": float(scale), "duration_s": float(times[-1] * scale),
            "release_original_s": [RELEASE_START, RELEASE_END], "reverse_approach_s": [1.9, reverse_end],
            "retreat_start_original_s": LEAD_RETREAT_START,
            "continuous_joint_peaks": segment_rate_peaks(angle_path, scale, names, velocity, acceleration)}
    return data, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--approach", type=Path, default=Path("data/attempt_04/grasp_followup_short_adjusted.npz"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reverse-end", type=float, default=.81)
    parser.add_argument("--minimum-time-scale", type=float, default=6.)
    args = parser.parse_args()
    if not 0 <= args.reverse_end < 1.55 or not np.isfinite(args.minimum_time_scale) or args.minimum_time_scale <= 0:
        parser.error("Choose an approach endpoint before contact and a positive time scale")
    data, info = build(args.baseline, args.approach, args.minimum_time_scale, args.reverse_end)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **data)
    with np.load(args.output, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["joint_angle_rad"], data["joint_angle_rad"])
    args.output.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
