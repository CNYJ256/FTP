"""Separate the front robot's two soles at the bedroom-alignment touchdown."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from continuous_followup import segment_rate_peaks
from g1_pose import chain_poses
from reverse_release import ease, load, rotation
from verify import make_verifier


def shift_stance(source, offset_m):
    data = load(source)
    exp, course, _, _, velocity, acceleration = make_verifier(1.0)
    robot = exp.robots["Lead"]
    times = data["original_time_s"]
    scale = float(data["time_scale"])
    names = list(data["joint_name"])
    if names != exp.joints:
        raise ValueError("Expected the same named G1 joint columns as the reference")
    robot_index = data["role"].tolist().index("Lead")
    side_index = data["side"].tolist().index("right")
    # Select the right-foot support that contains the two-foot overlap.
    swings = course.course.steps["Lead"]["right"]
    overlap = 26.26
    landing = next(i for i, (_, end, _) in enumerate(swings) if end > overlap) - 1
    first, down, _ = swings[landing]
    lift, last, _ = swings[landing + 1]
    if not first < down < overlap < lift < last:
        raise ValueError("The target overlap is outside the expected right-foot stance")

    leg = robot.legs["right"]
    member = [names.index(joint.name) for joint in leg]
    affected = np.flatnonzero((times > first) & (times < last))
    for i in affected:
        t = times[i]
        ramp = (ease((t - first) / (down - first)) if t < down else
                1 - ease((t - lift) / (last - lift)) if t > lift else 1)
        root = data["root_xyz_m"][i, robot_index]
        yaw = rotation(data["root_yaw_deg"][i, robot_index])
        target_world = data["foot_target_xyz_m"][i, robot_index, side_index]
        target_world[1] -= offset_m * ramp
        target_local = yaw.T @ (target_world - root)
        angles = robot._leg_angles("right", tuple(np.round(target_local, 5)))
        data["joint_angle_rad"][i, robot_index, member] = angles
        actual = chain_poses(np.eye(4), leg, angles)[-1][:3, 3]
        data["foot_actual_xyz_m"][i, robot_index, side_index] = root + yaw @ actual

    cubic = PchipInterpolator(times, data["joint_angle_rad"], axis=0)
    peaks = segment_rate_peaks(cubic, scale, names, velocity, acceleration)
    if any(item["limit_ratio"] > 1 for item in peaks.values()):
        raise ValueError(f"Corrected continuous angle curve exceeds existing rate limits: {peaks}")
    data.update(task_passed=False, sample_pass=np.zeros(len(times), bool),
                sample_pass_scope="Pending independent verification", validated_time_range_s=np.full(2, np.nan))
    details = {
        "role": "Lead", "foot": "right", "offset_world_xyz_m_at_stance": [0, -offset_m, 0],
        "swing_in_original_s": [first, down], "stance_original_s": [down, lift],
        "swing_out_original_s": [lift, last], "changed_native_poses": len(affected),
        "time_scale": scale, "duration_s": float(data["time_s"][-1]),
        "continuous_joint_peaks": peaks,
    }
    return data, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offset-m", type=float, default=.02)
    args = parser.parse_args()
    if not np.isfinite(args.offset_m) or args.offset_m <= 0:
        parser.error("Expected a finite positive lateral offset")
    data, details = shift_stance(args.source, args.offset_m)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **data)
    args.output.with_suffix(".json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(details, indent=2), flush=True)


if __name__ == "__main__":
    main()
