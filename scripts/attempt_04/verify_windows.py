"""Independently reconstruct the candidate grasp windows and list every self-collision pair."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from verify import (INTERPOLATED, OUTPUT, ROLE_NAMES, SIDE_NAMES, check_frame, make_verifier,
                    names_in_order)
from collision import self_conflicts


def inspect(path):
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    exp, course, grasp, sole, *_ = make_verifier(1.0)
    if (names_in_order(data["role"], ROLE_NAMES) != list(range(len(ROLE_NAMES)))
            or names_in_order(data["side"], SIDE_NAMES) != list(range(len(SIDE_NAMES)))
            or list(data["joint_name"]) != exp.joints):
        raise ValueError("Candidate pose columns differ from the expected role, side or joint order")
    times = data["time_s"]
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Expected finite and strictly increasing candidate timestamps")

    self_pairs, external, first = Counter(), Counter(), {}
    all_passed = grasp_passed = 0
    grip_max = foot_max = support_height_max = 0.0
    for i, t in enumerate(times):
        row = {name: data[name][i] for name in INTERPOLATED if name in data}
        if "grip_weight" not in row:
            row["grip_weight"] = np.array([course.sample(t, role).grip_weight for role in ROLE_NAMES])
        if "hand_target_xyz_m" not in row:
            row["hand_target_xyz_m"] = row["hand_grasp_xyz_m"]
        frame, balls, _, grip = check_frame(exp, course, grasp, sole, float(t), row, data["wrist_grasp_marker_m"])
        grasp_passed += grip["passed"]
        intersections = self_conflicts(exp.geometry, exp.time_code)
        for entries in intersections.values():
            for hit in entries:
                pair = tuple(hit["pair"])
                self_pairs[pair] += 1
                first.setdefault(pair, (float(t), float(hit["signed_distance_m"])))
        scene_failures = [name for name, check in frame.geometry.items()
                          if check["collision"] and not name.endswith("_self")]
        external.update(scene_failures)
        grip_error = np.max(np.where(frame.hold[:, None],
                                     np.linalg.norm(frame.hand_actual - frame.grasp_target, axis=-1), 0))
        foot_error = np.linalg.norm(frame.foot_actual - frame.foot_target, axis=-1).max()
        sole_error = np.max(np.where(frame.support, np.abs(balls), np.maximum(0, -balls)))
        all_passed += int(bool(grip["passed"] and not any(intersections.values()) and not scene_failures
                               and max(grip_error, foot_error, sole_error) <= 0.002))
        grip_max, foot_max = max(grip_max, grip_error), max(foot_max, foot_error)
        support_height_max = max(support_height_max, sole_error)
    return {
        "source": path.name, "source_sha256": sha256(path.read_bytes()).hexdigest(),
        "sample_count": len(times), "grasp_passed": grasp_passed,
        "passed_geometry_and_tracking": all_passed,
        "maximum_grasp_tracking_error_m": float(grip_max), "maximum_foot_tracking_error_m": float(foot_max),
        "maximum_support_height_error_m": float(support_height_max),
        "self_collision_pairs": [
            {"pair": pair, "samples": count, "first_time_s": first[pair][0], "first_distance_m": first[pair][1]}
            for pair, count in self_pairs.items()
        ],
        "external_collision_samples": dict(external),
        "scope": "Original PhysX-based geometry plus the four-hand check; no temporal interpolation or derivative test",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUTPUT / "grasp_followup_windows.npz")
    parser.add_argument("--output", type=Path, default=OUTPUT / "followup_window_validation.json")
    args = parser.parse_args()
    result = inspect(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Grasp passed {result['grasp_passed']}/{result['sample_count']}, "
          f"geometry and tracking passed {result['passed_geometry_and_tracking']}/{result['sample_count']}. "
          f"Saved {args.output}")


if __name__ == "__main__":
    main()
