"""Read closed-loop navigation trials and recompute the motion and geometry checks."""

import argparse
import json
from pathlib import Path

import numpy as np

from navigation import yaw_from_xyzw, wrap_angle
from verify import LIMITS, check_policy_clock, check_trial, phases, read_trial


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify(directory, check_geometry):
    trace, run = read_trial(directory)
    nav = run["navigation"]
    result = check_trial(trace, run)
    phase = phases(trace["time_s"], run)
    with np.load(directory / "policy_trace.npz", allow_pickle=False) as archive:
        policy = dict(archive)
    result["policy_trace_alignment"] = check_policy_clock(trace, run, policy)
    command = policy["command"]
    increments = np.diff(np.vstack((np.zeros(3), command)), axis=0) * run["control_hz"]
    modes = policy["mode"]
    result["navigation"] = {
        "termination_reason": run["termination_reason"],
        "capture_reached": nav["capture_reached"],
        "mode_switches": [{"time_s": float(policy["time_s"][i]), "mode": str(modes[i])}
                          for i in np.flatnonzero(modes[1:] != modes[:-1]) + 1],
        "maximum_linear_command_mps": float(np.linalg.norm(command[:, :2], axis=1).max()),
        "maximum_linear_command_acceleration_mps2": float(np.linalg.norm(increments[:, :2], axis=1).max()),
        "maximum_angular_command_rad_s": float(np.abs(command[:, 2]).max()),
        "maximum_angular_command_acceleration_rad_s2": float(np.abs(increments[:, 2]).max()),
    }
    if run["task"] == "stand":
        # plan01's stand row specifies 30 s with double support and no fall.
        # Preserve the original plan's stricter standing speed check above.
        fraction = float((trace["foot_normal_n"] >= LIMITS["foot_normal_n"]).all(axis=1).mean())
        result["navigation"]["standing_30s"] = {
            "double_support_fraction": fraction,
            "minimum_double_support_fraction": LIMITS["double_support_fraction"],
            "samples": len(trace["time_s"]),
            "duration_s": float(trace["time_s"][-1]),
            "passed": (trace["time_s"][-1] >= LIMITS["standing_duration_s"] - 1e-8
                       and fraction >= LIMITS["double_support_fraction"]
                       and not any(failure["check"] in {"pelvis_height", "pelvis_tilt", "unexpected_ground_contact"}
                                   for failure in result["failures"])),
        }
    thresholds = (
        ("linear_command_limit", np.linalg.norm(command[:, :2], axis=1),
         run["speed"] if not run["task"].startswith("turn_") else 0.0),
        ("linear_command_acceleration_limit", np.linalg.norm(increments[:, :2], axis=1),
         nav["settings"]["linear_acceleration_mps2"]),
        ("angular_command_limit", np.abs(command[:, 2]), nav["settings"]["yaw_limit_rad_s"]),
        ("angular_command_acceleration_limit", np.abs(increments[:, 2]),
         nav["settings"]["angular_acceleration_rad_s2"]),
    )
    for check, values, threshold in thresholds:
        exceeded = np.flatnonzero(values > threshold + 1e-6)
        if len(exceeded):
            i = int(exceeded[0])
            time_s = float(policy["time_s"][i])
            step = int(np.searchsorted(trace["time_s"], time_s))
            result["failures"].append(dict(check=check, value=float(values[i]), limit=threshold,
                                           component="WBC command", time_s=time_s, step=step, phase=str(phase[step])))
    if run["task"] != "stand" and nav["goal_xy_m"] is not None:
        final_xy = trace["root_pos_m"][-1, :2]
        absolute_yaw_error = abs(np.rad2deg(wrap_angle(yaw_from_xyzw(trace["root_quat_xyzw"][-1])
                                                       - nav["goal_yaw_rad"])))
        endpoint_error = float(np.linalg.norm(final_xy - nav["goal_xy_m"]))
        result["navigation"].update(planner_endpoint_error_m=endpoint_error,
                                    world_heading_error_deg=float(absolute_yaw_error))
        turning = run["task"].startswith("turn_")
        check, value, threshold = (("world_endpoint_yaw", absolute_yaw_error, LIMITS["turn_yaw_error_deg"])
                                   if turning else ("planar_endpoint_error", endpoint_error, LIMITS["endpoint_error_m"]))
        if value > threshold:
            result["failures"].append(dict(check=check, value=float(value), limit=threshold, component="pelvis",
                                           time_s=float(trace["time_s"][-1]), step=len(trace["time_s"]) - 1,
                                           phase=str(phase[-1])))
    result["geometry_passed"] = None
    if check_geometry and run["arm_mode"] == "carry":
        from geometry_feedback import audit

        joint_map = json.loads((directory / "joint_map.json").read_text(encoding="utf-8"))
        geometry = audit(trace, run, joint_map)
        write_json(directory / "verification_geometry.json", geometry)
        result["geometry_passed"] = geometry["passed"]
        if geometry["first_failure"] is not None:
            result["failures"].append(geometry["first_failure"])
    result["failures"].sort(key=lambda failure: failure["step"])
    result["first_failure"] = result["failures"][0] if result["failures"] else None
    result["passed"] = not result["failures"]
    write_json(directory / "verification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="One closed-loop trial or a directory of closed-loop trials")
    parser.add_argument("--geometry", action="store_true", help="Recompute all measured hold-arm poses against torso colliders")
    parser.add_argument("--missing-only", action="store_true", help="Reuse archived verdicts when the requested checks are present")
    args = parser.parse_args()
    paths = sorted(args.root.rglob("run.json"))
    if not paths:
        parser.error("No run.json records found")
    for path in paths:
        verdict_path = path.parent / "verification.json"
        if args.missing_only and verdict_path.is_file():
            existing = json.loads(verdict_path.read_text(encoding="utf-8"))
            run = json.loads(path.read_text(encoding="utf-8"))
            need_geometry = args.geometry and run["arm_mode"] == "carry"
            if "navigation" in existing and (not need_geometry or existing.get("geometry_passed") is not None):
                continue
        result = verify(path.parent, args.geometry)
        print(f"{path.parent}: pass={result['passed']} geometry={result['geometry_passed']} "
              f"samples={result['samples']} first_failure={result['first_failure']}", flush=True)


if __name__ == "__main__":
    main()
