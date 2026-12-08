"""Recompute the Attempt 06 unloaded gait acceptance from archived PhysX feedback."""

import argparse
import json
from pathlib import Path

import numpy as np


SIDES = ("left", "right")
TRANSLATION = {"forward": (1, 0), "backward": (-1, 0), "left": (0, 1), "right": (0, -1)}
TURNS = {"turn_left": 1, "turn_right": -1}
LIMITS = {
    "standing_duration_s": 30.0,
    "stop_recovery_s": 2.0,
    "stop_observation_s": 1.0,
    "foot_normal_n": 10.0,
    "double_support_fraction": 0.95,
    "base_speed_mps": 0.05,
    "base_min_height_m": 0.45,
    "base_tilt_deg": 45.0,
    "endpoint_error_m": 0.10,
    "cross_track_m": 0.15,
    "turn_yaw_error_deg": 10.0,
    "turn_translation_m": 0.15,
    "wrist_position_error_m": 0.030,
}
TIME_ATOL_S = 1e-7


def read_trial(directory):
    run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    with np.load(directory / "trace.npz", allow_pickle=False) as archive:
        trace = dict(archive)
    return trace, run


def check_policy_clock(trace, run, policy):
    """Join each policy cycle to its input feedback and all post-command physics rows."""
    joints = run["joint_names"]
    observed = run["policy_observation_joint_names"]
    action = run["policy_action_joint_names"]
    columns = [joints.index(name) for name in observed]
    time = trace["time_s"]
    dt = float(run["time_step_s"])
    rate = float(run["control_hz"])
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Expected a positive finite control_hz")
    period = 1 / rate
    stride = round(period / dt)
    if not np.isclose(stride * dt, period, rtol=0, atol=TIME_ATOL_S) or stride < 1:
        raise ValueError("Policy period must be a whole number of physics steps")
    before = np.arange(stride - 1, len(time) - 1, stride)
    m = len(before)
    if run["policy_samples"] != m or policy.get("time_s", np.empty(0)).shape != (m,):
        raise ValueError("Policy cycles do not match the run clock and physics trace")
    if not m:
        return {"aligned": True, "policy_samples": 0, "physics_steps_per_policy_update": stride}
    if not np.allclose(policy["time_s"], time[before], rtol=0, atol=TIME_ATOL_S):
        raise ValueError("Policy timestamps differ from the input feedback timestamps")
    fields = {"qpos_rad": trace["qpos_rad"][before][:, columns],
              "qvel_rad_s": trace["qvel_rad_s"][before][:, columns],
              "base_quat_xyzw": trace["root_quat_xyzw"][before]}
    for key, expected in fields.items():
        if not np.array_equal(policy[key], expected):
            raise ValueError(f"Policy {key} differs from its named PhysX feedback at policy timestamps")
    quat = fields["base_quat_xyzw"].astype(float)
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    omega_world = trace["root_ang_vel_rad_s"][before]
    inverse_axis = -quat[:, :3]
    correction = 2 * np.cross(inverse_axis, omega_world)
    expected_omega_body = omega_world + quat[:, 3, None] * correction + np.cross(inverse_axis, correction)
    if not np.allclose(policy["omega_body_rad_s"], expected_omega_body, rtol=1e-6, atol=1e-6):
        raise ValueError("Policy angular velocity differs from the inverse-rotated world feedback")
    if policy["raw_action"].shape != (m, len(action)) or not np.isfinite(policy["raw_action"]).all():
        raise ValueError("Expected a finite policy action for each action joint and policy cycle")
    if policy["observation"].shape[0] != m or not np.isfinite(policy["observation"]).all():
        raise ValueError("Expected one finite policy observation vector per cycle")
    applied = trace["drive_target_rad"][stride:]
    source = np.arange(len(applied)) // stride
    for key, actual, expected in (
        ("drive_target_rad", applied, policy["applied_target_rad"][source]),
        ("command", trace["command"][stride:], policy["command"][source]),
    ):
        if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=0, atol=1e-6):
            raise ValueError(f"{key} does not match the held value from the issuing policy cycle")
    return {"aligned": True, "policy_samples": m, "physics_steps_per_policy_update": stride,
            "last_policy_time_s": float(policy["time_s"][-1])}


def validate_trace(trace, run):
    time = trace["time_s"]
    if time.ndim != 1 or not len(time) or time.dtype.kind not in "iuf" or not np.isfinite(time).all():
        raise ValueError("Expected nonempty finite physics timestamps")
    n = len(time)
    dt = float(run["time_step_s"])
    if not np.isfinite(dt) or dt <= 0 or not np.allclose(np.diff(time), dt, rtol=0, atol=TIME_ATOL_S):
        raise ValueError("Physics observation times must increment by one physics step")
    if run.get("samples", n) != n:
        raise ValueError("Trace length differs from run.json")
    keys = {
        "root_pos_m": (n, 3),
        "root_quat_xyzw": (n, 4),
        "root_lin_vel_mps": (n, 3),
        "command": (n, 3),
        "foot_normal_n": (n, 2),
        "foot_pos_m": (n, 2, 3),
    }
    if run["arm_mode"] == "carry":
        keys.update(wrist_pos_torso_m=(n, 2, 3), wrist_target_torso_m=(n, 2, 3))
    for key, shape in keys.items():
        value = trace[key]
        if value.shape != shape or value.dtype.kind not in "iuf" or not np.isfinite(value).all():
            raise ValueError(f"{key} must be finite with shape {shape}")
    if not np.allclose(np.linalg.norm(trace["root_quat_xyzw"], axis=1), 1, rtol=0, atol=1e-4):
        raise ValueError("Expected unit root quaternions in XYZW order")
    flags = trace["unexpected_ground_contact"]
    if flags.shape != (n,) or flags.dtype.kind != "b":
        raise ValueError("Expected one boolean unexpected_ground_contact flag per observation")
    if "ground_contact_links" in trace:
        links = trace["ground_contact_links"]
        names = run["link_names"]
        if links.shape != (n, len(names)) or links.dtype.kind != "b" or len(set(names)) != len(names):
            raise ValueError("ground_contact_links must be boolean columns matching unique link_names")
        feet = {f"{side}_ankle_roll_link" for side in SIDES}
        nonfoot = [str(name).rsplit("/", 1)[-1] not in feet for name in names]
        if not np.array_equal(flags, links[:, nonfoot].any(axis=1)):
            raise ValueError("Unexpected ground contact flags disagree with contact link columns")
    return dt


def phases(time, run):
    if run["task"] == "stand":
        return np.full(len(time), "stand")
    start, stop = (float(run[key]) for key in ("command_start_s", "stop_start_s"))
    return np.where(time <= start + TIME_ATOL_S, "pre_command",
                    np.where(time <= stop + TIME_ATOL_S, "move", "stop"))


def endpoint_index(time, limit):
    return min(int(np.searchsorted(time, limit - TIME_ATOL_S)), len(time) - 1)


def true_runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def check_trial(trace, run):
    dt = validate_trace(trace, run)
    task = run["task"]
    if task not in ("stand", *TRANSLATION, *TURNS):
        raise ValueError(f"Unsupported task {task!r}")
    if run["arm_mode"] not in ("natural", "carry"):
        raise ValueError(f"Unsupported arm mode {run['arm_mode']!r}")
    time = trace["time_s"]
    phase = phases(time, run)
    if "phase" in trace:
        if trace["phase"].shape != time.shape or trace["phase"].dtype.kind != "U":
            raise ValueError("phase must be a string vector aligned to time_s")
        phase = trace["phase"]
    failures = {}
    metrics = {}

    def sample(index, value=None, limit=None, component=None, **details):
        result = {"step": int(index), "time_s": float(time[index]), "phase": str(phase[index]), **details}
        if value is not None:
            result["value"] = float(value)
        if limit is not None:
            result["limit"] = limit
        if component is not None:
            result["component"] = component
        return result

    def first_exceeded(name, values, limit, indices, component, *, below=False):
        indices = np.asarray(indices)
        selected = values[indices]
        violations = np.flatnonzero(selected < limit if below else selected > limit)
        if len(violations):
            index = indices[violations[0]]
            failures[name] = sample(index, values[index], limit, component)

    def peak(values, indices, component=None):
        index = indices[np.argmax(values[indices])]
        return sample(index, values[index], component=component)

    position = trace["root_pos_m"]
    velocity = trace["root_lin_vel_mps"]
    speed = np.linalg.norm(velocity, axis=1)
    command = trace["command"]
    x, y, z, w = trace["root_quat_xyzw"].T
    yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    up_z = np.clip(1 - 2 * (x * x + y * y), -1, 1)
    tilt = np.rad2deg(np.arccos(up_z))
    force = trace["foot_normal_n"]
    foot_loaded = force >= LIMITS["foot_normal_n"]
    both_loaded = foot_loaded.all(axis=1)
    all_samples = np.arange(len(time))
    first_exceeded("pelvis_height", position[:, 2], LIMITS["base_min_height_m"], all_samples, "pelvis", below=True)
    first_exceeded("pelvis_tilt", tilt, LIMITS["base_tilt_deg"], all_samples, "pelvis")
    metrics["lowest_pelvis_height_m"] = sample(np.argmin(position[:, 2]), np.min(position[:, 2]), component="pelvis")
    metrics["max_pelvis_tilt_deg"] = peak(tilt, all_samples, "pelvis")
    unexpected = np.flatnonzero(trace["unexpected_ground_contact"])
    if len(unexpected):
        index = unexpected[0]
        links = []
        if "ground_contact_links" in trace:
            links = [str(name) for name, active in zip(run["link_names"], trace["ground_contact_links"][index])
                     if active and str(name).rsplit("/", 1)[-1] not in
                     {"left_ankle_roll_link", "right_ankle_roll_link"}]
        failures["unexpected_ground_contact"] = sample(
            index, int(bool(trace["unexpected_ground_contact"][index])), 0,
            ", ".join(links) or "non-foot body",
        )

    if run["arm_mode"] == "carry":
        error = np.linalg.norm(trace["wrist_pos_torso_m"] - trace["wrist_target_torso_m"], axis=2)
        metrics["max_wrist_position_error_m"] = {
            side: peak(error[:, i], all_samples, side + " wrist") for i, side in enumerate(SIDES)
        }
        for i, side in enumerate(SIDES):
            first_exceeded(f"{side}_wrist_position", error[:, i], LIMITS["wrist_position_error_m"],
                           all_samples, side + " wrist")

    stand = task == "stand"
    stop = float(run.get("stop_start_s", 0.0)) if stand else float(run["stop_start_s"])
    start = float(run.get("command_start_s", stop if stand else 0.0))
    if not np.isfinite([start, stop]).all() or stop < start or stop < time[0] - dt - TIME_ATOL_S:
        raise ValueError("Expected ordered command_start_s and stop_start_s on the trial clock")
    recovery_end = stop + LIMITS["stop_recovery_s"]
    expected_end = (start + LIMITS["standing_duration_s"] if stand
                    else recovery_end + LIMITS["stop_observation_s"])
    metrics["required_end_time_s"] = expected_end
    if time[-1] < expected_end - TIME_ATOL_S:
        failures["duration"] = sample(len(time) - 1, time[-1], expected_end, "trial clock")

    stopped = np.flatnonzero((time > stop + TIME_ATOL_S) & (time <= expected_end + TIME_ATOL_S))
    zero_command = np.linalg.norm(command, axis=1)
    nominal_zero = all_samples if stand else stopped
    first_exceeded("zero_speed_command", zero_command, 1e-8, nominal_zero, "command")
    recovery = np.flatnonzero(both_loaded & (time > stop + TIME_ATOL_S) & (time <= recovery_end + TIME_ATOL_S))
    metrics["first_double_support_after_stop_s"] = float(time[recovery[0]] - stop) if len(recovery) else None
    if not len(recovery):
        i = endpoint_index(time, recovery_end)
        failures["double_support_recovery"] = sample(
            i, np.min(force[i]), LIMITS["foot_normal_n"], SIDES[np.argmin(force[i])],
            deadline_s=recovery_end,
        )

    observation = np.flatnonzero((time > recovery_end + TIME_ATOL_S) & (time <= expected_end + TIME_ATOL_S))
    metrics["stop_window"] = {"start_s": recovery_end, "end_s": expected_end, "samples": len(observation)}
    if len(observation):
        fraction = float(both_loaded[observation].mean())
        metrics["stop_window"].update(
            double_support_fraction=fraction,
            individual_support_fraction={side: float(foot_loaded[observation, i].mean()) for i, side in enumerate(SIDES)},
            peak_base_speed_mps=peak(speed, observation, "pelvis"),
        )
        if fraction < LIMITS["double_support_fraction"]:
            i = observation[np.flatnonzero(~both_loaded[observation])[0]]
            failures["double_support_fraction"] = sample(
                i, fraction, LIMITS["double_support_fraction"],
                ", ".join(side for j, side in enumerate(SIDES) if not foot_loaded[i, j]),
                foot_normal_n=force[i].tolist(), window_end_s=expected_end,
            )
        first_exceeded("stop_speed", speed, LIMITS["base_speed_mps"], observation, "pelvis")

    if stand and time[-1] >= expected_end - TIME_ATOL_S:
        last_second_start = expected_end - LIMITS["stop_observation_s"]
        last_second = np.flatnonzero((time > last_second_start + TIME_ATOL_S) & (time <= expected_end + TIME_ATOL_S))
        metrics["standing_last_second"] = {
            "start_s": last_second_start, "end_s": expected_end, "samples": len(last_second),
            "peak_base_speed_mps": peak(speed, last_second, "pelvis"),
            "final_base_speed_mps": float(speed[last_second[-1]]),
            "double_support_fraction": float(both_loaded[last_second].mean()),
        }

    if not stand:
        pre = np.flatnonzero(time <= start + TIME_ATOL_S)
        origin = int(pre[-1]) if len(pre) else 0
        end = endpoint_index(time, expected_end)
        travel = np.arange(origin, end + 1)
        move_window = (time > start + TIME_ATOL_S) & (time <= stop + TIME_ATOL_S)
        moving = np.flatnonzero(move_window)
        metrics["movement_reference"] = sample(origin, initial_pose_sample=bool(len(pre)))
        metrics["movement_endpoint"] = sample(end)
        delta = position[:, :2] - position[origin, :2]
        heading = float(run.get("task_heading_rad", yaw[origin]))
        if not np.isfinite(heading):
            raise ValueError("Expected finite task_heading_rad")
        metrics["task_heading_rad"] = heading
        if task in TRANSLATION:
            c, s = np.cos(heading), np.sin(heading)
            direction = np.array(((c, -s), (s, c))) @ np.array(TRANSLATION[task])
            distance = float(run["distance_m"])
            if not np.isfinite(distance) or distance <= 0:
                raise ValueError("Expected positive distance_m")
            along = delta @ direction
            cross_track = np.abs(delta @ [-direction[1], direction[0]])
            metrics.update(along_track_displacement_m=float(along[end]), endpoint_error_m=abs(float(along[end] - distance)),
                           peak_cross_track_m=peak(cross_track, travel, "pelvis"))
            first_exceeded("endpoint_position", np.abs(along - distance), LIMITS["endpoint_error_m"], [end], "pelvis")
            first_exceeded("cross_track", cross_track, LIMITS["cross_track_m"], travel, "pelvis")
        else:
            angle_deg = np.rad2deg(float(run["angle_rad"])) * TURNS[task]
            if not np.isfinite(angle_deg) or angle_deg * TURNS[task] <= 0:
                raise ValueError("Expected positive angle_rad")
            turn_deg = np.rad2deg(yaw - yaw[origin])
            translation = np.linalg.norm(delta, axis=1)
            metrics.update(yaw_change_deg=float(turn_deg[end]), endpoint_yaw_error_deg=abs(float(turn_deg[end] - angle_deg)),
                           peak_turn_translation_m=peak(translation, travel, "pelvis"))
            first_exceeded("endpoint_yaw", np.abs(turn_deg - angle_deg), LIMITS["turn_yaw_error_deg"], [end], "pelvis")
            first_exceeded("turn_translation", translation, LIMITS["turn_translation_m"], travel, "pelvis")

        metrics["support_foot_intervals"] = {
            side: [{
                "from_s": float(time[a]), "through_s": float(time[b - 1]),
                "samples": int(b - a), "peak_drift_m": float(np.linalg.norm(
                    trace["foot_pos_m"][a:b, i, :2] - trace["foot_pos_m"][a, i, :2], axis=1).max()),
            } for a, b in true_runs(foot_loaded[:, i] & move_window)]
            for i, side in enumerate(SIDES)
        }
        if len(moving):
            axis = 2 if task in TURNS else 0 if task in ("forward", "backward") else 1
            magnitude = np.abs(command[moving, axis])
            commanded_cruise = float(run.get("speed", magnitude.max()))
            stable = moving[(magnitude >= 0.95 * commanded_cruise) & (magnitude > 0)]
            if len(stable) and len(time) > 1:
                c, s = np.cos(yaw[stable]), np.sin(yaw[stable])
                vx, vy = velocity[stable, :2].T
                local_velocity = np.column_stack((c * vx + s * vy, -s * vx + c * vy))
                angular_velocity = np.gradient(yaw, time)[stable]
                error = np.column_stack((local_velocity, angular_velocity)) - command[stable]
                metrics["cruise"] = {"samples": len(stable), "first_time_s": float(time[stable[0]]),
                                     "last_time_s": float(time[stable[-1]]), "command_axis": ("vx", "vy", "yaw_rate")[axis],
                                     "velocity_rmse_mps": float(np.sqrt(np.mean(np.sum(error[:, :2] ** 2, axis=1)))),
                                     "yaw_rate_rmse_rad_s": float(np.sqrt(np.mean(error[:, 2] ** 2)))}

    termination = run.get("termination_reason", "completed")
    if termination != "completed":
        failures["completed"] = sample(len(time) - 1, reason=termination)
    failures = sorted(({"check": check, **details} for check, details in failures.items()), key=lambda item: item["step"])
    return {
        "passed": not failures, "task": task, "arm_mode": run["arm_mode"],
        "samples": len(time), "time_step_s": dt, "limits": LIMITS,
        "first_failure": failures[0] if failures else None, "failures": failures, "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial_dir", type=Path, help="Directory containing run.json and trace.npz")
    parser.add_argument("--require-pass", action="store_true")
    args = parser.parse_args()
    try:
        trace, run = read_trial(args.trial_dir)
        report = check_trial(trace, run)
        policy_path = args.trial_dir / "policy_trace.npz"
        if policy_path.is_file():
            with np.load(policy_path, allow_pickle=False) as archive:
                report["policy_trace_alignment"] = check_policy_clock(trace, run, dict(archive))
    except (KeyError, OSError, ValueError) as error:
        parser.exit(2, f"Invalid trial record: {error}\n")
    destination = args.trial_dir / "verification.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified {report['samples']} observations, pass={report['passed']}: {destination}")
    if report["first_failure"] is not None:
        print(json.dumps(report["first_failure"], ensure_ascii=False))
    if args.require_pass and not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
