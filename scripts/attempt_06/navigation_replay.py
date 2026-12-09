"""Identify archived trajectories whose WBC commands change with the current navigator."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from navigation import Navigator, REVISION, yaw_from_xyzw
from verify import check_policy_clock, read_trial


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(trial):
    trace, run = read_trial(trial)
    nav = run["navigation"]
    with np.load(trial / "policy_trace.npz", allow_pickle=False) as archive:
        policy = dict(archive)
    check_policy_clock(trace, run, policy)
    dt = 1 / run["control_hz"]
    stride = run["physics_hz"] // run["control_hz"]
    start_s = run["command_start_s"]
    current = None
    deadline_s = None
    if nav["start_xy_m"] is not None:
        turning = run["task"].startswith("turn_")
        current = Navigator(nav["start_xy_m"], nav["goal_xy_m"], nav["goal_yaw_rad"], run["speed"],
                            turn_only=turning, dt=stride * run["time_step_s"])
        deadline_s = nav.get("deadline_s")
        if deadline_s is None:
            magnitude = run["angle_rad"] if turning else run["distance_m"]
            # Revision 1 used the open-loop trapezoid duration to set the timeout.
            duration = round((magnitude / run["speed"] + 0.4) * run["control_hz"]) * dt
            deadline_s = start_s + 2.5 * duration + 6.0
    first_change = None
    for i, (time_s, command) in enumerate(zip(policy["time_s"], policy["command"])):
        replayed = np.zeros(3)
        if current is not None and time_s >= start_s:
            j = round(time_s / run["time_step_s"]) - 1
            if time_s >= deadline_s and not current.finished:
                current.braking = True
            replayed = current.update(trace["root_pos_m"][j, :2], yaw_from_xyzw(trace["root_quat_xyzw"][j]),
                                      trace["root_lin_vel_mps"][j, :2], trace["root_ang_vel_rad_s"][j, 2])
        if not np.array_equal(command, replayed):
            first_change = {"time_s": float(time_s), "policy_index": i,
                            "archived_command": command.tolist(), "replayed_command": replayed.tolist()}
            break
    return {
        "trial": trial.as_posix(), "archived_revision": nav.get("revision", 1),
        "trial_sha256": sha256(trial / "run.json"),
        "trace_sha256": sha256(trial / "trace.npz"),
        "policy_trace_sha256": sha256(trial / "policy_trace.npz"),
        "identical": first_change is None, "first_change": first_change,
        "policy_samples": len(policy["time_s"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    trial_paths = sorted({candidate.parent for root in args.roots for candidate in root.rglob("run.json")})
    if not trial_paths:
        parser.error("No run.json records found")
    cases = [compare(trial) for trial in trial_paths]
    report = {
        "current_revision": REVISION,
        "comparison": "Exact equality at each recorded WBC command tick from the preceding physics feedback.",
        "cases": cases,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    identical = sum(case["identical"] for case in cases)
    print(f"{identical}/{len(cases)} archived command traces match navigation revision {REVISION}: {args.output}")
    for case in cases:
        if not case["identical"]:
            print(f"{case['trial']}: {case['first_change']}")


if __name__ == "__main__":
    main()
