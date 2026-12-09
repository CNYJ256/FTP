"""Run and compare the experiment 06-C paired PhysX clocks."""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CASES = {"B": (200, 100), "A": (600, 120), "C": (200, 200), "D": (400, 100), "E": (400, 200)}
POLICY_HZ = 50
FOOT_FILTER_TAU_S = 0.045
TARGET = ROOT / "data/attempt_05/new_wrap_target.json"
LIFT_FILES = ("target.json", "run.json", "trace.npz", "contacts.npz")
GAIT_FILES = ("run.json", "trace.npz", "policy_trace.npz", "joint_map.json")


def run_script(script, *arguments):
    command = [sys.executable, str(script), *map(str, arguments)]
    print(subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def gait_paths(directory):
    return {task: directory / f"wbc_carry_{task}" for task in ("stand", "forward")}


def complete(directory, files):
    return all((directory / name).is_file() for name in files)


def run_case(directory, physics_hz, grip_hz):
    lift = directory / "lift"
    if not complete(lift, LIFT_FILES):
        run_script(HERE / "carry_baseline.py", "--physics-hz", physics_hz, "--control-hz", grip_hz,
                   "--mass", 0.5, "--target", TARGET, "--output-dir", lift)
    paths = gait_paths(directory)
    missing = [task for task, path in paths.items() if not complete(path, GAIT_FILES)]
    if missing:
        output = directory if len(missing) > 1 else paths[missing[0]]
        run_script(HERE / "run.py", "--policy", "wbc", "--arm", "carry", "--task", *missing,
                   "--distance-m", 0.3, "--physics-hz", physics_hz, "--output-dir", output)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def peak_ratio(torque, limits_nm, names, time):
    ratio = np.abs(torque) / limits_nm
    sample, joint = np.unravel_index(ratio.argmax(), ratio.shape)
    return {
        "max_absolute_ratio_to_limit": float(ratio[sample, joint]),
        "peak_joint": str(names[joint]),
        "peak_time_s": float(time[sample]),
        "peak_nm": float(torque[sample, joint]),
        "nominal_limit_nm": float(limits_nm[joint]),
        "fraction_joint_samples_at_or_above_limit": float((ratio >= 1.0).mean()),
    }


def configured_scene(run):
    return {name: run[name] for name in ("physx_solver_type", "articulation_position_iterations",
                                        "articulation_velocity_iterations", "self_collision_enabled")}


def longest_contact_gap(missing, time, dt):
    intervals = np.flatnonzero(np.diff(np.r_[False, missing, False])).reshape(-1, 2)
    if not len(intervals):
        return {"duration_s": 0.0}
    start, stop = max(intervals, key=lambda span: span[1] - span[0])
    return {"duration_s": float((stop - start) * dt),
            "first_sample_s": float(time[start]), "last_sample_s": float(time[stop - 1])}


def inspect_lift(path, physics_hz, grip_hz):
    run = read_json(path / "run.json")
    report = read_json(path / "verification.json")
    dt = 1 / physics_hz
    stride = physics_hz // grip_hz
    np.testing.assert_allclose([run["time_step_s"], run["control_time_step_s"]], [dt, 1 / grip_hz])
    np.testing.assert_allclose(run["mass_kg"], 0.5, rtol=0, atol=1e-6)
    with np.load(path / "trace.npz", allow_pickle=False) as trace:
        step, time = trace["step"], trace["time_s"]
        np.testing.assert_array_equal(step, np.arange(len(step)))
        np.testing.assert_allclose(time, (step + 1) * dt)
        np.testing.assert_array_equal(trace["control_step"], step // stride)
        np.testing.assert_allclose(trace["command_time_s"], (step // stride) / grip_hz)
        limits, names = trace["drive_max_torque_nm"], trace["joint_name"]
        phases = trace["phase"]
        torques = {
            phase: {field: peak_ratio(trace[field][select], limits, names, time[select])
                    for field in ("drive_torque_pd_request_nm", "joint_projected_torque_nm")}
            for phase in ("lift", "hold", "open")
            if (select := phases == phase).any()
        }
        gaps = {str(side): longest_contact_gap((phases == "hold") & ~trace["hand_bar_contact"][:, index],
                                               time, dt)
                for index, side in enumerate(trace["side"])}
    return {
        "samples": run["samples"], "scene": configured_scene(run),
        "grip_contact_material": run["grip_contact_material"],
        "has_lift_and_hold": "lift" in torques and "hold" in torques,
        "physics_steps_per_control_tick": stride,
        "foot_force_filter_alpha_per_physics_sample": -math.expm1(-dt / FOOT_FILTER_TAU_S),
        "foot_force_filter_alpha_for_constant_input_per_control_tick":
            -math.expm1(-1 / (grip_hz * FOOT_FILTER_TAU_S)),
        "legacy_passed": report["passed"], "first_failure": report["first_failure"],
        "longest_hold_own_bar_contact_gap_by_hand": gaps,
        "torque": torques, "sha256": {name: digest(path / name) for name in LIFT_FILES},
    }


def inspect_gait(path, physics_hz):
    run = read_json(path / "run.json")
    report = read_json(path / "verification.json")
    mapping = read_json(path / "joint_map.json")
    assert run["physics_hz"] == physics_hz and run["control_hz"] == POLICY_HZ
    assert report["policy_trace_alignment"]["aligned"]
    names = run["joint_names"]
    indices = [index for index, name in enumerate(names) if mapping[name]["source"] == "policy"]
    names = [names[index] for index in indices]
    limits = np.array([mapping[name]["shared_stock_effort_limit_nm"] for name in names])
    kp = np.array([mapping[name]["kp_nm_per_rad"] for name in names])
    kd = np.array([mapping[name]["kd_nm_per_rad_s"] for name in names])
    with np.load(path / "trace.npz", allow_pickle=False) as trace:
        time = trace["time_s"]
        pd_request = kp * (trace["drive_target_rad"][:, indices] - trace["qpos_rad"][:, indices])
        pd_request -= kd * trace["qvel_rad_s"][:, indices]
        torques = {
            "drive_torque_pd_request_nm": peak_ratio(pd_request, limits, names, time),
            "joint_projected_torque_nm": peak_ratio(trace["projected_joint_force_nm"][:, indices],
                                                   limits, names, time),
        }
    return {
        "samples": run["samples"], "scene": configured_scene(run),
        "legacy_passed": report["passed"], "first_failure": report["first_failure"],
        "metrics": report["metrics"], "policy_trace_alignment": report["policy_trace_alignment"],
        "policy_joint_torque": torques, "sha256": {name: digest(path / name) for name in GAIT_FILES},
    }


def summarize(root, groups):
    result = {
        "policy_hz": POLICY_HZ,
        "foot_force_filter_time_constant_s": FOOT_FILTER_TAU_S,
        "pd_request_definition": "Post-step Kp times angle error minus Kd times velocity; proxy for demand.",
        "projected_joint_torque_definition": "Measured PhysX joint force projected along the joint axis.",
        "cases": {},
    }
    diagnostic_groups = []
    for group in groups:
        physics_hz, grip_hz = CASES[group]
        directory = root / group
        lift = directory / "lift"
        group_result = {
            "physics_hz": physics_hz, "wbc_hz": POLICY_HZ, "wrist_finger_hz": grip_hz,
            "lift": inspect_lift(lift, physics_hz, grip_hz),
            **{task: inspect_gait(path, physics_hz) for task, path in gait_paths(directory).items()},
        }
        if group_result["lift"]["has_lift_and_hold"]:
            diagnostic_groups.append(group)
        else:
            group_result["lift"]["diagnostics"] = {"status": "Missing measured lift or hold phase"}
        for task, path in {"lift": lift, **gait_paths(directory)}.items():
            if (path / "acceptance.json").is_file():
                acceptance = read_json(path / "acceptance.json")
                group_result[task]["acceptance"] = {key: acceptance[key] for key in (
                    "safety_passed", "task_passed", "precision_passed", "evidence_missing",
                )}
        result["cases"][group] = group_result
    if diagnostic_groups:
        diagnostics = root / "lift_diagnostics.json"
        run_script(HERE / "carry_baseline_metrics.py",
                   *(root / group / "lift" for group in diagnostic_groups), "--output", diagnostics)
        for group, diagnostic in zip(diagnostic_groups, read_json(diagnostics)["cases"], strict=True):
            result["cases"][group]["lift"]["diagnostics"] = diagnostic
    (root / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                      encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--groups", choices=CASES, nargs="+", default=list(CASES))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    root = args.output_dir.resolve()
    if len(set(args.groups)) != len(args.groups):
        parser.error("Specify each group only once")
    for group in args.groups:
        directory = root / group
        if not args.verify_only:
            run_case(directory, *CASES[group])
        run_script(HERE.parent / "attempt_05/verify.py", directory / "lift")
        for path in gait_paths(directory).values():
            run_script(HERE / "verify.py", path)
        run_script(HERE / "acceptance.py", directory / "lift", *gait_paths(directory).values())
    summarize(root, args.groups)


if __name__ == "__main__":
    main()
