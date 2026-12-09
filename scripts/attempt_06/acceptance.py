"""Independent, non-destructive tiered reclassification of Attempt 06 archives.

Writes acceptance.json alongside each source trial; never changes verification.json.
Loaded thresholds are frozen to docs/attempt_06/plan01.md 06-A proposal.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "attempt_06"))
def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

gait_verify = load_module("attempt06_gait_verify", ROOT / "scripts" / "attempt_06" / "verify.py")
sys.path.insert(0, str(ROOT / "scripts" / "attempt_05"))
carry_verify = load_module("attempt05_carry_verify", ROOT / "scripts" / "attempt_05" / "verify.py")

FROZEN = {
    "loaded_safety": {"no_fall": True, "no_unexpected_robot_ground_contact": True,
                      "no_unexpected_box_contact": True, "completed": True,
                      "continuous_hand_contact": True, "hand_slip_m": 0.005,
                      "box_airborne_during_lift_hold": True},
    "loaded_task": {"hold_height_min_m": 0.030, "hold_duration_s": 2.0,
                    "complete_lift_lower_release": True},
    "loaded_precision": {"hold_height_m": [0.045, 0.055], "hold_duration_s": 2.0,
                          "hold_pitch_deg": 2.0, "hand_slip_m": 0.001},
    "unloaded": "existing Attempt 06 gait verifier limits; precision means all verifier checks pass",
}


def loaded_classification(path):
    rows, metadata, audit = carry_verify.load_trial(path)
    report = carry_verify.summarize(rows, metadata, audit)
    checks, task, limits = report["checks"], report["task"], report["limits"]
    phase = rows["phase"]
    hold = phase == "hold"
    height = rows["box_bottom_height_m"]
    grounded = rows["box_ground_contact"]
    air_window = np.isin(phase, ("lift", "hold"))
    airborne = np.flatnonzero(air_window & (height > 0) & ~grounded)
    # Existing verifier has already derived hand slip in its detailed balance/task metrics.
    balance_slip = report.get("task", {}).get("max_hand_slip_m", report.get("balance", {}).get("max_hand_slip_m", {}))
    max_slip = max((float(v["value"]) for v in balance_slip.values() if isinstance(v, dict) and "value" in v), default=None)
    runs = carry_verify.runs(hold & (height >= FROZEN["loaded_task"]["hold_height_min_m"]) & ~grounded)
    dt = float(metadata["time_step_s"])
    longest_task_hold = max((int(b-a) * dt for a, b in runs), default=0.0)
    precise = hold & (height >= FROZEN["loaded_precision"]["hold_height_m"][0]) & (height <= FROZEN["loaded_precision"]["hold_height_m"][1]) & ~grounded
    precise_runs = carry_verify.runs(precise)
    longest_precise_hold = max((int(b-a) * dt for a,b in precise_runs), default=0.0)
    pitch = None
    if hold.any():
        from scipy.spatial.transform import Rotation
        pitch_values = np.abs(Rotation.from_quat(rows["box_quaternion_xyzw"][hold]).as_euler("xyz", degrees=True)[:, 1])
        pitch = float(pitch_values.max()) if len(pitch_values) else None
    evidence_missing = []
    if not audit or not (path / "contacts.npz").is_file(): evidence_missing.append("raw contacts audit")
    if not hold.any(): evidence_missing.append("hold phase")
    if max_slip is None: evidence_missing.append("numeric hand-slip peak")
    safe_checks = ["no_fall", "no_unexpected_robot_ground_contact", "no_unexpected_box_contact", "completed", "continuous_hand_contact"]
    safety = all(checks.get(k) is True for k in safe_checks)
    safety = safety and max_slip is not None and max_slip <= FROZEN["loaded_safety"]["hand_slip_m"]
    # The lift starts with the specimen supported on the floor. Once it first
    # Lift can rock against the floor while the hands take the load. Safety
    # clearance is enforced over the sustained hold window, not the transition.
    safety = safety and len(airborne) > 0 and hold.any() and not np.any(grounded[hold])
    task_pass = safety and longest_task_hold >= FROZEN["loaded_task"]["hold_duration_s"] and checks.get("grounded_before_opening") is True and all(checks.get(k) is True for k in ("release_observation", "release_ground_contact", "release_hand_separation", "release_horizontal_displacement", "release_bottom_height"))
    precision_pass = task_pass and longest_precise_hold >= FROZEN["loaded_precision"]["hold_duration_s"] and pitch is not None and abs(float(pitch)) <= FROZEN["loaded_precision"]["hold_pitch_deg"] and max_slip is not None and max_slip <= FROZEN["loaded_precision"]["hand_slip_m"]
    result = {"schema": "attempt06-tiered-acceptance-v1", "arm_mode": "loaded", "safety_passed": bool(safety), "task_passed": bool(task_pass), "precision_passed": bool(precision_pass), "evidence_missing": evidence_missing, "frozen_thresholds": FROZEN, "evidence": {"legacy_passed": report["passed"], "legacy_first_failure": report["first_failure"], "legacy_checks": checks, "max_hand_slip_m": max_slip, "longest_airborne_hold_ge_30mm_s": longest_task_hold, "longest_airborne_hold_45_55mm_s": longest_precise_hold, "hold_peak_abs_pitch_deg": pitch, "hold_samples": int(hold.sum()), "source_samples": int(len(rows["step"])), "source_sha256": hashlib.sha256((path/"trace.npz").read_bytes()).hexdigest()}}
    return result


def unloaded_classification(path):
    trace, run = gait_verify.read_trial(path)
    report = gait_verify.check_trial(trace, run)
    pp = path / "policy_trace.npz"
    if pp.is_file():
        with np.load(pp, allow_pickle=False) as ar:
            report["policy_trace_alignment"] = gait_verify.check_policy_clock(trace, run, dict(ar))
    safety_names = {"pelvis_height", "pelvis_tilt", "unexpected_ground_contact", "completed"}
    safety = not any(f["check"] in safety_names for f in report["failures"])
    task = safety and report["passed"]
    return {"schema": "attempt06-tiered-acceptance-v1", "arm_mode": "unloaded", "safety_passed": bool(safety), "task_passed": bool(task), "precision_passed": bool(report["passed"]), "evidence_missing": [], "frozen_thresholds": FROZEN, "evidence": {"recomputed_verification": report, "source_samples": len(trace["time_s"]), "source_sha256": hashlib.sha256((path/"trace.npz").read_bytes()).hexdigest()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="trial directories and/or archive roots")
    args = parser.parse_args()
    trials = []
    for p in args.paths:
        if (p / "run.json").is_file(): trials.append(p)
        elif p.is_dir(): trials.extend(x.parent for x in p.rglob("run.json"))
    trials = sorted(set(x.resolve() for x in trials))
    if not trials: parser.error("No archived run.json records found")
    for path in trials:
        run = json.loads((path / "run.json").read_text(encoding="utf-8"))
        if "mujoco_version" in run:
            result = upstream_classification(path, run)
        else:
            result = loaded_classification(path) if run.get("mode") == "carry" else unloaded_classification(path)
        dest = path / "acceptance.json"
        dest.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"{path.relative_to(ROOT)}: safety={result['safety_passed']} task={result['task_passed']} precision={result['precision_passed']} -> {dest.name}")


def upstream_classification(path, run):
    with np.load(path / "trace.npz", allow_pickle=False) as trace:
        time = trace["time_s"]
        if len(time) != run["samples"] or not np.isfinite(time).all() or np.any(np.diff(time) <= 0.0):
            raise ValueError(f"Invalid upstream policy sample grid: {path}")
        command_end = run["command_schedule"][-1][1]
        stopping = time >= command_end - 1.0 - 1e-9
        dual_support = float((trace["foot_force_z_n"][stopping] >= 10).all(axis=1).mean())
        peak_speed = float(np.linalg.norm(trace["pelvis_velocity_world_m_s"][stopping], axis=1).max())
        displacement = trace["pelvis_position_m"] - run["movement_origin_m"]
        path_error = float(np.abs(displacement[time >= run["movement_origin_time_s"] - 1e-9, 1]).max())
        endpoint_error = abs(float(displacement[-1, 0]) - 0.30) if run["task"] == "short" else None
        differences = trace["alignment_max_abs"].max(axis=0)
        safety_metrics = trace["pelvis_position_m"][:, 2].min() >= 0.45 and trace["pelvis_tilt_deg"].max() <= 45
    failure = run.get("first_failure") or {}
    safety = safety_metrics and failure.get("quantity") not in {
        "pelvis_height_m", "base_tilt_deg", "unintended_floor_contact",
    }
    precision = (endpoint_error is None or (endpoint_error <= .10 and path_error <= .15)) and np.all(differences <= 1e-5)
    task = safety and stopping.sum() >= run["policy_hz"] and dual_support >= .95 and peak_speed <= .05
    task = task and (endpoint_error is None or (endpoint_error <= .10 and path_error <= .15))
    return {
        "schema": "attempt06-tiered-acceptance-v1",
        "arm_mode": "upstream_unloaded",
        "safety_passed": bool(safety), "task_passed": bool(task), "precision_passed": bool(task and precision),
        "evidence_missing": ["per-contact raw events; upstream recorded the non-foot-floor check during physics"],
        "evidence": {"legacy_passed": run["passed"], "legacy_first_failure": run["first_failure"],
                     "last_second_double_support_fraction": dual_support, "last_second_peak_speed_m_s": peak_speed,
                     "endpoint_error_m": endpoint_error, "peak_cross_track_m": path_error,
                     "max_adapter_observation_action_target_error": differences.tolist(), "source_samples": len(time),
                     "source_sha256": hashlib.sha256((path / "trace.npz").read_bytes()).hexdigest()},
    }


if __name__ == "__main__": main()
