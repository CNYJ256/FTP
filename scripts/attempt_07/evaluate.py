"""Experiment 07 condition matrix, independent acceptance, and paired outcomes."""

import argparse
from itertools import product
import json
from math import comb, isclose, isfinite, log1p
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.attempt_06.loaded_verify import classify


PARAMETERS = ("mass_kg", "com_y_m", "hand_friction_scale", "heading_deg", "shoulder_offset_deg")
MASSES = (0.4, 0.5, 0.6)
CENTRES = (-0.010, 0.0, 0.010)
FRICTION_SCALES = (0.9, 1.0, 1.1)
NOMINAL = dict(zip(PARAMETERS, (0.5, 0.0, 1.0, 0.0, 0.0), strict=True))
DEV_CONDITIONS = (
    dict(NOMINAL, case_id="nominal"),
    dict(NOMINAL, case_id="mass_0p4", mass_kg=0.4),
    dict(NOMINAL, case_id="mass_0p6", mass_kg=0.6),
    dict(NOMINAL, case_id="com_minus_10mm", com_y_m=-0.010),
    dict(NOMINAL, case_id="com_plus_10mm", com_y_m=0.010),
    dict(NOMINAL, case_id="friction_0p9", hand_friction_scale=0.9),
    dict(NOMINAL, case_id="friction_1p1", hand_friction_scale=1.1),
)

# Two ternary blocks cover every pair of load-factor levels twice. Two remaining
# rows make each factor's marginal counts 7 / 6 / 7, with no repeated load tuple.
# The initial heading and shoulder sign combinations each occur five times.
_LOAD_LEVELS = tuple(
    (mass, centre, (mass + centre + block) % 3)
    for block, mass, centre in product(range(2), range(3), range(3))
) + ((0, 0, 2), (2, 2, 0))
_INITIAL_SIGNS = tuple(product((-1, 1), repeat=2))
HELDOUT_CONDITIONS = tuple(
    dict(case_id=f"heldout_{i + 1:02d}", mass_kg=MASSES[mass], com_y_m=CENTRES[centre],
         hand_friction_scale=FRICTION_SCALES[friction],
         heading_deg=_INITIAL_SIGNS[i % 4][0] * (1.0, 1.5, 2.0)[i // 4 % 3],
         shoulder_offset_deg=_INITIAL_SIGNS[i % 4][1] * (2.0, 1.0, 1.5)[i // 4 % 3])
    for i, (mass, centre, friction) in enumerate(_LOAD_LEVELS)
)


def condition_parameters(condition):
    parameters = {key: float(condition[key]) for key in PARAMETERS}
    if not all(map(isfinite, parameters.values())):
        raise ValueError("Condition parameters must be finite")
    if parameters["mass_kg"] <= 0 or parameters["hand_friction_scale"] <= 0:
        raise ValueError("Expected mass and friction scale must be positive")
    return parameters


def release_measurements(directory, run, metrics):
    """Aggregate unexpected normal contact impulses on the payload during open/withdraw."""
    with np.load(directory / "trace.npz", allow_pickle=False) as trace:
        release = np.isin(trace["phase"], ("open", "withdraw"))
        time = trace["time_s"]
    if not release.any():
        return None

    payload = "/World/Payload"
    ground = "/World/Ground"
    with np.load(directory / "contacts.npz", allow_pickle=False) as contacts:
        step = contacts["step"]
        impulse = np.linalg.norm(contacts["impulse_on_actor0_xyz_ns"], axis=1)
        actor0, actor1 = (contacts[f"actor{i}_path"] for i in range(2))
        collider0, collider1 = (contacts[f"collider{i}_path"] for i in range(2))
        eligible = (release[step] & (contacts["kind"] == "normal") &
                    (impulse > run.get("contact_active_min_impulse_ns", 1e-9)) &
                    ((actor0 == payload) | (actor1 == payload)) &
                    (actor0 != ground) & (actor1 != ground) & (collider0 != ground) & (collider1 != ground))
        unexpected = []
        for row in np.flatnonzero(eligible):
            if actor0[row] == payload:
                part, actor, collider = collider0[row], actor1[row], collider1[row]
            else:
                part, actor, collider = collider1[row], actor0[row], collider0[row]
            part = part.rsplit("/", 1)[-1]
            other = f"{actor} {collider}"
            allowed = any(part == f"{side}_bar" and f"{side}_hand" in other and
                          any(link in other for link in ("palm", "index", "middle", "thumb"))
                          for side in ("left", "right"))
            if not allowed:
                unexpected.append(row)

    contact_steps = np.unique(step[unexpected])
    contact_impulses = impulse[unexpected]
    return {
        "first_unexpected_contact_s": float(time[contact_steps[0]]) if len(contact_steps) else None,
        "unexpected_contact_rows": len(unexpected),
        "unexpected_contact_samples": len(contact_steps),
        "unexpected_contact_peak_impulse_ns": float(contact_impulses.max(initial=0)),
        "unexpected_contact_total_impulse_ns": float(contact_impulses.sum()),
        "max_post_release_box_drift_m": metrics.get("max_post_release_box_drift_m"),
    }


def rollout_reward(verdict, release):
    """Score release adaptation using physical feedback, independent of the offline geometry audit."""
    if release is None:
        return -30.0

    def bounded_cost(value, scale):
        return min(value / scale, 3.0) if value is not None else 3.0

    metrics = verdict["metrics"]
    contact_cost = (4.0 * bool(release["unexpected_contact_rows"]) +
                    min(log1p(release["unexpected_contact_peak_impulse_ns"] / 0.005), 3.0) +
                    min(log1p(release["unexpected_contact_total_impulse_ns"] / 0.010), 3.0) +
                    min(0.25 * log1p(release["unexpected_contact_samples"]), 2.0))
    physical_failures = {failure["metric"] for failure in verdict["safety_failures"]}
    other_unsafe = physical_failures - {"unexpected_box_contact", "unexpected_raw_contact",
                                        "physical_feedback_geometry", "feedback_geometry_trace_hash_mismatch"}
    box_contact_outside_release = any(
        failure["metric"] in {"unexpected_box_contact", "unexpected_raw_contact"} and
        failure.get("phase") not in {"open", "withdraw"} for failure in verdict["safety_failures"]
    )
    completion = 2.0 if verdict["termination_reason"] == "completed" else -3.0
    return (completion - contact_cost - 8.0 * bool(other_unsafe or box_contact_outside_release) -
            bounded_cost(release["max_post_release_box_drift_m"], 0.005) -
            bounded_cost(metrics.get("box_endpoint_error_m"), 0.10) -
            0.5 * bounded_cost(metrics.get("max_hand_bar_slip_m"), 0.005))


def evaluate_trial(directory, condition=None):
    """Recompute F acceptance from raw feedback for the requested specimen mass."""
    directory = Path(directory)
    run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    archived = run.get("attempt07_condition")
    expected = condition_parameters(condition or archived or NOMINAL)
    case_id = (condition or {}).get("case_id") or (archived or {}).get("case_id")
    if archived is not None and condition is not None:
        actual = condition_parameters(archived)
        if any(not isclose(expected[key], actual[key], rel_tol=0, abs_tol=1e-9) for key in PARAMETERS):
            raise ValueError(f"{directory}: archived parameters differ from condition {case_id}")
        if archived.get("case_id") and case_id != archived["case_id"]:
            raise ValueError(f"{directory}: archived case ID differs from condition {case_id}")
    if archived is None and expected != NOMINAL:
        raise ValueError(f"{directory}: varied conditions require attempt07_condition in run.json")

    verdict = classify(directory, profile="F", expected_mass_kg=expected["mass_kg"])
    geometry_path = directory / "verification_geometry.json"
    geometry = json.loads(geometry_path.read_text(encoding="utf-8")) if geometry_path.is_file() else {}
    geometry_checked = (geometry.get("feedback_trace_sha256") == verdict["integrity"]["trace_sha256"] and
                        geometry.get("samples") == verdict["integrity"]["samples"] and
                        isinstance(geometry.get("passed"), bool))
    release = release_measurements(directory, run, verdict["metrics"])
    verdict.update(
        case_id=case_id, condition=expected, actual_mass_kg=run["mass_kg"],
        geometry_checked=geometry_checked, success=geometry_checked and verdict["task_passed"],
        release_reached=release is not None, release_contact_metrics=release,
        first_failure_phase=(verdict["first_failure"] or {}).get("phase"),
        rollout_reward=rollout_reward(verdict, release),
    )
    return verdict


def summarize_pairs(baseline, candidate):
    """Count complete pairs, outcome flips, and the two-sided exact McNemar p-value."""
    paired = {"both_passed": [], "both_failed": [], "candidate_only": [], "baseline_only": []}
    missing = {"baseline": [], "candidate": []}
    incomplete = []
    for case_id in sorted(baseline.keys() | candidate.keys()):
        b, c = baseline.get(case_id), candidate.get(case_id)
        if b is None:
            missing["baseline"].append(case_id)
        if c is None:
            missing["candidate"].append(case_id)
        if b is None or c is None:
            continue
        if b["condition"] != c["condition"] or case_id != b["case_id"] or case_id != c["case_id"]:
            raise ValueError(f"Stored case or parameter mismatch for pair {case_id}")
        if not (b["geometry_checked"] and c["geometry_checked"]):
            incomplete.append(case_id)
            continue
        if b["success"] == c["success"]:
            outcome = "both_passed" if b["success"] else "both_failed"
        else:
            outcome = "candidate_only" if c["success"] else "baseline_only"
        paired[outcome].append(case_id)

    gained, lost = len(paired["candidate_only"]), len(paired["baseline_only"])
    discordant = gained + lost
    p = min(1.0, 2 * sum(comb(discordant, i) for i in range(min(gained, lost) + 1)) / 2**discordant)
    both_passed = len(paired["both_passed"])
    n = sum(map(len, paired.values()))
    return dict(complete_pairs=n, baseline_successes=both_passed + lost, candidate_successes=both_passed + gained,
                candidate_only=gained, baseline_only=lost, both_passed=both_passed,
                both_failed=len(paired["both_failed"]), net_gain=gained - lost,
                exact_mcnemar_p=p if n else None, cases_by_outcome=paired,
                missing_cases=missing, incomplete_geometry_pairs=incomplete)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("matrix", help="Print development and held-out conditions")
    trial = commands.add_parser("trial", help="Recompute a trial's acceptance and release score")
    trial.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "matrix":
        result = {"development": DEV_CONDITIONS, "heldout": HELDOUT_CONDITIONS}
    else:
        result = evaluate_trial(args.directory)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
