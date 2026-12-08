"""Recompute the carry checks and compare lift and release across physics clocks."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attempt_05"))
from carry_contacts import GROUND, PAYLOAD, SIDES, hand_link
from verify import load_trial, peak, runs, sample, summarize


def payload_pitch_moments(rows, contacts, com_xyz_m):
    on_actor0 = contacts["actor0_path"] == PAYLOAD
    selected = np.flatnonzero(on_actor0 | (contacts["actor1_path"] == PAYLOAD))
    steps = contacts["step"][selected]
    force = contacts["force_on_actor0_xyz_n"][selected] * np.where(on_actor0[selected], 1, -1)[:, None]
    lever = contacts["point_xyz_m"][selected] - com_xyz_m[steps]
    moments = np.cross(lever, force)[:, 1]
    touches_ground = np.zeros(len(selected), dtype=bool)
    for key in ("actor0_path", "actor1_path", "collider0_path", "collider1_path"):
        touches_ground |= contacts[key][selected] == GROUND
    return (
        np.bincount(steps, weights=moments, minlength=len(rows["step"])),
        np.bincount(steps[~touches_ground], weights=moments[~touches_ground], minlength=len(rows["step"])),
    )


def release_contact(rows, contacts, metadata, pitch_deg):
    in_release = np.isin(rows["phase"], ("lower", "land", "open", "withdraw", "released"))
    steps = contacts["step"]
    if not np.any(in_release & rows["unexpected_box_contact"]):
        return None
    candidates = np.flatnonzero(in_release[steps] & rows["unexpected_box_contact"][steps])
    columns = {key: contacts[key] for key in ("actor0_path", "actor1_path", "collider0_path", "collider1_path")}
    kinds = contacts["kind"]
    impulses = contacts["impulse_on_actor0_xyz_ns"]
    allowed = metadata["contact_allowed_hand_parts"]
    threshold = metadata["contact_active_min_impulse_ns"]
    for event in candidates:
        actor0, actor1, collider0, collider1 = (values[event] for values in columns.values())
        if PAYLOAD not in (actor0, actor1) or GROUND in (actor0, actor1, collider0, collider1):
            continue
        impulse = float(np.linalg.norm(impulses[event]))
        if kinds[event] != "normal" or impulse <= threshold:
            continue
        if actor0 == PAYLOAD:
            part = collider0
            hand = hand_link(actor1, collider1)
        else:
            part = collider1
            hand = hand_link(actor0, collider0)
        if hand and part == f"{PAYLOAD}/{hand[0]}_bar" and hand[1] in allowed:
            continue
        step = steps[event]
        return sample(rows, step, contact_pair={key: values[event] for key, values in columns.items()},
                      normal_force_n=impulse / metadata["time_step_s"], box_pitch_deg=float(pitch_deg[step]))
    raise ValueError("Unexpected release contact flag has no matching raw PhysX contact")


def longest_contact_gap(rows, selected, side, dt):
    absent = selected & ~rows["hand_bar_contact"][:, side]
    windows = runs(absent)
    if not len(windows):
        return {"duration_s": 0.0}
    start, stop = max(windows, key=lambda window: window[1] - window[0])
    return dict(first=sample(rows, start), last=sample(rows, stop - 1), duration_s=(stop - start) * dt)


def diagnostic(trial):
    rows, metadata, audit = load_trial(trial)
    verification = summarize(rows, metadata, audit)
    phase = rows["phase"]
    lift = np.flatnonzero(phase == "lift")
    hold = np.flatnonzero(phase == "hold")
    if not len(lift) or not len(hold):
        raise ValueError(f"Frozen carry baseline does not contain lift and hold samples: {trial}")
    attitude = Rotation.from_quat(rows["box_quaternion_xyzw"])
    pitch_deg = attitude.as_euler("xyz", degrees=True)[:, 1]
    local_com = np.asarray(metadata["payload_com_pose_local"][:3])
    com_xyz_m = rows["box_xyz_m"] + attitude.apply(local_com)
    with np.load(trial / "contacts.npz", allow_pickle=False) as contacts:
        all_moment, non_ground_moment = payload_pitch_moments(rows, contacts, com_xyz_m)
        release = release_contact(rows, contacts, metadata, pitch_deg)

    bottom = rows["box_bottom_height_m"]
    on_ground = rows["box_ground_contact"]
    low, high = verification["limits"]["hold_height_m"]
    bad_hold = hold[(bottom[hold] < low) | (bottom[hold] > high) | on_ground[hold]]
    air = lift[(bottom[lift] > 0) & ~on_ground[lift]]
    dt = metadata["time_step_s"]
    transfer = np.char.startswith(phase, "carry_step_")
    task = verification["task"]
    return dict(
        trial=trial.as_posix(), backend=metadata["backend"], isaac_sim=metadata["isaac_sim"],
        mass_kg=metadata["mass_kg"], physics_hz=1 / dt, control_hz=1 / metadata["control_time_step_s"],
        samples=verification["samples"], passed=verification["passed"], first_failure=verification["first_failure"],
        failures=verification["failures"],
        lift=dict(
            first_airborne=sample(rows, air[0], bottom_m=float(bottom[air[0]])) if len(air) else None,
            peak_abs_pitch_deg=peak(rows, pitch_deg[lift], steps=lift),
            peak_abs_all_contact_world_y_moment_nm=peak(rows, all_moment[lift], steps=lift),
            peak_abs_non_ground_contact_world_y_moment_nm=peak(rows, non_ground_moment[lift], steps=lift),
        ),
        hold=dict(
            peak_abs_pitch_deg=peak(rows, pitch_deg[hold], steps=hold),
            first_inadmissible_sample=(sample(rows, bad_hold[0], bottom_m=float(bottom[bad_hold[0]]),
                                              grounded=bool(on_ground[bad_hold[0]])) if len(bad_hold) else None),
            bottom_height_range_m=task["hold_phase_bottom_height_range_m"],
            longest_eligible_window=task["longest_eligible_hold_window"],
            mean_vertical_hand_force_n=task.get("mean_total_hand_vertical_force_n"),
        ),
        release=dict(first_unexpected_contact=release, observation_window=task.get("release_window")),
        loaded_transfer=task.get("loaded_transfer"),
        loaded_transfer_longest_hand_gap={name: longest_contact_gap(rows, transfer, side, dt)
                                          for side, name in enumerate(SIDES)} if transfer.any() else None,
        steps=task.get("steps"),
        sha256={name: checksum(trial / name) for name in ("target.json", "trace.npz", "contacts.npz")},
    )


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = dict(
        lift_pitch_definition="Y angle of the xyz Euler decomposition from the USD world pose",
        lift_moment_definition="sum((point - world payload CoM) cross force on payload).Y, normal and friction",
        peak_abs_definition="signed value at the sample with the greatest absolute magnitude",
        hand_gap_duration_definition="consecutive physics samples without own-bar contact times the physics increment",
        cases=[diagnostic(trial) for trial in args.trials],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for case in result["cases"]:
        print(f"{case['trial']}: pass={case['passed']}, samples={case['samples']}")


if __name__ == "__main__":
    main()
