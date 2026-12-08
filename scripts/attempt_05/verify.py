"""Read a saved G1 PhysX contact or lifting trial and recompute its acceptance checks."""

import argparse
import json
from pathlib import Path

import numpy as np

from carry_contacts import GROUND, MIN_IMPULSE_NS, PAYLOAD, ROBOT, SIDES, SURFACE_MARGIN_M, hand_link


SUPPORT_FINGERS = ("index", "middle")
HAND_PARTS = ("palm", "index", "middle", "thumb")
PINCH_DIGITS = ("index", "thumb")
LIMITS = {
    "hold_height_m": [0.045, 0.055],
    "hold_duration_s": 2.0,
    "vertical_force_relative_error": 0.15,
    "hand_slip_m": 0.005,
    "base_tilt_error_deg": 5.0,
    "base_height_error_m": 0.05,
    "joint_tracking_error_deg": 10.0,
    "planned_support_fraction": 0.95,
    "foot_force_n": 10.0,
    "foot_drift_m": 0.005,
    "release_duration_s": 0.5,
    "release_displacement_m": 0.005,
    "release_height_error_m": 0.002,
    "step_landing_xy_error_m": 0.020,
}
TIME_ATOL_S = 1e-7


def load_trial(directory):
    metadata = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    with np.load(directory / "trace.npz", allow_pickle=False) as archive:
        rows = {key: archive[key] for key in archive.files}
    validate_rows(rows, metadata)
    with np.load(directory / "contacts.npz", allow_pickle=False) as archive:
        contacts = {key: archive[key] for key in archive.files}
    contact_audit, digit_contact, opposed_pinch = validate_contacts(rows, contacts, metadata)
    rows.update(raw_hand_digit_contact=digit_contact, opposed_pinch_contact=opposed_pinch)
    return rows, metadata, contact_audit


def validate_rows(rows, metadata):
    """Check that each post-step observation can be joined to its commanded reference."""
    times = rows["time_s"]
    names = rows["joint_name"]
    if times.ndim != 1 or not len(times) or names.ndim != 1 or not len(names):
        raise ValueError("Expected nonempty time_s and joint_name vectors")
    if names.dtype.kind != "U" or len(set(names)) != len(names) or any(not name for name in names):
        raise ValueError("Expected unique, nonempty joint names")
    if tuple(rows["side"]) != SIDES:
        raise ValueError("Expected side order left, right")
    if "finger" in rows and tuple(rows["finger"]) != SUPPORT_FINGERS:
        raise ValueError("Expected finger support order index, middle")
    samples, joints = len(times), len(names)
    scalar = (samples,)
    xyz = (samples, 3)
    quaternion = (samples, 4)
    dof = (samples, joints)
    sides = (samples, len(SIDES))
    side_xyz = (*sides, 3)
    numeric = {
        "time_s": scalar,
        "command_time_s": scalar,
        "base_xyz_m": xyz,
        "base_target_xyz_m": xyz,
        "base_quaternion_xyzw": quaternion,
        "base_target_quaternion_xyzw": quaternion,
        "joint_requested_target_rad": dof,
        "joint_drive_target_rad": dof,
        "joint_angle_rad": dof,
        "joint_velocity_rad_s": dof,
        "joint_projected_torque_nm": dof,
        "drive_torque_pd_request_nm": dof,
        "drive_torque_pd_estimate_nm": dof,
        "drive_max_torque_nm": (joints,),
        "foot_xyz_m": side_xyz,
        "ground_normal_force_xyz_n": side_xyz,
        "box_xyz_m": xyz,
        "box_quaternion_xyzw": quaternion,
        "box_bottom_height_m": scalar,
        "hand_bar_force_xyz_n": side_xyz,
        "hand_bar_normal_force_xyz_n": side_xyz,
        "hand_bar_friction_force_xyz_n": side_xyz,
        "box_ground_normal_force_xyz_n": xyz,
        "feet_report_normal_force_xyz_n": side_xyz,
        "hand_bar_local_y_m": sides,
        "finger_support_force_z_n": (*sides, len(SUPPORT_FINGERS)),
    }
    booleans = {
        "planned_support": sides,
        "box_ground_contact": scalar,
        "hand_bar_contact": sides,
        "thumb_guard_contact": sides,
        "unexpected_box_contact": scalar,
        "unexpected_robot_ground_contact": scalar,
        "fell": scalar,
    }
    for key, shape in numeric.items():
        value = rows[key]
        if value.shape != shape or value.dtype.kind not in "iuf" or not np.isfinite(value).all():
            raise ValueError(f"{key} must have shape {shape} and contain only finite numbers")
    for key, shape in booleans.items():
        if rows[key].shape != shape or rows[key].dtype.kind != "b":
            raise ValueError(f"{key} must be a boolean array with shape {shape}")
    for key in ("base_quaternion_xyzw", "base_target_quaternion_xyzw", "box_quaternion_xyzw"):
        if not np.allclose(np.linalg.norm(rows[key], axis=1), 1, rtol=0, atol=1e-4):
            raise ValueError(f"{key} must use unit quaternions")
    if rows["phase"].shape != scalar or rows["phase"].dtype.kind != "U" or np.any(rows["phase"] == ""):
        raise ValueError("Expected one named phase per physics step")
    if rows["step"].dtype.kind not in "iu" or not np.array_equal(rows["step"], np.arange(samples)):
        raise ValueError("Expected consecutive zero-based physics step IDs")
    if metadata.get("samples", samples) != samples or metadata.get("dof_count", joints) != joints:
        raise ValueError("Run metadata and trace disagree on sample or DOF count")

    dt = float(metadata["time_step_s"])
    control_dt = float(metadata.get("control_time_step_s", dt))
    if not np.isfinite([dt, control_dt]).all() or dt <= 0 or control_dt < dt:
        raise ValueError("Expected positive physics and control periods with control >= physics")
    stride = round(control_dt / dt)
    if not np.isclose(control_dt, stride * dt, rtol=0, atol=TIME_ATOL_S):
        raise ValueError("Control period must be a whole number of physics steps")
    command_times = rows["command_time_s"]
    control_steps = rows["step"] // stride
    expected_times = command_times[0] + (rows["step"] + 1) * dt
    expected_commands = command_times[0] + control_steps * control_dt
    if not (np.diff(times) > 0).all() or not np.allclose(times, expected_times, rtol=0, atol=TIME_ATOL_S):
        raise ValueError("Observation times must be strictly increasing at the post-step physics times")
    if not np.allclose(command_times, expected_commands, rtol=0, atol=TIME_ATOL_S):
        raise ValueError("Command times must match the issuing control step")
    if "control_step" in rows and (
        rows["control_step"].dtype.kind not in "iu" or not np.array_equal(rows["control_step"], control_steps)
    ):
        raise ValueError("Control step IDs disagree with the physics step and control period")
    if stride > 1:
        source = control_steps * stride
        for key in ("phase", "joint_requested_target_rad", "joint_drive_target_rad", "base_target_xyz_m",
                    "base_target_quaternion_xyzw", "planned_support"):
            if not np.array_equal(rows[key], rows[key][source]):
                raise ValueError(f"{key} changed between control boundaries")
    if (rows["drive_max_torque_nm"] <= 0).any():
        raise ValueError("Expected positive finite drive torque limits")
    if not np.allclose(
        rows["drive_torque_pd_estimate_nm"],
        np.clip(rows["drive_torque_pd_request_nm"], -rows["drive_max_torque_nm"], rows["drive_max_torque_nm"]),
        rtol=1e-6, atol=1e-6,
    ):
        raise ValueError("Clamped PD torque disagrees with the saved request and drive limit")


def validate_contacts(rows, contacts, metadata):
    """Recombine raw contact events and check their sign, step IDs and path pairs."""
    steps = contacts["step"]
    count = steps.size
    if (steps.shape != (count,) or steps.dtype.kind not in "iu" or
            (steps < 0).any() or (steps >= len(rows["step"])).any() or (steps[1:] < steps[:-1]).any()):
        raise ValueError("Contact records must be ordered by valid physics step IDs")
    if metadata.get("contact_event_rows", count) != count:
        raise ValueError("Run metadata and contact archive disagree on event count")
    path_keys = ("actor0_path", "actor1_path", "collider0_path", "collider1_path")
    for key in (*path_keys, "kind"):
        if contacts[key].shape != (count,) or contacts[key].dtype.kind != "U" or (contacts[key] == "").any():
            raise ValueError(f"Expected one nonempty {key} string per contact record")
    for key in ("point_xyz_m", "impulse_on_actor0_xyz_ns", "force_on_actor0_xyz_n", "normal_on_actor0_xyz", "separation_m"):
        shape = (count,) if key == "separation_m" else (count, 3)
        if contacts[key].shape != shape or contacts[key].dtype.kind not in "iuf" or not np.isfinite(contacts[key]).all():
            raise ValueError(f"Expected finite contact data in {key}, shape {shape}")
    kind = contacts["kind"]
    if not np.isin(kind, ("normal", "friction")).all():
        raise ValueError("Contact kind must be normal or friction")
    impulse = contacts["impulse_on_actor0_xyz_ns"]
    force = contacts["force_on_actor0_xyz_n"]
    if not np.allclose(force, impulse / float(metadata["time_step_s"]), rtol=1e-6, atol=1e-6):
        raise ValueError("Raw contact force must equal impulse divided by physics step size")
    threshold = metadata.get("contact_active_min_impulse_ns", MIN_IMPULSE_NS)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Expected positive active contact impulse threshold")
    active = (kind == "normal") & (np.linalg.norm(impulse, axis=1) > threshold)
    permitted = set(metadata["contact_allowed_hand_parts"])
    record_all_own_bar_contacts = metadata.get("all_own_hand_bar_contacts", False)
    hand_contact = np.zeros_like(rows["hand_bar_contact"])
    digits = np.zeros((*hand_contact.shape, len(HAND_PARTS)), dtype=bool)
    opposed_pinch = np.zeros((*hand_contact.shape, len(PINCH_DIGITS)), dtype=bool)
    bars_z = {
        f"{PAYLOAD}/{part['name']}": (part["center_xyz_m"][2], part["size_xyz_m"][2] / 2)
        for part in metadata.get("shape_parts", ()) if part["name"] in ("left_bar", "right_bar")
    }
    payload_up = up_vectors(rows["box_quaternion_xyzw"])
    box_ground = np.zeros_like(rows["box_ground_contact"])
    normal = np.zeros_like(rows["hand_bar_force_xyz_n"], dtype=float)
    friction = np.zeros_like(normal)
    box_ground_force = np.zeros_like(rows["box_ground_normal_force_xyz_n"], dtype=float)
    foot_force = np.zeros_like(rows["feet_report_normal_force_xyz_n"], dtype=float)
    unexpected = {key: np.zeros(len(rows["step"]), dtype=bool) for key in
                  ("unexpected_box_contact", "unexpected_robot_ground_contact")}
    first_unexpected = {}
    own_bars = {f"{PAYLOAD}/{side}_bar": side for side in SIDES}
    feet = {f"{ROBOT}/{side}_ankle_roll_link": index for index, side in enumerate(SIDES)}
    paths = zip(*(contacts[key] for key in path_keys))
    for event, (step, (actor0, actor1, collider0, collider1)) in enumerate(zip(steps, paths)):
        is_normal = active[event]
        actors = (actor0, actor1)
        colliders = (collider0, collider1)
        ground_slot = next((slot for slot in range(2) if GROUND in (actors[slot], colliders[slot])), None)
        if ground_slot is not None and is_normal:
            other = actors[1 - ground_slot]
            force_on_other = (1 if ground_slot == 1 else -1) * force[event]
            if other == PAYLOAD:
                box_ground[step] = True
                box_ground_force[step] += force_on_other
            elif other in feet:
                foot_force[step, feet[other]] += force_on_other
            elif other.startswith(ROBOT + "/") and not hand_link(other, colliders[1 - ground_slot]):
                key = "unexpected_robot_ground_contact"
                unexpected[key][step] = True
                first_unexpected.setdefault(key, dict(zip(path_keys, (actor0, actor1, collider0, collider1))))
        if PAYLOAD not in actors or ground_slot is not None:
            continue
        slot = actors.index(PAYLOAD)
        side = own_bars.get(colliders[slot])
        partner = hand_link(actors[1 - slot], colliders[1 - slot])
        own_hand = bool(partner and side == partner[0])
        intended = own_hand and partner[1] in permitted
        if own_hand and is_normal:
            digits[step, SIDES.index(side), HAND_PARTS.index(partner[1])] = True
        if not intended and is_normal:
            key = "unexpected_box_contact"
            unexpected[key][step] = True
            first_unexpected.setdefault(key, dict(zip(path_keys, (actor0, actor1, collider0, collider1))))
        if not (intended or (own_hand and record_all_own_bar_contacts)):
            continue
        side_index = SIDES.index(side)
        force_on_box = (1 if slot == 0 else -1) * force[event]
        if is_normal:
            hand_contact[step, side_index] = True
            normal[step, side_index] += force_on_box
            part = partner[1]
            if metadata["grip"] == "pinch" and part in PINCH_DIGITS and colliders[slot] in bars_z:
                local_up = payload_up[step]
                sign = -1 if part == "index" else 1
                face_center, half_height = bars_z[colliders[slot]]
                face_z = face_center - sign * half_height
                local_z = np.dot(contacts["point_xyz_m"][event] - rows["box_xyz_m"][step], local_up)
                cosine = sign * np.dot(force_on_box, local_up) / np.linalg.norm(force_on_box)
                if cosine >= 0.7 and abs(local_z - face_z) <= SURFACE_MARGIN_M:
                    opposed_pinch[step, side_index, PINCH_DIGITS.index(part)] = True
        elif kind[event] == "friction":
            friction[step, side_index] += force_on_box

    for key, actual in {
        "hand_bar_contact": hand_contact, "box_ground_contact": box_ground, **unexpected,
    }.items():
        if not np.array_equal(rows[key], actual):
            raise ValueError(f"{key} differs from the raw contact records")
    for key, actual in {
        "hand_bar_normal_force_xyz_n": normal, "hand_bar_friction_force_xyz_n": friction,
        "hand_bar_force_xyz_n": normal + friction, "box_ground_normal_force_xyz_n": box_ground_force,
        "feet_report_normal_force_xyz_n": foot_force,
    }.items():
        if not np.allclose(rows[key], actual, rtol=1e-5, atol=1e-5):
            raise ValueError(f"{key} differs from raw actor contact forces")
    foot_sensor = rows["ground_normal_force_xyz_n"]
    loaded = np.linalg.norm(foot_sensor, axis=2) > 1.0
    audit = dict(
        events=count,
        supported_foot_force_difference_n=peak(rows, np.where(loaded, np.linalg.norm(foot_sensor - foot_force, axis=2), 0.0), SIDES),
        feet_with_agreeing_force_direction_fraction=float(((foot_sensor * foot_force).sum(axis=2)[loaded] > 0).mean()) if loaded.any() else None,
        first_unexpected_contact_pairs=first_unexpected,
    )
    return audit, digits, opposed_pinch


def runs(mask):
    """Return (start, stop) physics step slices for contiguous true samples."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def sample(rows, index, **details):
    return dict(step=int(index), time_s=float(rows["time_s"][index]), phase=str(rows["phase"][index]), **details)


def first_violation(rows, violated, values=None, limit=None, columns=None):
    indexes = np.argwhere(violated)
    if not len(indexes):
        return None
    first = tuple(indexes[0])
    result = sample(rows, first[0])
    if values is not None:
        result.update(value=float(values[first]), limit=limit)
    if columns is not None:
        result["component"] = str(columns[first[1]])
    return result


def peak(rows, values, columns=None, steps=None):
    index = np.unravel_index(np.abs(values).argmax(), values.shape)
    step = index[0] if steps is None else steps[index[0]]
    result = sample(rows, step, value=float(values[index]))
    if columns is not None:
        result["component"] = str(columns[index[1]])
    return result


def up_vectors(quaternions):
    x, y, z, w = quaternions.T
    return np.column_stack((2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)))


def balance(rows):
    up = up_vectors(rows["base_quaternion_xyzw"])
    desired = up_vectors(rows["base_target_quaternion_xyzw"])
    tilt = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(up, desired), axis=1), (up * desired).sum(axis=1)))
    height = np.abs(rows["base_xyz_m"][:, 2] - rows["base_target_xyz_m"][:, 2])
    joint = np.rad2deg(np.abs(rows["joint_angle_rad"] - rows["joint_requested_target_rad"]))
    support = rows["planned_support"]
    planned = support.any(axis=1)
    force = rows["ground_normal_force_xyz_n"][:, :, 2]
    insufficient = support & (force < LIMITS["foot_force_n"])
    fraction = float((~insufficient[planned].any(axis=1)).mean()) if planned.any() else None
    drift = np.zeros(support.shape)
    feet = rows["foot_xyz_m"][:, :, :2]
    for side in range(len(SIDES)):
        for start, stop in runs(support[:, side]):
            drift[start:stop, side] = np.linalg.norm(feet[start:stop, side] - feet[start, side], axis=1)

    support_failure = None
    if fraction is None:
        support_failure = {"reason": "missing_planned_support"}
    elif fraction < LIMITS["planned_support_fraction"]:
        support_failure = first_violation(rows, insufficient, force, LIMITS["foot_force_n"], SIDES)
        support_failure.update(fraction=fraction, fraction_limit=LIMITS["planned_support_fraction"])
    failures = {
        "no_fall": first_violation(rows, rows["fell"]),
        "no_unexpected_robot_ground_contact": first_violation(rows, rows["unexpected_robot_ground_contact"]),
        "base_tilt": first_violation(rows, tilt > LIMITS["base_tilt_error_deg"], tilt, LIMITS["base_tilt_error_deg"]),
        "base_height": first_violation(rows, height > LIMITS["base_height_error_m"], height, LIMITS["base_height_error_m"]),
        "joint_tracking": first_violation(
            rows, joint > LIMITS["joint_tracking_error_deg"], joint, LIMITS["joint_tracking_error_deg"], rows["joint_name"]
        ),
        "planned_support": support_failure,
        "foot_drift": first_violation(rows, drift > LIMITS["foot_drift_m"], drift, LIMITS["foot_drift_m"], SIDES),
    }
    metrics = {
        "max_base_tilt_error_deg": peak(rows, tilt),
        "max_base_height_error_m": peak(rows, height),
        "max_joint_tracking_error_deg": peak(rows, joint, rows["joint_name"]),
        "max_command_reference_difference_deg": peak(
            rows, np.rad2deg(rows["joint_drive_target_rad"] - rows["joint_requested_target_rad"]), rows["joint_name"]
        ),
        "planned_support_fraction": fraction,
        "foot_support_fraction": {
            name: float((~insufficient[support[:, side], side]).mean()) if support[:, side].any() else None
            for side, name in enumerate(SIDES)
        },
        "max_foot_drift_m": {name: peak(rows, drift[:, side]) for side, name in enumerate(SIDES)},
    }
    return failures, metrics


def drive_metrics(rows, dt):
    names = rows["joint_name"]
    request = rows["drive_torque_pd_request_nm"]
    estimate = rows["drive_torque_pd_estimate_nm"]
    projected = rows["joint_projected_torque_nm"]
    limited = np.abs(request) >= rows["drive_max_torque_nm"]
    joints = {}
    for joint, name in enumerate(names):
        spans = runs(limited[:, joint])
        longest = max(spans, key=lambda span: span[1] - span[0], default=None)
        interval = None
        if longest is not None:
            start, stop = longest
            interval = dict(first_sample=sample(rows, start), last_sample=sample(rows, stop - 1),
                            duration_s=float((stop - start) * dt))
        joints[str(name)] = dict(fraction=float(limited[:, joint].mean()), longest_contiguous=interval)
    wrist = {
        str(name): dict(projected_nm=peak(rows, projected[:, joint]), estimated_drive_nm=peak(rows, estimate[:, joint]),
                        requested_drive_nm=peak(rows, request[:, joint]))
        for joint, name in enumerate(names) if "wrist" in name
    }
    return dict(saturation_from_pd_estimate=joints, wrist=wrist,
                max_projected_torque_nm=peak(rows, projected, names),
                max_estimated_drive_torque_nm=peak(rows, estimate, names),
                max_requested_drive_torque_nm=peak(rows, request, names))


def grip_metrics(rows, selection):
    force = rows["hand_bar_force_xyz_n"][selection]
    slide = np.abs(rows["hand_bar_local_y_m"][selection] - rows["hand_bar_local_y_m"][selection[0]])
    finger = rows["finger_support_force_z_n"][selection]
    guard = rows["thumb_guard_contact"][selection]
    metrics = {
        "mean_hand_force_xyz_n": dict(zip(SIDES, force.mean(axis=0).tolist())),
        "mean_hand_normal_force_xyz_n": dict(zip(SIDES, rows["hand_bar_normal_force_xyz_n"][selection].mean(axis=0).tolist())),
        "mean_hand_friction_force_xyz_n": dict(zip(SIDES, rows["hand_bar_friction_force_xyz_n"][selection].mean(axis=0).tolist())),
        "max_hand_vertical_force_n": {name: peak(rows, force[:, side, 2], steps=selection) for side, name in enumerate(SIDES)},
        "max_hand_slip_m": {name: peak(rows, slide[:, side], steps=selection) for side, name in enumerate(SIDES)},
        "finger_support": {
            name: {
                digit_name: dict(peak_force_n=peak(rows, finger[:, side, digit], steps=selection),
                                 positive_fraction=float((finger[:, side, digit] > 0).mean()))
                for digit, digit_name in enumerate(SUPPORT_FINGERS)
            }
            for side, name in enumerate(SIDES)
        },
        "thumb_guard_contact_samples": dict(zip(SIDES, guard.sum(axis=0).tolist())),
        "first_thumb_guard_contact": {
            name: sample(rows, selection[np.flatnonzero(guard[:, side])[0]]) if guard[:, side].any() else None
            for side, name in enumerate(SIDES)
        },
    }
    if "raw_hand_digit_contact" in rows:
        digits = rows["raw_hand_digit_contact"][selection]
        metrics["any_bar_contact_by_hand_part_samples"] = {
            name: dict(zip(HAND_PARTS, digits[:, side].sum(axis=0).tolist())) for side, name in enumerate(SIDES)
        }
    return metrics


def synchronized_support(rows, indexes, active):
    support = rows["finger_support_force_z_n"][indexes] > 0
    both_fingers = support.all(axis=2)
    return dict(
        active_samples=len(indexes),
        individual_finger_samples={name: dict(zip(SUPPORT_FINGERS, support[:, side].sum(axis=0).tolist()))
                                   for side, name in enumerate(SIDES) if active[side]},
        synchronized_fingers_per_hand_samples={name: int(both_fingers[:, side].sum())
                                               for side, name in enumerate(SIDES) if active[side]},
        synchronized_hands_and_fingers_samples=int(both_fingers[:, active].all(axis=1).sum()),
    )


def pinch_checks(rows, indexes, active):
    opposed = rows["opposed_pinch_contact"][indexes][:, active]
    sides = np.asarray(SIDES)[active]
    paired = opposed.all(axis=2)
    data = dict(
        intended_face_contact_samples={name: dict(zip(PINCH_DIGITS, opposed[:, i].sum(axis=0).tolist()))
                                       for i, name in enumerate(sides)},
        simultaneous_opposing_contacts_samples=dict(zip(sides, paired.sum(axis=0).tolist())),
        simultaneous_pinch_for_all_active_hands_samples=int(paired.all(axis=1).sum()),
    )
    failure = None
    if not paired.all(axis=1).any():
        failure = {"reason": "no_sample_with_simultaneous_opposing_contacts_for_all_active_hands"}
        if len(indexes):
            failure.update(sample(rows, indexes[-1]))
    return failure, data


def contact_checks(rows, metadata):
    active_names = metadata.get("active_hands", list(SIDES))
    active = np.isin(SIDES, active_names)
    if not active.any() or set(active_names) - set(SIDES):
        raise ValueError("active_hands must name one or both trial hands")
    phase = rows["phase"]
    contact_phase = np.isin(phase, ("close", "contact_hold", "hold"))
    grounded = rows["box_ground_contact"]
    contact_rows = np.flatnonzero(contact_phase & grounded)
    hold_rows = np.flatnonzero(np.isin(phase, ("contact_hold", "hold")))
    grounded_hold_rows = hold_rows[grounded[hold_rows]]
    matches = rows["hand_bar_contact"][contact_rows][:, active]
    support = rows["finger_support_force_z_n"][contact_rows][:, active]
    open_phase = np.isin(phase, ("settle", "released"))
    checks = {
        "open_pose_separation": first_violation(rows, open_phase & rows["hand_bar_contact"].any(axis=1)),
        "grounded_grip_contact": None,
    }
    if not open_phase.any():
        checks["open_pose_separation"] = {"reason": "no_open_pose_observations"}
    if not len(contact_rows) or not matches.all(axis=1).any():
        checks["grounded_grip_contact"] = {"reason": "no_grounded_sample_with_all_active_hands_in_contact"}
        if contact_phase.any():
            checks["grounded_grip_contact"].update(sample(rows, np.flatnonzero(contact_phase)[0]))
    metrics = {
        "selected_hands": list(np.asarray(SIDES)[active]),
        "grounded_contact_phase_samples": len(contact_rows),
        "grounded_samples_with_all_active_hands_in_contact": int(matches.all(axis=1).sum()),
        "grounded_contact_hold_samples": len(grounded_hold_rows),
        "contact_hold_samples": len(hold_rows),
    }
    if len(hold_rows):
        height = rows["box_bottom_height_m"][hold_rows]
        metrics["contact_hold_bottom_height_range_m"] = [float(height.min()), float(height.max())]
        metrics["contact_hold_grip"] = grip_metrics(rows, hold_rows)
    if metadata["grip"] == "wrap":
        metrics["grounded_finger_support_synchrony"] = synchronized_support(rows, contact_rows, active)
        metrics["grounded_hold_finger_support_synchrony"] = synchronized_support(rows, grounded_hold_rows, active)
        missing = np.argwhere(~(support > 0).any(axis=0))
        checks["under_bar_finger_support"] = None
        if len(missing):
            side, digit = missing[0]
            checks["under_bar_finger_support"] = dict(
                hand=str(np.asarray(SIDES)[active][side]), finger=SUPPORT_FINGERS[digit],
                reason="no_upward_finger_contact_below_bar_while_grounded",
            )
            if len(contact_rows):
                checks["under_bar_finger_support"].update(sample(rows, contact_rows[0]))
    if metadata["grip"] == "pinch":
        checks["pinch_contacts"], metrics["grounded_opposing_pinch_contacts"] = pinch_checks(rows, contact_rows, active)
    if len(contact_rows):
        metrics.update(grip_metrics(rows, contact_rows))
    return checks, metrics


def hold_checks(rows, metadata):
    times = rows["time_s"]
    height = rows["box_bottom_height_m"]
    low, high = LIMITS["hold_height_m"]
    hold = rows["phase"] == "hold"
    valid = hold & (height >= low) & (height <= high) & ~rows["box_ground_contact"]
    interval = max(runs(valid), key=lambda span: span[1] - span[0], default=None)
    hold_rows = np.flatnonzero(hold)
    checks = {"hold_height_and_ground_separation": None}
    metrics = {"longest_eligible_hold_window": None}
    wrap = metadata["grip"] == "wrap"
    both_hands = np.ones(len(SIDES), dtype=bool)
    if not wrap:
        grounded_close = np.flatnonzero((rows["phase"] == "close") & rows["box_ground_contact"])
        _, metrics["grounded_closing_pinch_contacts"] = pinch_checks(rows, grounded_close, both_hands)
    if len(hold_rows):
        metrics.update(hold_phase_bottom_height_range_m=[float(height[hold].min()), float(height[hold].max())],
                       hold_phase_grounded_samples=int((hold & rows["box_ground_contact"]).sum()))
    if interval is None:
        failure = dict(reason="no_airborne_hold_sample_in_height_band", height_band_m=LIMITS["hold_height_m"])
        if len(hold_rows):
            start = hold_rows[0]
            failure.update(sample(rows, start, value=float(height[start]), grounded=bool(rows["box_ground_contact"][start])))
            metrics.update(grip_metrics(rows, hold_rows))
            metrics["grip_metrics_window"] = "commanded_hold_phase"
            if not wrap:
                _, metrics["opposing_pinch_contacts"] = pinch_checks(rows, hold_rows, both_hands)
        checks["hold_height_and_ground_separation"] = failure
        return checks, metrics

    start, stop = interval
    duration = float(times[stop - 1] - times[start])
    metrics["longest_eligible_hold_window"] = dict(first=sample(rows, start), last=sample(rows, stop - 1), duration_s=duration)
    if duration + TIME_ATOL_S < LIMITS["hold_duration_s"]:
        failure_index = stop if stop < len(times) else stop - 1
        checks["hold_height_and_ground_separation"] = sample(
            rows, failure_index, value=duration, limit=LIMITS["hold_duration_s"],
            observed_height_m=float(height[failure_index]), grounded=bool(rows["box_ground_contact"][failure_index]),
        )
    metrics.update(grip_metrics(rows, np.arange(start, stop)))
    metrics["grip_metrics_window"] = "longest_eligible_hold_window"
    if wrap:
        metrics["finger_support_synchrony"] = synchronized_support(rows, np.arange(start, stop), both_hands)
    else:
        checks["pinch_contacts"], metrics["opposing_pinch_contacts"] = pinch_checks(
            rows, np.arange(start, stop), both_hands
        )
    mass = float(metadata["mass_kg"])
    weight = mass * float(metadata["gravity_m_s2"])
    if not np.isfinite(weight) or weight <= 0:
        raise ValueError("Expected a positive finite payload weight")
    mean_force = float(rows["hand_bar_force_xyz_n"][start:stop, :, 2].sum(axis=1).mean())
    relative_error = abs(mean_force - weight) / weight
    metrics.update(mean_total_hand_vertical_force_n=mean_force, payload_weight_n=weight,
                   vertical_force_relative_error=relative_error)
    checks["vertical_force"] = None
    if relative_error > LIMITS["vertical_force_relative_error"]:
        checks["vertical_force"] = sample(rows, stop - 1, value=relative_error, limit=LIMITS["vertical_force_relative_error"])
    lost_hand = np.argwhere(~rows["hand_bar_contact"][start:stop])
    checks["continuous_hand_contact"] = (
        sample(rows, start + lost_hand[0, 0], hand=SIDES[lost_hand[0, 1]]) if len(lost_hand) else None
    )
    slide = np.abs(rows["hand_bar_local_y_m"][start:stop] - rows["hand_bar_local_y_m"][start])
    excess = np.argwhere(slide > LIMITS["hand_slip_m"])
    checks["hand_slip"] = None
    if len(excess):
        row, side = excess[0]
        checks["hand_slip"] = sample(rows, start + row, hand=SIDES[side], value=float(slide[row, side]), limit=LIMITS["hand_slip_m"])
    if wrap:
        missing = np.argwhere(~(rows["finger_support_force_z_n"][start:stop] > 0).any(axis=0))
        checks["under_bar_finger_support"] = None
        if len(missing):
            side, digit = missing[0]
            checks["under_bar_finger_support"] = sample(rows, stop - 1, hand=SIDES[side], finger=SUPPORT_FINGERS[digit], value=0.0)
    return checks, metrics


def release_checks(rows):
    times = rows["time_s"]
    grounded = rows["box_ground_contact"]
    touching = rows["hand_bar_contact"].any(axis=1)
    opening = np.flatnonzero(rows["phase"] == "open")
    checks = {"grounded_before_opening": None, "release_observation": None}
    metrics = {"release_window": None}
    if not len(opening):
        checks["grounded_before_opening"] = {"reason": "no_open_phase"}
        checks["release_observation"] = {"reason": "no_open_phase"}
        return checks, metrics
    begin_open = opening[0]
    if not begin_open or not grounded[begin_open - 1]:
        checks["grounded_before_opening"] = sample(rows, begin_open, reason="ground_contact_missing_before_open_command")

    # A pressureless sample during opening can occur while the fingers are
    # still around the rod. Use the first sustained bilateral separation.
    after_open = np.flatnonzero(touching[begin_open:])
    start = begin_open + after_open[-1] + 1 if len(after_open) else begin_open
    if start >= len(times):
        checks["release_observation"] = sample(rows, len(times) - 1, reason="hands_remained_in_contact_after_open_command")
        return checks, metrics
    requested_end = times[start] + LIMITS["release_duration_s"]
    end = int(np.searchsorted(times, requested_end - TIME_ATOL_S))
    if end >= len(times):
        end = len(times) - 1
        checks["release_observation"] = sample(rows, end, reason="release_observation_too_short",
                                               value=float(times[end] - times[start]), limit=LIMITS["release_duration_s"])
    selection = np.arange(start, end + 1)
    xy = rows["box_xyz_m"][selection, :2]
    drift = np.linalg.norm(xy - xy[0], axis=1)
    bottom = rows["box_bottom_height_m"][selection]
    height_error = np.abs(bottom)
    first_pressureless = begin_open + int(np.flatnonzero(~touching[begin_open:])[0])
    metrics["release_window"] = dict(first=sample(rows, start), last=sample(rows, end), duration_s=float(times[end] - times[start]),
                                     last_rod_contact=sample(rows, start - 1) if len(after_open) else None,
                                     first_pressureless_sample=sample(rows, first_pressureless),
                                     contact_samples_before_sustained_separation=int(touching[first_pressureless:start].sum()),
                                     max_horizontal_displacement_m=peak(rows, drift, steps=selection),
                                     max_bottom_height_deviation_m=peak(rows, height_error, steps=selection),
                                     max_bottom_height_change_m=peak(rows, np.abs(bottom - bottom[0]), steps=selection))
    for name, violation in (("ground_contact", ~grounded[selection]), ("hand_separation", touching[selection])):
        indexes = np.flatnonzero(violation)
        checks[f"release_{name}"] = sample(rows, start + indexes[0]) if len(indexes) else None
    for name, values, limit in (("horizontal_displacement", drift, LIMITS["release_displacement_m"]),
                                ("bottom_height", height_error, LIMITS["release_height_error_m"])):
        indexes = np.flatnonzero(values > limit)
        checks[f"release_{name}"] = (
            sample(rows, start + indexes[0], value=float(values[indexes[0]]), limit=limit) if len(indexes) else None
        )
    return checks, metrics


def step_checks(rows, mode):
    """Check every scheduled swing and the first loaded sample of its landing."""
    planned = rows["planned_support"]
    single = planned.sum(axis=1) == 1
    checks, metrics = {}, []
    if not single.any():
        if mode == "unloaded":
            checks["planned_step"] = {"reason": "no_single_support_window"}
        return checks, metrics
    targets = rows.get("foot_target_xyz_m")
    com_ground = rows.get("combined_com_ground_xy_m")
    if targets is None or targets.shape != rows["foot_xyz_m"].shape or not np.isfinite(targets).all():
        raise ValueError("Stepping records require finite per-step targets for both feet")
    if com_ground is None or com_ground.shape != (len(single), 2) or not np.isfinite(com_ground).all():
        raise ValueError("Stepping records require a finite combined COM projection at every physics step")
    double = planned.all(axis=1)
    loaded = rows["ground_normal_force_xyz_n"][:, :, 2] >= LIMITS["foot_force_n"]
    for number, (start, stop) in enumerate(runs(single), start=1):
        support = int(planned[start].argmax())
        swing = 1 - support
        prefix = f"step_{number}"
        result = dict(support_foot=SIDES[support], swing_foot=SIDES[swing],
                      switch_first=sample(rows, start), switch_last=sample(rows, stop - 1),
                      combined_com_xy_at_switch_m=com_ground[start].tolist())
        metrics.append(result)
        if not planned[start:stop, support].all():
            checks[prefix + "_plan"] = sample(rows, start, reason="planned_support_foot_changed_without_double_support")
            continue
        support_fraction = float(loaded[start:stop, support].mean())
        result["planned_stance_foot_contact_fraction"] = support_fraction
        checks[prefix + "_stance_support"] = None
        if support_fraction < LIMITS["planned_support_fraction"]:
            first_unloaded = start + np.flatnonzero(~loaded[start:stop, support])[0]
            checks[prefix + "_stance_support"] = sample(
                rows, first_unloaded, foot=SIDES[support], value=support_fraction,
                limit=LIMITS["planned_support_fraction"],
            )
        checks[prefix + "_swing_unloaded"] = (
            sample(rows, stop - 1, foot=SIDES[swing], reason="swing_foot_never_unloaded")
            if loaded[start:stop, swing].all() else None
        )
        landing_candidates = np.flatnonzero(double[stop:] & loaded[stop:].all(axis=1))
        landing = stop + landing_candidates[0] if len(landing_candidates) else None
        if landing is None or not double[stop:landing + 1].all():
            checks[prefix + "_landing"] = sample(rows, min(stop, len(single) - 1), reason="no_loaded_double_support_after_swing")
            continue
        observed = rows["foot_xyz_m"][landing, swing, :2]
        expected = targets[landing, swing, :2]
        error = float(np.linalg.norm(observed - expected))
        limit = LIMITS["step_landing_xy_error_m"]
        result["landing"] = sample(rows, landing, target_xy_m=expected.tolist(), actual_xy_m=observed.tolist(),
                                   horizontal_error_m=error, combined_com_ground_xy_m=com_ground[landing].tolist(),
                                   travel_since_switch_m=float(np.linalg.norm(observed - rows["foot_xyz_m"][start, swing, :2])))
        checks[prefix + "_landing"] = sample(rows, landing, foot=SIDES[swing], value=error, limit=limit) if error > limit else None
        left_double = np.flatnonzero(~double[landing:])
        double_end = landing + left_double[0] if len(left_double) else len(single)
        after_landing = loaded[landing:double_end].all(axis=1)
        stable_fraction = float(after_landing.mean())
        result["double_support_contact_fraction_after_landing"] = stable_fraction
        checks[prefix + "_double_support_after_landing"] = None
        if stable_fraction < LIMITS["planned_support_fraction"]:
            first_unloaded = landing + np.flatnonzero(~after_landing)[0]
            checks[prefix + "_double_support_after_landing"] = sample(
                rows, first_unloaded, value=stable_fraction, limit=LIMITS["planned_support_fraction"],
            )
        if mode == "carry":
            selection = np.arange(start, landing + 1)
            grounded = np.flatnonzero(rows["box_ground_contact"][selection])
            checks[prefix + "_payload_airborne"] = sample(rows, start + grounded[0]) if len(grounded) else None
            # Landing can transfer load between hands while both remain wrapped.
            # Verify that the payload never loses upward support from both hands.
            vertical_force = rows["hand_bar_force_xyz_n"][selection, :, 2].sum(axis=1)
            unsupported = np.flatnonzero(vertical_force <= 0)
            checks[prefix + "_hands_support_payload"] = (
                sample(rows, start + unsupported[0], value=float(vertical_force[unsupported[0]]))
                if len(unsupported) else None
            )
            slide = np.abs(rows["hand_bar_local_y_m"][selection] - rows["hand_bar_local_y_m"][start])
            limit = LIMITS["hand_slip_m"]
            result["max_hand_slip_m"] = {name: peak(rows, slide[:, side], steps=selection) for side, name in enumerate(SIDES)}
            violations = np.argwhere(slide > limit)
            checks[prefix + "_hand_slip"] = None
            if len(violations):
                step, side = violations[0]
                checks[prefix + "_hand_slip"] = sample(rows, start + step, hand=SIDES[side], value=float(slide[step, side]), limit=limit)
    return checks, metrics


def carried_step_checks(rows):
    """Check the payload through the full transfer, swing and post-landing stop."""
    carried = np.flatnonzero(np.char.startswith(rows["phase"], "carry_step_"))
    if not len(carried):
        return {}, None
    start = carried[0]
    height = rows["box_bottom_height_m"][carried]
    grounded = rows["box_ground_contact"][carried] | (height <= 0)
    touching = rows["hand_bar_contact"][carried]
    vertical_force = rows["hand_bar_force_xyz_n"][carried, :, 2].sum(axis=1)
    slide = np.abs(rows["hand_bar_local_y_m"][carried] - rows["hand_bar_local_y_m"][start])
    missing_by_hand = {name: carried[~touching[:, i]] for i, name in enumerate(SIDES)}
    limit = LIMITS["hand_slip_m"]
    metrics = dict(first=sample(rows, start), last=sample(rows, carried[-1]),
                   min_bottom_height_m=float(height.min()), max_bottom_height_m=float(height.max()),
                   mean_hand_vertical_force_n=float(vertical_force.mean()),
                   min_hand_vertical_force_n=float(vertical_force.min()),
                   both_hands_with_contact_load_samples=int(touching.all(axis=1).sum()),
                   samples_without_contact_load_by_hand={name: len(missing) for name, missing in missing_by_hand.items()},
                   first_sample_without_contact_load_by_hand={
                       name: sample(rows, missing[0]) if len(missing) else None
                       for name, missing in missing_by_hand.items()
                   },
                   max_hand_slip_m={side: peak(rows, slide[:, i], steps=carried) for i, side in enumerate(SIDES)})
    checks = dict(carry_step_airborne=None, carry_step_hands_support_payload=None, carry_step_slip=None)
    if grounded.any():
        bad = carried[np.flatnonzero(grounded)[0]]
        checks["carry_step_airborne"] = sample(rows, bad, value=float(rows["box_bottom_height_m"][bad]))
    unsupported = np.flatnonzero(vertical_force <= 0)
    if len(unsupported):
        i = unsupported[0]
        checks["carry_step_hands_support_payload"] = sample(rows, carried[i], value=float(vertical_force[i]))
    exceeded = np.argwhere(slide > limit)
    if len(exceeded):
        i, side = exceeded[0]
        checks["carry_step_slip"] = sample(rows, carried[i], hand=SIDES[side], value=float(slide[i, side]), limit=limit)
    return checks, metrics


def summarize(rows, metadata, contact_audit=None):
    dt = float(metadata["time_step_s"])
    mode = metadata["mode"]
    grip = metadata["grip"]
    termination = metadata["termination_reason"]
    if mode not in ("contact", "carry", "unloaded") or grip not in ("wrap", "pinch"):
        raise ValueError(f"Unsupported trial mode or grip: {mode}, {grip}")
    failures, balance_data = balance(rows)
    failures["no_unexpected_box_contact"] = first_violation(rows, rows["unexpected_box_contact"])
    failures["completed"] = None if termination == "completed" else sample(rows, len(rows["time_s"]) - 1, reason=termination)
    if mode == "contact":
        phase_failures, task_data = contact_checks(rows, metadata)
    elif mode == "carry":
        phase_failures, task_data = hold_checks(rows, metadata)
        release_failures, release_data = release_checks(rows)
        phase_failures.update(release_failures)
        task_data.update(release_data)
        carry_failures, carry_data = carried_step_checks(rows)
        phase_failures.update(carry_failures)
        if carry_data is not None:
            task_data["loaded_transfer"] = carry_data
    else:
        phase_failures, task_data = {}, {}
    if mode != "contact":
        step_failures, step_data = step_checks(rows, mode)
        phase_failures.update(step_failures)
        if step_data:
            task_data["steps"] = step_data
    failures.update(phase_failures)
    checks = {name: failure is None for name, failure in failures.items()}
    if contact_audit is not None:
        for key, pair in contact_audit["first_unexpected_contact_pairs"].items():
            check = "no_" + key
            failures[check]["contact_pair"] = pair
    failures = [dict(check=name, **failure) for name, failure in failures.items() if failure is not None]
    failures.sort(key=lambda failure: failure.get("step", len(rows["step"])))
    return dict(
        passed=not failures, trace_alignment_verified=True, mode=mode, geometry=metadata.get("geometry"), grip=grip, samples=len(rows["step"]),
        time_step_s=dt, control_time_step_s=float(metadata.get("control_time_step_s", dt)),
        first_observation_time_s=float(rows["time_s"][0]), last_observation_time_s=float(rows["time_s"][-1]),
        limits=LIMITS, checks=checks, first_failure=failures[0] if failures else None, failures=failures,
        balance=balance_data, drive=drive_metrics(rows, dt), task=task_data, termination_reason=termination,
        contact_audit=contact_audit, release_bottom_height_reference_m=0.0,
        joint_tracking_reference="joint_requested_target_rad",
        saturation_source="absolute uncapped PD estimate at or above the authored drive limit",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial_dir", type=Path, help="Directory containing run.json, trace.npz and contacts.npz")
    parser.add_argument("--require-pass", action="store_true", help="Exit with status 1 if physical acceptance fails")
    args = parser.parse_args()
    try:
        rows, metadata, contact_audit = load_trial(args.trial_dir)
        result = summarize(rows, metadata, contact_audit)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(2, f"Invalid trial record: {error}\n")
    report = args.trial_dir / "verification.json"
    report.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified {result['samples']} observations, pass={result['passed']}: {report}")
    if result["first_failure"]:
        print(json.dumps(result["first_failure"], ensure_ascii=False))
    if args.require_pass and not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
