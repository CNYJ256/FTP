"""Independent tiered acceptance for Attempt 06 loaded_run.py archives.

Usage: conda run -n torch python scripts/attempt_06/loaded_verify.py TRIAL [--profile auto|D|E|F]
Writes acceptance_loaded.json without modifying run.json or other verdicts.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

THRESHOLDS = {
    "F": {"distance_m": 1.0, "endpoint_error_m": .10, "cross_track_m": .15,
          "slip_m": .005, "hold_height_m": .030, "release_drift_m": .005,
          "double_support_n": 10.0, "final_double_support_fraction": .95},
    "E": {"handover_blend": 1.0, "slip_m": .005, "hold_height_m": .030},
    "D": {"slip_m": .005, "hold_height_m": .030},
}
REQUIRED = ("step", "time_s", "phase", "base_xyz_m", "base_quaternion_xyzw", "base_velocity_xyz_m_s",
            "joint_angle_rad", "joint_drive_target_rad", "joint_projected_torque_nm", "box_xyz_m",
            "box_quaternion_xyzw", "box_bottom_height_m", "box_velocity_xyz_m_s", "hand_bar_local_y_m",
            "ground_normal_force_xyz_n", "fell", "box_ground_contact", "hand_bar_contact",
            "unexpected_box_contact", "unexpected_robot_ground_contact", "filtered_support_n", "blend")


def true_runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def longest_true(mask, dt):
    return max(((end - start) * dt for start, end in true_runs(mask)), default=0.0)


def first_bad(mask, time, phase, metric, threshold=None, detail=None):
    idx = np.flatnonzero(mask)
    if not len(idx): return None
    i = int(idx[0])
    item = {"step": i, "time_s": float(time[i]), "phase": str(phase[i]), "metric": metric}
    if threshold is not None: item["threshold"] = threshold
    if detail is not None: item["value"] = detail(i)
    return item


def validate_archive_shapes(trace, contacts, policy, run):
    """Reject truncated/misaligned arrays before calculating any verdict."""
    n = len(trace["time_s"])
    dofs = len(run.get("joint_names", ()))
    expected_trace = {
        "step": (n,), "time_s": (n,), "phase": (n,), "base_xyz_m": (n, 3),
        "base_quaternion_xyzw": (n, 4), "base_velocity_xyz_m_s": (n, 3),
        "joint_angle_rad": (n, dofs), "joint_drive_target_rad": (n, dofs),
        "joint_projected_torque_nm": (n, dofs), "box_xyz_m": (n, 3),
        "box_quaternion_xyzw": (n, 4), "box_bottom_height_m": (n,),
        "box_velocity_xyz_m_s": (n, 3), "hand_bar_local_y_m": (n, 2),
        "ground_normal_force_xyz_n": (n, 2, 3), "fell": (n,),
        "box_ground_contact": (n,), "hand_bar_contact": (n, 2),
        "unexpected_box_contact": (n,), "unexpected_robot_ground_contact": (n,),
        "filtered_support_n": (n, 2), "blend": (n,),
    }
    for key, shape in expected_trace.items():
        if trace[key].shape != shape:
            raise ValueError(f"trace.{key} shape {trace[key].shape}, expected {shape}")
    for key in ("fell", "box_ground_contact", "hand_bar_contact", "unexpected_box_contact",
                "unexpected_robot_ground_contact"):
        if trace[key].dtype.kind != "b":
            raise ValueError(f"trace.{key} must be boolean")
    m = len(contacts.get("step", ()))
    expected_contacts = {
        "step": (m,), "actor0_path": (m,), "actor1_path": (m,),
        "collider0_path": (m,), "collider1_path": (m,), "kind": (m,),
        "impulse_on_actor0_xyz_ns": (m, 3), "point_xyz_m": (m, 3),
        "normal_on_actor0_xyz": (m, 3), "separation_m": (m,),
    }
    for key, shape in expected_contacts.items():
        if key not in contacts or contacts[key].shape != shape:
            actual = None if key not in contacts else contacts[key].shape
            raise ValueError(f"contacts.{key} shape {actual}, expected {shape}")
        if contacts[key].dtype.kind in "iuf" and not np.isfinite(contacts[key]).all():
            raise ValueError(f"contacts.{key} contains non-finite values")
    if policy:
        for key, values in policy.items():
            if values.dtype.kind in "iuf" and not np.isfinite(values).all():
                raise ValueError(f"policy_trace.{key} contains non-finite values")
        if "time_s" not in policy or policy["time_s"].ndim != 1:
            raise ValueError("policy_trace.time_s must be a vector")
        count = len(policy["time_s"])
        if any(len(values) != count for values in policy.values()):
            raise ValueError("policy_trace arrays have different cycle counts")


def classify(directory, profile="auto", *, expected_mass_kg=0.5):
    directory = Path(directory)
    run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    missing_files = [name for name in ("trace.npz", "contacts.npz", "policy_trace.npz") if not (directory/name).is_file()]
    with np.load(directory / "trace.npz", allow_pickle=False) as z: trace = dict(z)
    with np.load(directory / "contacts.npz", allow_pickle=False) as z: contacts = dict(z)
    with np.load(directory / "policy_trace.npz", allow_pickle=False) as z: policy = dict(z)
    missing_fields = [key for key in REQUIRED if key not in trace]
    if missing_fields:
        raise ValueError("trace missing required fields: " + ", ".join(missing_fields))
    n = len(trace["time_s"]); time = trace["time_s"]; phase = trace["phase"].astype(str)
    dt = float(run["time_step_s"])
    if n == 0 or n != run["samples"] or any(len(trace[k]) != n for k in REQUIRED):
        raise ValueError("trace arrays are empty or length-mismatched")
    validate_archive_shapes(trace, contacts, policy, run)
    if not np.isfinite(time).all() or (n > 1 and not np.allclose(np.diff(time), dt, rtol=0, atol=1e-7)):
        raise ValueError("time_s is non-finite or not sampled at declared time_step_s")
    bad_numeric = [k for k,v in trace.items() if getattr(v,"dtype",None) is not None and v.dtype.kind in "iuf" and not np.isfinite(v).all()]
    if bad_numeric: raise ValueError("non-finite trace arrays: " + ", ".join(bad_numeric))
    if len(np.unique(trace["step"])) != n or not np.array_equal(trace["step"], np.arange(n)):
        raise ValueError("physics steps must be contiguous, zero-based")
    cstep = contacts.get("step", np.empty(0, int))
    if any(len(v) != len(cstep) for v in contacts.values()): raise ValueError("raw contact arrays length-mismatch")
    if len(cstep) and (cstep.min() < 0 or cstep.max() >= n): raise ValueError("raw contact step outside trace")
    if missing_files: raise ValueError("missing archive files: " + ", ".join(missing_files))

    # Independent support transitions sampled at the full PhysX rate. Brief
    # double/no-support gaps are ignored by requiring each unilateral interval
    # to persist for at least 40 ms.
    unilateral=np.where((trace["ground_normal_force_xyz_n"][:,0,2]>=10)&(trace["ground_normal_force_xyz_n"][:,1,2]<10),0,
                        np.where((trace["ground_normal_force_xyz_n"][:,1,2]>=10)&(trace["ground_normal_force_xyz_n"][:,0,2]<10),1,-1))
    episodes=[]
    for side in (0,1):
        edges=np.flatnonzero(np.diff(np.r_[False,unilateral==side,False].astype(int))).reshape(-1,2)
        episodes.extend({"side":"left" if side==0 else "right","start_step":int(a),"end_step":int(b-1),"duration_s":float((b-a)*dt)} for a,b in edges if (b-a)*dt>=.04)
    episodes.sort(key=lambda e:e["start_step"])
    support_sequence=[]
    for episode in episodes:
        if not support_sequence or support_sequence[-1]["side"]!=episode["side"]: support_sequence.append(episode)
    support_switches=max(0,len(support_sequence)-1)

    loaded = run.get("mode") != "unloaded"
    profile = profile.upper()
    if profile == "AUTO":
        distance = float(run.get("nominal_distance_m") or 0)
        profile = "D" if loaded and run.get("mode") == "static" else "F" if loaded and 0.9 <= distance <= 1.1 else "E"
    if profile not in THRESHOLDS: raise ValueError("profile must be auto, D, E, or F")
    # PhysX safety checks use actual feedback and raw per-contact evidence.
    failures = []
    def add(item):
        if item: failures.append(item)
    add(first_bad(trace["fell"].astype(bool), time, phase, "robot_fell", "tilt>45deg or pelvis<0.45m"))
    add(first_bad(trace["unexpected_robot_ground_contact"].astype(bool), time, phase, "unexpected_robot_ground_contact", 0))
    add(first_bad(trace["unexpected_box_contact"].astype(bool), time, phase, "unexpected_box_contact", 0))
    contact_pairs = []
    for key in ("actor0_path", "actor1_path", "collider0_path", "collider1_path", "kind", "impulse_on_actor0_xyz_ns"):
        if key not in contacts: missing_fields.append("contacts."+key)
    if missing_fields:
        raise ValueError("Missing raw contact columns: " + ", ".join(missing_fields))
    if not missing_fields:
        raw_bad = np.zeros(len(cstep), dtype=bool)
        threshold_ns = float(run.get("contact_active_min_impulse_ns", 1e-9))
        impulse = np.linalg.norm(contacts.get("impulse_on_actor0_xyz_ns", np.zeros((len(cstep),3))), axis=1)
        payload = "/World/Payload"
        for j in np.flatnonzero((impulse > threshold_ns) & (contacts["kind"] == "normal")):
            actors = [str(contacts[k][j]) for k in ("actor0_path", "actor1_path")]
            colliders = [str(contacts[k][j]) for k in ("collider0_path", "collider1_path")]
            if "/World/Ground" in actors or "/World/Ground" in colliders:
                nonfoot = next((path for path in actors if path.startswith("/World/Robot/")
                                and not path.endswith("_ankle_roll_link")), None)
                if nonfoot:
                    raw_bad[j] = True
                else:
                    continue
            elif payload not in actors:
                continue
            else:
                side = 0 if actors[0] == payload else 1
                other = " ".join((actors[1 - side], colliders[1 - side]))
                part = colliders[side].rsplit("/", 1)[-1]
                allowed = any(part == f"{s}_bar" and f"{s}_hand" in other
                              and any(x in other for x in ("palm", "index", "middle", "thumb"))
                              for s in ("left", "right"))
                raw_bad[j] = not allowed
            if raw_bad[j]:
                if len(contact_pairs) < 20: contact_pairs.append({"step": int(cstep[j]), "time_s": float(time[cstep[j]]), "actor0": actors[0], "actor1": actors[1], "collider0": colliders[0], "collider1": colliders[1], "impulse_ns": float(impulse[j])})
        if raw_bad.any():
            j = int(np.flatnonzero(raw_bad)[0]); add({"step": int(cstep[j]), "time_s": float(time[cstep[j]]), "phase": str(phase[cstep[j]]), "metric": "unexpected_raw_contact", "pair": contact_pairs[0]})
    safe_carry = np.isin(phase, ("handover", "balance", "walk", "stop", "place_settle")) if loaded else np.zeros(n,bool)
    ground_carry = safe_carry & trace["box_ground_contact"].astype(bool)
    add(first_bad(ground_carry, time, phase, "payload_ground_contact_during_carry", 0))
    slip = trace["hand_bar_local_y_m"]
    contact = trace["hand_bar_contact"].astype(bool)
    slip_delta = np.zeros_like(slip, dtype=float)
    for side in range(slip.shape[1]):
        starts = np.flatnonzero(contact[:,side])
        if len(starts): slip_delta[:,side] = np.abs(slip[:,side] - slip[starts[0],side])
    max_slip = float(np.where(contact, slip_delta, 0.0).max())
    slip_while_touching = np.where(contact, slip_delta, 0.0).max(axis=1)
    slip_bad = slip_while_touching > THRESHOLDS[profile]["slip_m"]
    add(first_bad(slip_bad, time, phase, "hand_bar_slip_m", THRESHOLDS[profile]["slip_m"],
                  lambda i: float(slip_while_touching[i])))
    airborne_mask = loaded & (safe_carry | (phase == "hold"))
    airborne_bad = airborne_mask & ((trace["box_bottom_height_m"] <= 0) | trace["box_ground_contact"].astype(bool))
    add(first_bad(airborne_bad, time, phase, "payload_not_airborne", ">0m and no ground contact"))
    unsupported = airborne_mask & (trace["filtered_support_n"].max(axis=1) < .20)
    for start, end in true_runs(unsupported):
        if (end - start) * dt >= .12:
            add({"step": int(start), "time_s": float(time[start]), "phase": str(phase[start]),
                 "metric": "both_hands_lost_support", "value_s": float((end - start) * dt)})
            break
    geometry_path = directory / "verification_geometry.json"
    geometry = json.loads(geometry_path.read_text(encoding="utf-8")) if geometry_path.is_file() else None
    if geometry and geometry.get("feedback_trace_sha256"):
        trace_hash = hashlib.sha256((directory / "trace.npz").read_bytes()).hexdigest()
        if geometry["feedback_trace_sha256"] != trace_hash:
            add({"metric": "feedback_geometry_trace_hash_mismatch", "expected": geometry["feedback_trace_sha256"],
                 "actual": trace_hash})
    if geometry and (geometry.get("samples") != n or not geometry.get("passed")):
        add({"metric": "physical_feedback_geometry", **(geometry.get("first_failure") or {})})

    task_failures = []
    transport_metrics = {}
    if profile == "F":
        if not loaded: task_failures.append({"metric":"loaded_task_required","time_s":float(time[0])})
        if loaded and not np.isclose(run["mass_kg"], expected_mass_kg, rtol=0, atol=1e-5):
            task_failures.append({"metric": "fixture_mass_kg", "value": run["mass_kg"], "limit": expected_mass_kg})
        if geometry is None:
            task_failures.append({"metric": "physical_feedback_geometry_missing"})
        walking = phase == "walk"
        if not walking.any() or run.get("walk_start_xy_m") is None:
            task_failures.append({"metric":"walk_phase_or_goal_missing","time_s":float(time[-1])})
        else:
            displacement = trace["box_xyz_m"][:, :2] - trace["box_xyz_m"][0, :2]
            error = float(np.linalg.norm(displacement[-1] - [THRESHOLDS["F"]["distance_m"], 0.0]))
            cross_track = np.abs(displacement[:, 1])
            peak_cross = float(cross_track.max())
            minimum_bottom = float(trace["box_bottom_height_m"][walking].min())
            transport_metrics.update(box_final_displacement_xy_m=displacement[-1].tolist(),
                                     box_endpoint_error_m=error, box_peak_cross_track_m=peak_cross,
                                     minimum_box_clearance_while_walking_m=minimum_bottom)
            if error > THRESHOLDS["F"]["endpoint_error_m"]:
                task_failures.append({"step": n - 1, "time_s": float(time[-1]), "phase": str(phase[-1]),
                                      "metric": "payload_endpoint_error_m", "value": error, "limit": .10})
            if peak_cross > THRESHOLDS["F"]["cross_track_m"]:
                violation = int(np.flatnonzero(cross_track > THRESHOLDS["F"]["cross_track_m"])[0])
                task_failures.append({"step": violation, "time_s": float(time[violation]),
                                      "phase": str(phase[violation]), "metric": "payload_cross_track_m",
                                      "value": float(cross_track[violation]), "limit": .15})
            walking_support = [episode["side"] for episode in episodes if phase[episode["start_step"]] == "walk"]
            changes = sum(a != b for a, b in zip(walking_support, walking_support[1:]))
            transport_metrics["walking_support_side_switches"] = changes
            if changes < 2:
                task_failures.append({"metric": "alternating_support_during_walk", "value": changes, "limit": 2})
        final_second = time > time[-1] - 1.0 + 1e-7
        final_support = float((trace["ground_normal_force_xyz_n"][final_second, :, 2].min(axis=1) >= 10).mean())
        transport_metrics["final_double_support_fraction"] = final_support
        if final_support < THRESHOLDS["F"]["final_double_support_fraction"]:
            task_failures.append({"metric": "final_double_support_fraction", "time_s": float(time[-1]),
                                  "value": final_support, "limit": .95})
    if loaded:
        release=np.isin(phase,("open","withdraw"))
        # Begin the measurement only after the last hand contact in the release phase.
        failed_separations = np.flatnonzero(release & contact.any(axis=1))
        last_contact = failed_separations[-1] if len(failed_separations) else -1
        released = release & (np.arange(n) > last_contact) & trace["box_ground_contact"].astype(bool)
        inds=np.flatnonzero(released)
        if not len(inds): task_failures.append({"metric":"released_and_grounded","time_s":float(time[-1])})
        else:
            j = int(inds[0]); end = n - 1
            if time[end]-time[j] < .5-1e-6: task_failures.append({"step":end,"time_s":float(time[end]),"metric":"release_observation_window_s","value":float(time[end]-time[j]),"limit":.5})
            else:
                release_drift = np.linalg.norm(trace["box_xyz_m"][j:end + 1, :2] - trace["box_xyz_m"][j, :2], axis=1)
                drift = float(release_drift.max())
                transport_metrics.update(release_time_s=float(time[j]), release_window_s=float(time[end]-time[j]),
                                         max_post_release_box_drift_m=drift)
                if drift > .005:
                    relative_step = int(np.flatnonzero(release_drift > .005)[0])
                    failed_step = j + relative_step
                    task_failures.append({"step": failed_step, "time_s": float(time[failed_step]),
                                          "phase": str(phase[failed_step]), "metric": "release_drift_m",
                                          "value": float(release_drift[relative_step]), "limit": .005})
    if profile == "E":
        transfer = phase == "handover"
        balance = phase == "balance"
        if transfer.any():
            joint_indices = [run["joint_names"].index(name) for name in run["action_names"]]
            target_steps = np.abs(np.diff(trace["joint_drive_target_rad"][:, joint_indices], axis=0, prepend=
                                          trace["joint_drive_target_rad"][:1, joint_indices]))
            transport_metrics["handover_peak_leg_waist_target_step_rad"] = float(target_steps[transfer].max())
        if balance.any():
            transport_metrics["wbc_balance_duration_s"] = float(balance.sum() * dt)
            transport_metrics["wbc_balance_double_support_fraction"] = float(
                (trace["ground_normal_force_xyz_n"][balance, :, 2].min(axis=1) >= 10).mean())
            if loaded:
                supported_balance = balance & (trace["box_bottom_height_m"] >= .030) & (
                    trace["filtered_support_n"].min(axis=1) >= .20) & ~trace["box_ground_contact"].astype(bool)
                balance_pitch = Rotation.from_quat(trace["box_quaternion_xyzw"][balance]).as_euler("xyz", degrees=True)[:, 1]
                transport_metrics.update(wbc_balance_min_box_bottom_m=float(trace["box_bottom_height_m"][balance].min()),
                                         wbc_balance_supported_30mm_s=float(longest_true(supported_balance, dt)),
                                         wbc_balance_abs_pitch_deg=float(np.abs(balance_pitch).max()))
        if loaded and not transfer.any(): task_failures.append({"metric":"handover_phase_missing","time_s":float(time[-1])})
        if loaded and ("blend" not in trace or float(np.max(trace["blend"][transfer])) < THRESHOLDS["E"]["handover_blend"]):
            task_failures.append({"metric":"handover_blend_incomplete","time_s":float(time[transfer][-1]) if transfer.any() else float(time[-1]),"limit":1.0})
        if loaded and float(run.get("nominal_distance_m") or 0) > 0:
            wi=np.flatnonzero(phase=="walk")
            walk_sides=[]
            for episode in episodes:
                if len(wi) and phase[episode["start_step"]]=="walk" and (not walk_sides or walk_sides[-1]!=episode["side"]): walk_sides.append(episode["side"])
            switches=max(0,len(walk_sides)-1)
            if switches<1: task_failures.append({"metric":"measured_support_foot_switches","value":switches,"limit":1,"time_s":float(time[wi[0]]) if len(wi) else float(time[-1])})
        elif loaded and not np.isin(phase,("lower","open","withdraw")).any():
            task_failures.append({"metric":"loaded_lowering_release_phases_missing","time_s":float(time[-1])})
    # Task-level minimum: stable, supported specimen at >=30 mm for >=2s (loaded); unloaded E1 is standing.
    if loaded:
        hold = np.isin(phase,("hold","balance")) & (trace["box_bottom_height_m"]>=.030) & ~trace["box_ground_contact"].astype(bool) & (trace["filtered_support_n"].min(axis=1)>=.20)
        longest=0.0; best=None
        edges=np.flatnonzero(np.diff(np.r_[False,hold,False].astype(int)))
        for a,b in edges.reshape(-1,2):
            duration=float(time[b-1]-time[a]+dt)
            if duration>longest: longest=duration; best=(int(a),int(b-1))
        if longest<2.0: task_failures.append({"metric":"supported_airborne_hold_s","value":longest,"limit":2.0,"step":None if best is None else best[0],"time_s":None if best is None else float(time[best[0]])})
    safety=not failures
    if run.get("termination_reason") != "completed":
        task_failures.append({"step": n-1, "time_s": float(time[-1]), "phase": str(phase[-1]),
                              "metric": "run_termination", "value": run.get("termination_reason"),
                              "limit": "completed"})
    task_pass=safety and not task_failures and run.get("termination_reason")=="completed"
    # Precision in the original proposed sense is measured only for an in-place lift/hold.
    hold=phase=="hold"
    pitch=float(np.max(np.abs(Rotation.from_quat(trace["box_quaternion_xyzw"][hold]).as_euler("xyz",degrees=True)[:,1]))) if hold.any() else None
    precise_hold = hold & ~trace["box_ground_contact"].astype(bool) & (trace["box_bottom_height_m"] >= .045) & (trace["box_bottom_height_m"] <= .055)
    precise_hold_s = float(longest_true(precise_hold, dt))
    precision = task_pass and pitch is not None and pitch <= 2.0 and max_slip <= .001 and precise_hold_s >= 2.0
    events=run.get("phase_transitions",[])
    handover=phase=="handover"
    policy_ok=bool(policy) and all(np.isfinite(v).all() for v in policy.values() if getattr(v,"dtype",None) is not None and v.dtype.kind in "iuf")
    policy_alignment={"checked":False,"passed":False,"reason":"missing policy fields or joint mapping"}
    action_names=run.get("action_names",[]); joint_names=run.get("joint_names",[])
    if action_names and joint_names and all(k in policy for k in ("time_s","blend","applied_rad")) and "joint_drive_target_rad" in trace:
        missing_actions=[name for name in action_names if name not in joint_names]
        if not missing_actions and policy["applied_rad"].shape[1]==len(action_names):
            cols=[joint_names.index(name) for name in action_names]; blend_errors=[]; target_errors=[]
            for i,ts in enumerate(policy["time_s"]):
                row=int(round(float(ts)/dt))
                if 0<=row<n:
                    blend_errors.append(abs(float(policy["blend"][i])-float(trace["blend"][row])))
                    target_errors.append(float(np.max(np.abs(policy["applied_rad"][i]-trace["joint_drive_target_rad"][row,cols]))))
            policy_alignment={"checked":True,"passed":len(blend_errors)==len(policy["time_s"]) and bool(blend_errors) and max(blend_errors,default=float("inf"))<=1e-6 and max(target_errors,default=float("inf"))<=1e-5,"matched_cycles":len(blend_errors),"policy_cycles":len(policy["time_s"]),"blend_max_abs_error":max(blend_errors,default=None),"applied_target_max_abs_error_rad":max(target_errors,default=None),"action_joint_names":action_names}
        else: policy_alignment={"checked":True,"passed":False,"reason":"action names do not align with saved joint arrays","missing_action_names":missing_actions}
    policy_evidence={"archive_present":bool(policy),"finite":policy_ok,"sha256":run.get("policy_weight_sha256"),"handover_phase_samples":int(handover.sum()),"max_blend_during_handover":float(trace["blend"][handover].max()) if handover.any() else None,"joint_map_and_alpha_application":policy_alignment,"physics_step_unilateral_support_episodes_40ms_min":episodes,"measured_support_side_switches":support_switches,"events":events}
    if loaded and not policy_alignment["passed"]:
        task_failures.append({"metric":"policy_joint_map_or_alpha_application_unverified","time_s":float(time[0]),"reason":policy_alignment.get("reason","sample alignment failed")})
        task_pass=False
        precision=False
    failures.sort(key=lambda x: float("inf") if x.get("time_s") is None else x["time_s"])
    task_failures.sort(key=lambda x: float("inf") if x.get("time_s") is None else x["time_s"])
    hold_mask=phase=="hold"
    out={"schema":"attempt06-loaded-acceptance-v1","profile":profile,"loaded":loaded,"safety_passed":bool(safety),"task_passed":bool(task_pass),"precision_passed":bool(precision),"termination_reason":run.get("termination_reason"),"phase_transitions":events,"first_failure":(failures+task_failures)[0] if failures or task_failures else None,"safety_failures":failures,"task_failures":task_failures,"integrity":{"samples":n,"step_increment":dt,"contacts_rows":int(len(cstep)),"missing_files":missing_files,"missing_fields":missing_fields,"trace_sha256":hashlib.sha256((directory/"trace.npz").read_bytes()).hexdigest(),"contacts_sha256":hashlib.sha256((directory/"contacts.npz").read_bytes()).hexdigest()},"metrics":{"max_hand_bar_slip_m":max_slip,"longest_supported_airborne_hold_s":longest if loaded else None,"hold_bottom_height_range_m":None if not hold_mask.any() else [float(trace["box_bottom_height_m"][hold_mask].min()),float(trace["box_bottom_height_m"][hold_mask].max())],"grounded_hold_samples":int(trace["box_ground_contact"][hold_mask].sum()),"hand_contact_hold_fraction":None if not hold_mask.any() else float(contact[hold_mask].mean()),"box_displacement_during_walk_m":None if not loaded or not (phase=="walk").any() else float(np.linalg.norm(trace["box_xyz_m"][np.flatnonzero(phase=="walk")[-1],:2]-trace["box_xyz_m"][np.flatnonzero(phase=="walk")[0],:2])),"hold_pitch_definition":"absolute Y angle from SciPy xyz Euler decomposition of box_quaternion_xyzw, hold phase only","hold_peak_abs_pitch_deg":pitch},"handover_and_policy_evidence":policy_evidence,"frozen_thresholds":THRESHOLDS}
    out["metrics"].update(transport_metrics, longest_precise_height_hold_s=precise_hold_s,
                          longest_bilateral_support_loss_s=float(longest_true(unsupported, dt)))
    out["integrity"]["feedback_geometry_checked"] = geometry is not None
    precision_checks = {"hold_height": (precise_hold_s, 2.0, precise_hold_s < 2.0),
                        "hold_pitch": (pitch, 2.0, pitch is not None and pitch > 2.0),
                        "hand_slip": (max_slip, .001, max_slip > .001)}
    out["precision_failures"] = [{"metric": key, "value": value, "limit": limit}
                                 for key, (value, limit, failed) in precision_checks.items() if loaded and failed]
    out["first_failure"] = min(failures + task_failures, default=None,
                               key=lambda item: item.get("time_s") if item.get("time_s") is not None else float("inf"))
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("trial",type=Path); parser.add_argument("--profile",choices=("auto","D","E","F"),default="auto"); args=parser.parse_args()
    try: result=classify(args.trial,args.profile)
    except (OSError,ValueError,KeyError) as exc: parser.exit(2,f"Invalid Attempt 06 loaded archive: {exc}\n")
    out=args.trial/"acceptance_loaded.json"; out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(f"{args.trial}: safety={result['safety_passed']} task={result['task_passed']} precision={result['precision_passed']} -> {out.name}")
    if result["first_failure"]: print(json.dumps(result["first_failure"],ensure_ascii=False))

if __name__=="__main__": main()
