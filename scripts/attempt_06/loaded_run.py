"""Float-base PhysX experiments with the frozen WBC and a real 0.5 kg fixture."""

import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from navigation import Navigator
from policies import load_policy
from task_fsm import Task
from upper_body import ArmIK, BoxGrip, ReleaseClearance, inverse, transform

SCRIPTS = Path(__file__).resolve().parents[1]
ROOT = SCRIPTS.parent
sys.path.extend(str(SCRIPTS / folder) for folder in ("attempt_04", "attempt_05", "attempt_01"))
from carry import body_corners, control_schedule, prepare_stage
from carry_contacts import ContactRecorder, PAYLOAD
from physics_smoke import experience_name, manual_simulation, simulation_app
from standing import GROUND, PELVIS, ROBOT, SIDES

TARGET = ROOT / "data/attempt_05/new_wrap_target.json"
POLICY_HZ = 50
MASS_KG = 0.5
ALLOWED = ("palm", "index", "middle", "thumb")


def smooth(value):
    amount = float(np.clip(value, 0, 1))
    return amount * amount * (3 - 2 * amount)


def arrays(samples):
    result = {key: np.asarray([row[key] for row in samples]) for key in samples[0]} if samples else {}
    if any(not np.isfinite(value).all() for value in result.values() if value.dtype.kind == "f"):
        raise ValueError("Non-finite command or feedback")
    return result


def collect(stage, target, parts, planned_names, schedule, policy, args, *, record_fixture=False):
    import omni.physics.tensors as tensors
    from pxr import Usd, UsdPhysics
    from g1_pose import ARM, Joint

    loaded = bool(parts)
    staged_release = args.mode == "wbc" and args.release_clearance > 0 and not args.quick_release
    task = Task(args.mode, args.hold_s, args.transfer_s, args.distance, loaded, staged_release,
                floor_release=args.unload_on_floor, settle_placement=args.settle_placement,
                finish_after_retreat=args.release_retreat > 0, stop_hold_s=args.stop_hold_s)
    dt = 1 / args.physics_hz
    upper_period = 1 / args.control_hz
    upper_stride = args.physics_hz // args.control_hz
    policy_stride = args.physics_hz // POLICY_HZ
    rows, policy_rows = [], []
    corners = body_corners(parts) if loaded else np.zeros((1, 3))
    bars = np.array([next(p["center_xyz_m"] for p in parts if p["name"] == f"{side}_bar")
                     for side in SIDES]) if loaded else np.zeros((2, 3))
    guard = target["thumb_guard"]
    recorder = ContactRecorder(dt, parts, ALLOWED, ("xyz".index(guard["axis"]), int(guard["sign"])))
    joints = {prim.GetName(): Joint.from_prim(prim) for prim in Usd.PrimRange(stage.GetPrimAtPath(ROBOT))
              if prim.IsA(UsdPhysics.RevoluteJoint)}
    arm_names = [[f"{side}_{part}_joint" for part in ARM] for side in SIDES]
    solvers = [ArmIK([joints[name] for name in names]) for names in arm_names]
    release_guard = ReleaseClearance(parts, SIDES) if args.release_geometry_margin and loaded else None
    with manual_simulation(stage) as (simulation, stage_id):
        simulation.simulate(dt, 0.0)
        simulation.fetch_results()
        view = tensors.create_simulation_view("numpy", stage_id)
        robot = view.create_articulation_view(PELVIS)
        if robot.count != 1 or robot.shared_metatype.fixed_base:
            raise RuntimeError("Expected one free-floating G1")
        robot_index = np.array([0], dtype=np.int32)
        names = tuple(robot.shared_metatype.dof_names)
        order = [planned_names.index(name) for name in names]
        reference = schedule["joint_requested_target_rad"][:, order]
        release_sequence = {}
        if args.release_reference is not None:
            with np.load(args.release_reference, allow_pickle=False) as baseline:
                command_names = baseline["joint_name"].tolist()
                command_order = [command_names.index(name) for name in names]
                baseline_dt = float(np.diff(baseline["time_s"][:2])[0])
                commands = baseline["joint_drive_target_rad"][:, command_order]
                seed = commands[baseline["phase"] == "open"][0]
                for label in ("open", "withdraw"):
                    segment = commands[baseline["phase"] == label]
                    if not len(segment):
                        raise ValueError(f"Release reference has no {label} phase")
                    release_sequence[label] = segment - seed
        reference_hz = round(1 / (schedule["command_time_s"][1] - schedule["command_time_s"][0]))

        def ref(seconds):
            return reference[min(len(reference) - 1, round(seconds * reference_hz))]

        arm_indices = [np.array([names.index(name) for name in arm]) for arm in arm_names]
        finger_indices = [np.array([i for i, name in enumerate(names) if name.startswith(f"{side}_hand_")])
                          for side in SIDES]
        index_fingers = [np.array([i for i, name in enumerate(names) if name.startswith(f"{side}_hand_index_")])
                         for side in SIDES]
        upper_indices = np.concatenate((*arm_indices, *finger_indices))
        paths = list(robot.link_paths[0])
        foot_paths = [f"{ROBOT}/{side}_ankle_roll_link" for side in SIDES]
        foot_links = [paths.index(path) for path in foot_paths]
        feet = [view.create_rigid_contact_view(path, [GROUND]) for path in foot_paths]
        wrists = [paths.index(f"{ROBOT}/{side}_wrist_yaw_link") for side in SIDES]
        torso = paths.index(f"{ROBOT}/torso_link")
        payload = view.create_rigid_body_view(PAYLOAD) if loaded else None
        if loaded and payload.count != 1:
            raise RuntimeError("Expected one real dynamic specimen")
        actual_mass = float(payload.get_masses()[0, 0]) if loaded else None
        fixture_feedback = {}
        if loaded and record_fixture:
            fixture_feedback = {
                "payload_com_pose_local": payload.get_coms()[0].tolist(),
                "payload_inertia_tensor_local_kg_m2": payload.get_inertias()[0].reshape(3, 3).tolist(),
            }
        observe = [names.index(name) for name in policy.joint_names]
        action = [names.index(name) for name in policy.action_names]
        waist_pitch = names.index("waist_pitch_joint")
        ankle_pitch = [names.index(f"{side}_ankle_pitch_joint") for side in SIDES]
        old_kp, old_kd = robot.get_dof_stiffnesses()[0].copy(), robot.get_dof_dampings()[0].copy()
        kp, kd = old_kp.copy(), old_kd.copy()
        effort = robot.get_dof_max_forces()[0].copy()
        lower, upper = robot.get_dof_limits()[0].T.copy()
        driven = np.clip(reference[0], lower, upper).astype(np.float32)
        posture = ref(5.90).copy() if loaded else reference[0].copy()
        upper_target = driven.copy()
        frame = grip = navigator = None
        retreat_navigation = None
        retreat_uncontacted_since = None
        release_balance_reference = None
        release_ankle_trim = 0.0
        command = np.zeros(3, dtype=np.float32)
        alpha = 0.0
        placement_weight = 0.0
        placement_pose = None
        filtered_support = np.zeros(2)
        ik_error = np.zeros((2, 2))
        wrist_target = np.zeros((2, 3))
        lower_height = 0.05
        lowering_started = False
        lower_wrist_world = None
        release_wrist_world = None
        release_wrist_local = None
        release_fingers = None
        release_seed = None
        release_offsets = np.zeros(2)
        release_clear_since = None
        release_guard_armed = None
        advance_limit = getattr(args, "release_wrist_advance_limit_m", None)
        release_start_wrist_x = None
        advance_backoff = np.zeros(2)
        withdrawal_start = None
        unload_at = None
        unload_wrist_world = None
        goal = None
        box_goal = None
        walking_start = None
        min_duration = round(args.duration * args.physics_hz)
        policy.reset()
        for step in range(min_duration):
            time_s = step * dt
            phase = task.phase
            age = max(0.0, time_s - task.since)
            if step:
                last = rows[-1]
                if args.release_retreat and phase in {"open", "withdraw"} and retreat_navigation is None:
                    hands_clear = not last["hand_bar_contact"].any() and last["box_ground_normal_force_xyz_n"][2] >= 2.0
                    if hands_clear:
                        if retreat_uncontacted_since is None:
                            retreat_uncontacted_since = time_s
                        if time_s - retreat_uncontacted_since >= 0.04:
                            pelvis_xy = last["base_xyz_m"][:2]
                            yaw = Rotation.from_quat(last["base_quaternion_xyzw"]).as_euler("xyz")[2]
                            retreat_navigation = Navigator(pelvis_xy, pelvis_xy - [args.release_retreat, 0.0], yaw,
                                                           translation_speed_mps=.13)
                    else:
                        retreat_uncontacted_since = None
                if phase == "walk" and navigator is None:
                    walking_start = last["base_xyz_m"][:2].copy()
                    box_goal = rows[0]["box_xyz_m"][:2] + [args.distance, 0.0]
                    goal = box_goal - (last["box_xyz_m"][:2] - walking_start)
                    goal[0] -= args.placement_offset_x
                    navigator = Navigator(walking_start, goal, 0.0, translation_speed_mps=args.walk_speed)
                if not step % policy_stride:
                    active_navigation = navigator if phase == "walk" else retreat_navigation
                    if active_navigation is not None and not active_navigation.finished:
                        yaw = Rotation.from_quat(last["base_quaternion_xyzw"]).as_euler("xyz")[2]
                        command = active_navigation.update(last["base_xyz_m"][:2], yaw, last["base_velocity_xyz_m_s"][:2],
                                                           last["base_angular_velocity_xyz_rad_s"][2]).astype(np.float32)
                    else:
                        command = np.zeros(3, dtype=np.float32)
                    # Keep the recurrent observation history warm before the gates enable WBC actuation.
                    orient = Rotation.from_quat(last["base_quaternion_xyzw"])
                    q = last["joint_angle_rad"][observe]
                    dq = last["joint_velocity_rad_s"][observe]
                    omega = orient.inv().apply(last["base_angular_velocity_xyz_rad_s"])
                    frame = policy.step(q, dq, last["base_quaternion_xyzw"], omega, command, time_s)
                requested = posture.copy()
                if loaded and phase in {"approach", "lift"}:
                    requested = ref(min(time_s, 5.10) if phase == "approach" else min(5.90, 5.10 + age)).copy()
                if phase == "hold" and args.waist_test_deg:
                    envelope = smooth(age / 0.50) * smooth((args.hold_s - age) / 0.50)
                    requested[waist_pitch] += envelope * math.radians(args.waist_test_deg) * np.sin(2 * np.pi * age / 2)
                transfer = phase in {"handover", "balance", "walk", "stop"} or (
                    phase in {"place_settle", "lower", "open", "withdraw"} and args.mode == "wbc")
                previous_alpha = alpha
                alpha = smooth(age / args.transfer_s) if phase == "handover" and not args.direct_handover else float(transfer)
                if transfer and frame is not None:
                    new_kp = policy.kp[:len(action)]
                    kp[action] = old_kp[action] + alpha * (new_kp - old_kp[action])
                    kd[action] = old_kd[action] + alpha * (policy.kd[:len(action)] - old_kd[action])
                    if args.torque_blend:
                        requested[action] = ((1 - alpha) * old_kp[action] * requested[action]
                                             + alpha * new_kp * frame.target) / kp[action]
                    else:
                        requested[action] += alpha * (frame.target - requested[action])
                previous_placement_weight = placement_weight
                placement_phase = (phase in {"open", "withdraw"}
                                   or (phase in {"place_settle", "lower"} and not args.hold_legs_after_landing))
                if args.placement_hold and args.mode == "wbc" and placement_phase:
                    if placement_pose is None:
                        placement_time = time_s
                        placement_pose = last["joint_angle_rad"][action].copy()
                        placement_velocity = last["joint_velocity_rad_s"][action].copy()
                        placement_torque = kp[action] * (driven[action] - placement_pose) - kd[action] * placement_velocity
                        placement_torque = np.clip(placement_torque, -effort[action], effort[action])
                    # Hold the already settled foot and waist configuration through release.
                    # Match the entry drive torque while raising the holding impedance.
                    placement_weight = smooth((time_s - placement_time) / 0.45)
                    kp[action] += placement_weight * (old_kp[action] - kp[action])
                    kd[action] += placement_weight * (old_kd[action] - kd[action])
                    requested[action] = placement_pose + (placement_torque + kd[action] * placement_velocity) / kp[action]
                if args.release_balance_gain and phase in {"open", "withdraw"}:
                    orientation = Rotation.from_quat(last["base_quaternion_xyzw"])
                    pitch = orientation.as_euler("xyz")[1]
                    pelvis_x = last["base_xyz_m"][0]
                    if release_balance_reference is None:
                        release_balance_reference = (pelvis_x, pitch, time_s)
                    x0, pitch0, started = release_balance_reference
                    correction = (2.8 * (pelvis_x - x0) + 0.55 * last["base_velocity_xyz_m_s"][0]
                                  + 0.30 * (pitch - pitch0) + 0.035 * last["base_angular_velocity_xyz_rad_s"][1])
                    release_ankle_trim = float(np.clip(args.release_balance_gain * correction, -0.24, 0.24)
                                              * smooth((time_s - started) / 0.12))
                    supported = last["ground_normal_force_xyz_n"][:, 2] >= 10.0
                    requested[ankle_pitch] += supported * release_ankle_trim
                if not step % upper_stride:
                    if loaded and phase not in {"approach", "lift"}:
                        if grip is None:
                            grip = BoxGrip(solvers, arm_indices, finger_indices, driven, last["torso_pose_xyzw"],
                                           last["box_pose_xyzw"], last["base_xyz_m"], last["box_bottom_height_m"],
                                           last["hand_bar_local_y_m"], upper_period)
                            grip_started = time_s
                        if phase in {"open", "withdraw"} and release_sequence:
                            if release_seed is None:
                                release_seed = upper_target.copy()
                            segment = release_sequence[phase]
                            index = min(len(segment) - 1, round(age / baseline_dt))
                            upper_target[upper_indices] = release_seed[upper_indices] + segment[index, upper_indices]
                            recovery = smooth((age - 0.45) / 0.55) if phase == "withdraw" else 0.0
                            for fingers, fraction in zip(index_fingers, args.release_index_fractions, strict=True):
                                extension = fraction + (1 - fraction) * recovery
                                upper_target[fingers] = release_seed[fingers] + segment[index, fingers] * extension
                            if any(args.release_wrist_retreat) or release_guard is not None or advance_limit is not None:
                                torso_world = transform(last["torso_pose_xyzw"])
                                box_world = transform(last["box_pose_xyzw"])
                                box_from_world = inverse(box_world)
                                torso_in_box = box_from_world @ torso_world
                                local_retreat = torso_in_box[:3, :3].T[:, 0]
                                if advance_limit is not None and release_start_wrist_x is None:
                                    release_start_wrist_x = (last["wrist_xyz_m"] @ box_from_world[0, :3]
                                                             + box_from_world[0, 3])
                                clearance_blend = smooth(age / .18) if phase == "open" else 1 - smooth(age / .65)
                                if release_guard is not None and phase == "open" and release_guard_armed is None:
                                    clear = not last["hand_bar_contact"].any() and last["box_ground_normal_force_xyz_n"][2] >= 2.0
                                    if clear:
                                        release_clear_since = time_s if release_clear_since is None else release_clear_since
                                        if time_s - release_clear_since >= .025:
                                            release_guard_armed = time_s
                                    else:
                                        release_clear_since = None
                                if release_guard_armed is not None and phase == "open":
                                    future_index = min(len(segment) - 1, round((age + .045) / baseline_dt))
                                    predicted = release_seed + segment[future_index]
                                    for fingers, fraction in zip(index_fingers, args.release_index_fractions, strict=True):
                                        predicted[fingers] = release_seed[fingers] + segment[future_index, fingers] * fraction
                                    angles = dict(zip(names, predicted, strict=True))
                                    for side, (solver, arm, clearance) in enumerate(
                                        zip(solvers, arm_indices, args.release_wrist_retreat, strict=True)
                                    ):
                                        wrist = torso_in_box @ solver.fk(predicted[arm])[0]
                                        current_clearance = clearance * clearance_blend
                                        offset = max(current_clearance, release_offsets[side])
                                        requested_offset = release_guard.retreat(side, angles, wrist,
                                                                                 args.release_geometry_margin, offset)
                                        release_offsets[side] = min(requested_offset, offset + 0.15 * upper_period)
                                for side, (solver, arm, clearance) in enumerate(
                                    zip(solvers, arm_indices, args.release_wrist_retreat, strict=True)
                                ):
                                    offset = clearance_blend * clearance
                                    if release_guard_armed is not None:
                                        offset = release_offsets[side] * (clearance_blend if phase == "withdraw" else 1.0)
                                    if offset or advance_limit is not None:
                                        neutral = upper_target[arm].copy()
                                        destination = solver.fk(neutral)[0]
                                        if advance_limit is not None:
                                            wrist_x = torso_in_box[0] @ destination[:, 3] - offset
                                            excess = wrist_x - release_start_wrist_x[side] - advance_limit
                                            desired = np.clip(excess, 0.0, 0.012) if phase == "open" else 0.0
                                            step_limit = 0.15 * upper_period
                                            advance_backoff[side] += np.clip(desired - advance_backoff[side],
                                                                              -step_limit, step_limit)
                                            offset += advance_backoff[side]
                                        destination[:3, 3] -= offset * local_retreat
                                        if offset:
                                            upper_target[arm], pos, angle = solver.solve(destination, driven[arm], neutral, upper_period)
                                            ik_error[side] = (pos, angle)
                                            wrist_target[side] = (torso_world @ destination)[:3, 3]
                        elif phase in {"open", "withdraw"}:
                            finger_rate = 2.5 if args.quick_release else 1.0
                            finger_time = min(11.05, 10.30 + finger_rate * age) if phase == "open" else 11.05
                            if release_fingers is None:
                                release_fingers = upper_target.copy()
                            for side_fingers in finger_indices:
                                opening = smooth(age / 0.28) if phase == "open" and unload_at is not None else 1.0
                                upper_target[side_fingers] = ((1 - opening) * release_fingers[side_fingers]
                                                              + opening * ref(finger_time)[side_fingers])
                            if phase == "open":
                                torso_world = transform(last["torso_pose_xyzw"])
                                payload_world = transform(last["box_pose_xyzw"])
                                if release_wrist_world is None:
                                    release_wrist_world = [torso_world @ solver.fk(upper_target[arm])[0]
                                                           for solver, arm in zip(solvers, arm_indices, strict=True)]
                                    release_wrist_local = [inverse(payload_world) @ wrist for wrist in release_wrist_world]
                                for side, (solver, arm) in enumerate(zip(solvers, arm_indices, strict=True)):
                                    if args.quick_release:
                                        # Clear the fingers before moving the whole arm near the grounded fixture.
                                        target_local = release_wrist_local[side].copy()
                                        retreat = smooth((age - 0.24) / 0.48)
                                        target_local[0, 3] -= 0.018 * retreat
                                        target_local[2, 3] -= 0.004 * retreat
                                        wrist_goal = release_wrist_world[side].copy()
                                        wrist_goal[:3, 3] = (payload_world @ target_local)[:3, 3]
                                    elif staged_release:
                                        # Keep the wrist behind the same handle as the fingers uncurl.
                                        # Measured box motion should never advance the fingertips toward its straps.
                                        target_local = release_wrist_local[side].copy()
                                        target_local[0, 3] -= args.release_clearance * smooth((age - 0.72) / 0.55)
                                        target_local[2, 3] -= 0.020 * smooth(age / 0.70)
                                        wrist_goal = payload_world @ target_local
                                    else:
                                        start = solver.fk(ref(10.30)[arm])[0]
                                        moved = solver.fk(ref(finger_time)[arm])[0]
                                        wrist_goal = release_wrist_world[side] @ inverse(start) @ moved
                                    if args.release_forward_limit:
                                        local_goal = inverse(payload_world) @ wrist_goal
                                        local_goal[0, 3] = min(local_goal[0, 3], -args.release_forward_limit)
                                        wrist_goal[:3, 3] = (payload_world @ local_goal)[:3, 3]
                                    destination = inverse(torso_world) @ wrist_goal
                                    upper_target[arm], pos, angle = solver.solve(destination, upper_target[arm],
                                                                                 ref(finger_time)[arm], upper_period)
                                    ik_error[side] = (pos, angle)
                                    wrist_target[side] = (torso_world @ destination)[:3, 3]
                            else:
                                if withdrawal_start is None:
                                    withdrawal_start = upper_target.copy()
                                # Stop at the clear-arm waypoint after leaving the grip,
                                # while the shoulders are still away from stock overlap.
                                waypoint = min(12.65, 11.55 + age)
                                progress = smooth(age / 1.10)
                                for arm in arm_indices:
                                    upper_target[arm] = ref(waypoint)[arm] + (
                                        1 - progress) * (withdrawal_start[arm] - ref(11.55)[arm])
                        elif phase == "place_settle":
                            pass  # Keep the attained grip configuration during pendulum settling.
                        elif phase == "lower" and args.unload_on_floor and (unload_at is not None or (
                            last["box_ground_normal_force_xyz_n"][2] >= 0.60 * actual_mass * 9.81
                            and last["box_bottom_height_m"] <= 0.002
                        )):
                            torso_world = transform(last["torso_pose_xyzw"])
                            world_to_torso = inverse(torso_world)
                            if unload_at is None:
                                unload_at = time_s
                                unload_target = upper_target.copy()
                                unload_wrist_world = [torso_world @ solver.fk(upper_target[arm])[0]
                                                      for solver, arm in zip(solvers, arm_indices, strict=True)]
                            unloading = smooth((time_s - unload_at) / 0.45)
                            for side, (solver, arm, fingers) in enumerate(zip(solvers, arm_indices, finger_indices, strict=True)):
                                wrist_goal = unload_wrist_world[side].copy()
                                wrist_goal[2, 3] -= 0.012 * unloading
                                upper_target[arm], pos, angle = solver.solve(world_to_torso @ wrist_goal, upper_target[arm],
                                                                             unload_target[arm], upper_period)
                                upper_target[fingers] = unload_target[fingers] * (1 - 0.10 * unloading)
                                ik_error[side] = (pos, angle)
                                wrist_target[side] = wrist_goal[:3, 3]
                        elif phase == "lower" and args.vertical_placement:
                            torso_world = transform(last["torso_pose_xyzw"])
                            world_to_torso = inverse(torso_world)
                            if lower_wrist_world is None:
                                lower_height = last["box_bottom_height_m"]
                                lower_wrist_world = [torso_world @ solver.fk(upper_target[arm])[0]
                                                     for solver, arm in zip(solvers, arm_indices, strict=True)]
                            descent = (lower_height + 0.004) * smooth(age / 3.0)
                            for side, (solver, arm) in enumerate(zip(solvers, arm_indices, strict=True)):
                                wrist_goal = lower_wrist_world[side].copy()
                                wrist_goal[2, 3] -= descent
                                upper_target[arm], pos, angle = solver.solve(world_to_torso @ wrist_goal, upper_target[arm],
                                                                             grip.reference[arm], upper_period)
                                ik_error[side] = (pos, angle)
                                wrist_target[side] = wrist_goal[:3, 3]
                        elif args.fixed_upper:
                            upper_target = ref(min(10.3, 9.0 + age) if phase == "lower" else 5.90).copy()
                        else:
                            if phase == "lower" and not lowering_started:
                                lower_height = last["box_bottom_height_m"]
                                lowering_started = True
                            grip_blend = smooth((time_s - grip_started) / 0.8)
                            hold_target = args.lift_height + alpha * (args.carry_height - args.lift_height)
                            height = grip.bottom_at_hold + (hold_target - grip.bottom_at_hold) * grip_blend
                            if phase == "lower":
                                floor_target = -0.002 if args.placement_hold and placement_phase else -0.010
                                lower_duration = 3.3 if args.placement_hold and placement_phase else 2.3
                                height = lower_height + (floor_target - lower_height) * smooth(age / lower_duration)
                            upper_target, ik_error, wrist_target = grip.update(
                                upper_target, last["torso_pose_xyzw"], last["box_pose_xyzw"], last["base_xyz_m"],
                                last["box_bottom_height_m"], last["hand_bar_local_y_m"], filtered_support, height,
                                travel=transfer, lowering=phase == "lower", blend=grip_blend, level=args.level,
                                hand_feedback=args.hand_feedback,
                            )
                    else:
                        upper_target = requested.copy()
                requested[upper_indices] = upper_target[upper_indices]
                limited = np.clip(requested, lower, upper)
                if transfer and not (args.direct_handover and not previous_alpha):
                    limited[action] = np.clip(limited[action], driven[action] - 6 * dt, driven[action] + 6 * dt)
                driven = limited.astype(np.float32)
                if alpha != previous_alpha or placement_weight != previous_placement_weight:
                    robot.set_dof_stiffnesses(kp[None], robot_index)
                    robot.set_dof_dampings(kd[None], robot_index)
                robot.set_dof_position_targets(driven[None], robot_index)
                if not step % policy_stride:
                    policy_rows.append(dict(time_s=time_s, mode=frame.mode, command=command.copy(),
                                            observation=frame.observation.copy(), raw_action=frame.raw_action.copy(),
                                            target_rad=frame.target.copy(), blend=alpha, applied_rad=driven[action].copy()))
                simulation.simulate(dt, time_s)
                simulation.fetch_results()
            else:
                requested = driven.copy()

            base = robot.get_root_transforms()[0].copy()
            velocity = robot.get_root_velocities()[0].copy()
            links = robot.get_link_transforms()[0].copy()
            q = robot.get_dof_positions()[0].copy()
            dq = robot.get_dof_velocities()[0].copy()
            torque = robot.get_dof_projected_joint_forces()[0].copy()
            applied = robot.get_dof_position_targets()[0].copy()
            np.testing.assert_allclose(applied, driven, atol=1e-6, rtol=0.0)
            foot_force = np.stack([foot.get_normal_contact_force_matrix(dt)[0, 0] for foot in feet])
            box = payload.get_transforms()[0].copy() if loaded else np.array([0, 0, 0, 0, 0, 0, 1.0])
            box_velocity = payload.get_velocities()[0].copy() if loaded else np.zeros(6)
            box_rotation = Rotation.from_quat(box[3:])
            hand_local = box_rotation.inv().apply(links[wrists, :3] - box[:3]) - bars
            bottom = float((box_rotation.apply(corners) + box[:3])[:, 2].min())
            contact = recorder.read(simulation, step, box[:3], box_rotation.inv(), foot_force)
            support = contact["finger_support_force_z_n"].sum(axis=1)
            filtered_support += (1 - math.exp(-dt / 0.14)) * (support - filtered_support)
            tilt = Rotation.from_quat(base[3:]).as_matrix()[2, 2]
            fell = bool(tilt < math.sqrt(0.5) or base[2] < 0.45)
            pd = kp * (applied - q) - kd * dq
            observation = dict(
                step=step, time_s=(step + 1) * dt, phase=phase, command=command.copy(), blend=alpha,
                placement_hold_blend=placement_weight,
                release_ankle_trim_rad=release_ankle_trim,
                release_geometry_backoff_m=release_offsets.copy(),
                joint_requested_target_rad=requested.copy(), joint_drive_target_rad=applied, joint_angle_rad=q,
                joint_velocity_rad_s=dq, joint_projected_torque_nm=torque, drive_kp_nm_per_rad=kp.copy(),
                drive_kd_nm_per_rad_s=kd.copy(), drive_torque_pd_request_nm=pd,
                base_xyz_m=base[:3], base_quaternion_xyzw=base[3:], base_velocity_xyz_m_s=velocity[:3],
                base_angular_velocity_xyz_rad_s=velocity[3:],
                foot_xyz_m=links[foot_links, :3], ground_normal_force_xyz_n=foot_force,
                torso_pose_xyzw=links[torso], box_pose_xyzw=box, box_xyz_m=box[:3], box_quaternion_xyzw=box[3:],
                box_velocity_xyz_m_s=box_velocity[:3], box_angular_velocity_xyz_rad_s=box_velocity[3:],
                box_bottom_height_m=bottom, hand_bar_local_y_m=hand_local[:, 1], filtered_support_n=filtered_support.copy(),
                wrist_xyz_m=links[wrists, :3], wrist_quaternion_xyzw=links[wrists, 3:], wrist_target_xyz_m=wrist_target.copy(),
                wrist_ik_error=ik_error.copy(), fell=fell, **contact,
            )
            if advance_limit is not None:
                observation["release_residual_backoff_m"] = advance_backoff.copy()
            rows.append(observation)
            retreat_finished = not args.release_retreat or (retreat_navigation is not None and retreat_navigation.finished)
            task.observe(observation, navigator is not None and navigator.finished, retreat_finished)
            if task.failure or task.phase == "complete":
                break
        del payload, feet, robot, view

    trace = arrays(rows)
    trace.update(joint_name=np.array(names), side=np.array(SIDES), drive_max_torque_nm=effort)
    info = dict(phase_transitions=task.events, termination_reason=task.failure or (
        "completed" if task.phase == "complete" else "duration_limit"), mass_kg=actual_mass,
        hand_slip_reference="wrist-yaw-link origin along specimen local Y", contact_allowed_hand_parts=ALLOWED,
        goal_base_xy_m=None if goal is None else goal.tolist(),
        goal_box_xy_m=None if box_goal is None else box_goal.tolist(),
        placement_unload_time_s=unload_at,
        release_guard_armed_time_s=release_guard_armed,
        walk_start_xy_m=None if walking_start is None else walking_start.tolist(),
        contact_force_actor0_sign=recorder.force_sign,
        foot_report_vs_tensor_max_delta_n=float(np.abs(trace["feet_report_normal_force_xyz_n"]
                                                       - trace["ground_normal_force_xyz_n"]).max()))
    return trace, recorder.archive(), arrays(policy_rows), {**info, **fixture_feedback}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--mode", choices=("static", "wbc", "unloaded"), default="static")
    cli.add_argument("--physics-hz", type=int, default=200)
    cli.add_argument("--control-hz", type=int, default=100)
    cli.add_argument("--hold-s", type=float, default=3.0)
    cli.add_argument("--stop-hold-s", type=float, default=1.0)
    cli.add_argument("--transfer-s", type=float, default=1.6)
    cli.add_argument("--distance", type=float, default=0.0)
    cli.add_argument("--placement-offset-x", type=float, default=0.0,
                     help="Compensate measured position change during placement, in metres along world X")
    cli.add_argument("--walk-speed", type=float, default=0.20)
    cli.add_argument("--lift-height", type=float, default=0.050)
    cli.add_argument("--carry-height", type=float, default=0.063)
    cli.add_argument("--release-clearance", type=float, default=0.016,
                     help="Distance to retreat the wrists in metres after opening during WBC release")
    cli.add_argument("--quick-release", action="store_true",
                     help="Open the fingers before retracting the wrists with a short offset")
    cli.add_argument("--release-forward-limit", type=float, default=0.0,
                     help="Minimum rearward wrist distance from the payload origin during opening, in metres")
    cli.add_argument("--release-retreat", type=float, default=0.0,
                     help="Back away this distance in metres using WBC after floor and hand separation feedback")
    cli.add_argument("--release-balance-gain", type=float, default=0.0,
                     help="Scale the sagittal ankle feedback added to WBC during release")
    cli.add_argument("--release-reference", type=Path,
                     help="Use relative joint target changes from a previously verified open/withdraw trace")
    cli.add_argument("--release-index-fractions", type=float, nargs=2, default=(1.0, 1.0), metavar=("LEFT", "RIGHT"),
                     help="Limit relative index extension until the arms withdraw from the handles")
    cli.add_argument("--release-wrist-retreat", type=float, nargs=2, default=(0.0, 0.0), metavar=("LEFT", "RIGHT"),
                     help="Add wrist clearance in metres to the recorded release motion")
    cli.add_argument("--release-geometry-margin", type=float, default=0.0,
                     help="Predict clearance to non-grip parts during opening and retreat until this gap in metres")
    cli.add_argument("--duration", type=float, default=45.0)
    cli.add_argument("--heading-deg", type=float, default=0)
    cli.add_argument("--shoulder-offset-deg", type=float, default=0)
    cli.add_argument("--waist-test-deg", type=float, default=0)
    cli.add_argument("--direct-handover", action="store_true")
    cli.add_argument("--placement-hold", action="store_true",
                     help="Hold the settled legs and waist with matched drive torque during placement")
    cli.add_argument("--hold-legs-after-landing", action="store_true",
                     help="Delay placement impedance until the floor has taken the load")
    cli.add_argument("--unload-on-floor", action="store_true",
                     help="Unload the hands once measured floor force supports the specimen")
    cli.add_argument("--vertical-placement", action="store_true",
                     help="Keep the captured wrist positions horizontally fixed while lowering")
    cli.add_argument("--settle-placement", action="store_true",
                     help="Wait for the supported payload swing to settle after stopping")
    cli.add_argument("--torque-blend", action="store_true",
                     help="Blend PD requests using an equivalent position target at the blended gain")
    cli.add_argument("--fixed-upper", action="store_true")
    cli.add_argument("--level", action=argparse.BooleanOptionalAction, default=True)
    cli.add_argument("--hand-feedback", action=argparse.BooleanOptionalAction, default=True)
    cli.add_argument("--matrix", choices=("upper", "handover", "perturbation", "placement-timing"),
                     help="Run independent resets inside one Isaac process under the output directory")
    cli.add_argument("--cases", nargs="+", help="Select named cases from the chosen experiment matrix")
    args = cli.parse_args()
    if args.mode != "wbc" and args.distance:
        cli.error("Only the loaded WBC mode supports walking")
    if (args.control_hz < 1 or args.physics_hz < POLICY_HZ or args.physics_hz % POLICY_HZ
            or args.physics_hz % args.control_hz or args.transfer_s <= 0):
        cli.error("Physics Hz must be a multiple of both controller rates and transfer time must be positive")
    if not all(0.0 <= fraction <= 1.0 for fraction in args.release_index_fractions):
        cli.error("Index extension fractions must lie in [0, 1]")
    if args.release_geometry_margin and args.release_reference is None:
        cli.error("Release clearance prediction requires a release reference trace")
    if args.matrix == "upper":
        trials = {"fixed": dict(fixed_upper=True, hold_s=4), "height": dict(level=False, hand_feedback=False),
                  "level": dict(hand_feedback=False), "dynamic": {}, "waist": dict(waist_test_deg=1.0, hold_s=4)}
    elif args.matrix == "handover":
        trials = {"e1_unloaded": dict(mode="unloaded"), "e2_direct": dict(mode="wbc", direct_handover=True),
                  "e3_balance_3s": dict(mode="wbc"), "e4_balance_10s": dict(mode="wbc", hold_s=10),
                  "e5_e6_short_walk": dict(mode="wbc", distance=0.3), "nominal_1m": dict(mode="wbc", distance=1)}
    elif args.matrix == "perturbation":
        trials = {f"heading_{heading:+}_shoulder_{shoulder:+}": dict(
            mode="wbc", distance=1, heading_deg=heading, shoulder_offset_deg=shoulder)
            for heading in (-2, 2) for shoulder in (-2, 2)}
    elif args.matrix == "placement-timing":
        trials = {f"stop_{seconds:.2f}s": dict(mode="wbc", distance=1, stop_hold_s=seconds)
                  for seconds in (1.65, 2.10, 2.45, 2.80, 3.55, 4.20)}
    else:
        trials = {"": {}}
    if args.cases:
        if not args.matrix or set(args.cases) - trials.keys():
            cli.error(f"Choose cases available in the selected matrix: {', '.join(trials)}")
        trials = {name: trials[name] for name in dict.fromkeys(args.cases)}
    run_args = [argparse.Namespace(**{**vars(args), **changes, "output": args.output / label})
                for label, changes in trials.items()]
    for trial in run_args:
        trial.output.mkdir(parents=True, exist_ok=True)
        if any((trial.output / f).exists() for f in ("trace.npz", "contacts.npz", "policy_trace.npz", "run.json")):
            cli.error(f"Output already has a recorded run: {trial.output}")

    os.environ["ISAAC_ATTEMPT04_STANDARD_KIT"] = "1"
    policy = load_policy("wbc")
    target = json.loads(TARGET.read_text(encoding="utf-8"))
    weights = {}
    for name, path in policy.weight_paths.items():
        with path.open("rb") as stream:
            weights[name] = file_digest(stream, "sha256").hexdigest()
    controller_sources = {}
    for file in ("loaded_run.py", "task_fsm.py", "upper_body.py", "navigation.py", "policies.py"):
        with Path(__file__).with_name(file).open("rb") as stream:
            controller_sources[file] = file_digest(stream, "sha256").hexdigest()
    with simulation_app() as app:
        for trial in run_args:
            run_trial(app, trial, policy, weights, controller_sources, target)


def run_trial(app, args, policy, weights, controller_sources, target, *, mass_kg=MASS_KG, setup_fixture=None):
    from pxr import Gf, UsdGeom

    print(f"Experiment 06 {args.mode} / {args.distance:g} m / {args.output}", flush=True)
    names, root, schedule = control_schedule(target, "carry", SIDES, 2.0, control_hz=args.control_hz)
    schedule["joint_requested_target_rad"] = schedule["joint_requested_target_rad"].copy()
    if args.mode == "unloaded":
        hold_index = np.searchsorted(schedule["command_time_s"], 5.90)
        schedule["joint_requested_target_rad"][0] = schedule["joint_requested_target_rad"][hold_index]
    for side in SIDES:
        schedule["joint_requested_target_rad"][0, names.index(f"{side}_shoulder_pitch_joint")] += math.radians(
            args.shoulder_offset_deg)
    loaded = args.mode != "unloaded"
    stage, _, parts, config = prepare_stage(app, target, "carry" if loaded else "unloaded", mass_kg,
                                           names, root, schedule, 1)
    stage.GetPrimAtPath("/World/Physics").GetAttribute("physxScene:timeStepsPerSecond").Set(args.physics_hz)
    UsdGeom.Xformable(stage.GetPrimAtPath(GROUND)).GetOrderedXformOps()[1].Set(Gf.Vec3f(16, 16, 0.10))
    if args.heading_deg:
        UsdGeom.Xformable(stage.GetPrimAtPath("/World/Robot")).AddRotateZOp().Set(args.heading_deg)
    if setup_fixture is not None:
        config.update(setup_fixture(stage, config))
    trace, contacts, policy_trace, result = collect(stage, target, parts, names, schedule, policy, args,
                                                    record_fixture=setup_fixture is not None)
    result.update(config, samples=len(trace["step"]), time_step_s=1 / args.physics_hz,
                  joint_names=trace["joint_name"].tolist(), action_names=list(policy.action_names),
                  control_time_step_s=1 / args.control_hz, policy_hz=POLICY_HZ, policy_weight_sha256=weights,
                  geometry="new", grip="wrap", mode=args.mode, nominal_distance_m=args.distance,
                  isaac_sim=version("isaacsim-app"), kit_experience=experience_name(),
                  coordinate_system="USD world +X forward, +Y left, +Z up; quaternion xyzw", free_floating_base=True,
                  reference=TARGET.relative_to(ROOT).as_posix(),
                  controller_source_sha256=controller_sources, contact_active_min_impulse_ns=1e-9,
                  inputs={key: value.as_posix() if isinstance(value, Path) else value
                          for key, value in vars(args).items() if key != "output"})
    if args.release_reference is not None:
        with args.release_reference.open("rb") as stream:
            result["release_reference_sha256"] = file_digest(stream, "sha256").hexdigest()
    for file, values in (("trace", trace), ("contacts", contacts), ("policy_trace", policy_trace)):
        np.savez_compressed(args.output / f"{file}.npz", **values)
        with np.load(args.output / f"{file}.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved[next(iter(values))], next(iter(values.values())))
    (args.output / "run.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{result['termination_reason']}: {result['samples']} physics observations saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
