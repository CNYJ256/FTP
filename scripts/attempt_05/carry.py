"""Run free-base G1 position drives against a fully dynamic two-handle specimen."""

import argparse
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from carry_contacts import ContactRecorder, FACE_NORMAL_MIN_COMPONENT, PAYLOAD, SURFACE_MARGIN_M, hand_link


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attempt_04"))
from physics_smoke import PHYSICS_HZ, create_stage, experience_name, manual_simulation, simulation_app
from standing import GROUND, PELVIS, ROBOT, ROOT, SETTLE_S, SIDES, configure_stance, standing_target


DATA = ROOT / "data/attempt_05"
GRAVITY = 9.81
CONTACT_OFFSET_M = 0.001
STATIC_FRICTION = 0.6
DYNAMIC_FRICTION = 0.5
MATERIAL = "/World/GripMaterial"
INERTIA_PROXY_DIMS_M = np.array([0.20, 0.40, 0.88])
COM_LOCAL_M = (0.0, 0.0, 0.44)
ARM_PREFIXES = ("shoulder", "elbow", "wrist", "hand")


def selected_frames(target, mode, contact_hold_s):
    frames = target["keyframes"]
    if mode != "contact":
        return frames
    if "contact_keyframes" in target:
        return target["contact_keyframes"]
    if not any(frame["phase"] == "lift" for frame in frames):
        return frames
    lift = next(i for i, frame in enumerate(frames) if frame["phase"] == "lift")
    opening = next(i for i, frame in enumerate(frames[lift:], lift) if frame["phase"] == "open")
    closed = frames[lift]
    hold_end = closed["time_s"] + contact_hold_s
    removed = frames[opening]["time_s"] - hold_end
    return [
        *frames[:lift],
        {**closed, "phase": "contact_hold"},
        *[{**frame, "time_s": frame["time_s"] - removed} for frame in frames[opening:]],
    ]


def control_schedule(target, mode, active_hands, contact_hold_s, *, control_hz=PHYSICS_HZ):
    frames = selected_frames(target, mode, contact_hold_s)
    times = np.array([frame["time_s"] for frame in frames], dtype=float)
    if len(times) < 2 or times[0] != 0 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Keyframe times must start at zero and be strictly increasing")
    steps = round(times[-1] * control_hz)
    if steps < 1 or abs(steps / control_hz - times[-1]) > 1e-7:
        raise ValueError(f"The final time must coincide with a {control_hz} Hz control boundary")
    control_times = np.arange(steps) / control_hz
    current_frame = np.searchsorted(times, control_times + 1e-10, side="right") - 1
    standing_deg, height = standing_target()
    names = list(standing_deg)
    standing_rad = {name: math.radians(value) for name, value in standing_deg.items()}
    root = np.array([*target.get("robot_xy_m", (0.0, 0.0)), target.get("pelvis_z_m", height)])
    if root.shape != (3,) or not np.isfinite(root).all():
        raise ValueError("Initial pelvis reference must be a finite three-vector")
    angles = standing_rad.copy()
    xyz, quaternion = root, [0.0, 0.0, 0.0, 1.0]
    support = list(SIDES)
    lift_m = 0.0
    joints, base_xyz, base_orientation, planned_support, planned_lift = [], [], [], [], []
    foot_targets = []
    foot_target_xyz = None
    for frame in frames:
        update = frame["joint_angle_rad"]
        unknown = set(update) - set(names)
        if unknown:
            raise ValueError(f"Unknown G1 joints: {sorted(unknown)}")
        angles.update(update)
        for side in set(SIDES) - set(active_hands):
            for name in names:
                if name.startswith(tuple(f"{side}_{part}" for part in ARM_PREFIXES)):
                    angles[name] = standing_rad[name]
        joints.append([angles[name] for name in names])
        xyz = frame.get("base_target_xyz_m", xyz)
        quaternion = frame.get("base_target_quaternion_xyzw", quaternion)
        support = frame.get("planned_support", support)
        lift_m = frame.get("payload_lift_m", lift_m)
        if not set(support) <= set(SIDES):
            raise ValueError(f"Unknown support foot in {support}")
        base_xyz.append(xyz)
        base_orientation.append(quaternion)
        planned_support.append([side in support for side in SIDES])
        planned_lift.append(lift_m)
        foot_target_xyz = frame.get("foot_target_xyz_m", foot_target_xyz)
        foot_targets.append(foot_target_xyz)
    joints = np.asarray(joints, dtype=float)
    if not np.isfinite(joints).all():
        raise ValueError("Non-finite joint target in keyframes")
    quats = Rotation.from_quat(base_orientation)
    phases = np.asarray([frame["phase"] for frame in frames])[current_frame]
    support_mask = np.asarray(planned_support)[current_frame]
    support_mask[(phases == "settle") & (control_times < SETTLE_S)] = False
    path = PchipInterpolator(times, base_xyz, axis=0)
    schedule = {
        "command_time_s": control_times,
        "phase": phases,
        "joint_requested_target_rad": PchipInterpolator(times, joints, axis=0)(control_times),
        "base_target_xyz_m": path(control_times),
        "base_target_velocity_xyz_m_s": path.derivative()(control_times),
        "base_target_quaternion_xyzw": Slerp(times, quats)(control_times).as_quat(),
        "planned_support": support_mask,
        "box_target_lift_m": PchipInterpolator(times, planned_lift)(control_times),
    }
    if all(foot is not None for foot in foot_targets):
        schedule["foot_target_xyz_m"] = np.asarray(foot_targets)[current_frame]
    return names, root, schedule


def fixture_properties(target, mass):
    from pxr import Sdf

    parts = target["parts"]
    origin = np.asarray(target["payload_origin_xyz_m"], dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Payload origin must be a finite world three-vector")
    names = [part["name"] for part in parts]
    if len(set(names)) != len(names) or not {"left_bar", "right_bar"} <= set(names):
        raise ValueError("Fixture parts require unique names and left_bar/right_bar")
    for part in parts:
        size = np.asarray(part["size_xyz_m"], dtype=float)
        center = np.asarray(part["center_xyz_m"], dtype=float)
        if not Sdf.Path.IsValidIdentifier(part["name"]):
            raise ValueError(f"Invalid USD identifier: {part['name']}")
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError(f"Invalid dimensions of {part['name']}: {size}")
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError(f"Invalid center of {part['name']}: {center}")
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("Specify a positive finite mass")
    center_of_mass = np.asarray(target.get("payload_center_of_mass_xyz_m", COM_LOCAL_M), dtype=float)
    if center_of_mass.shape != (3,) or not np.isfinite(center_of_mass).all():
        raise ValueError("Payload center of mass must be a finite local three-vector")
    # Assign identical mass properties across handle geometries at a given mass.
    # The assigned inertia comes from a uniform cuboid proxy for the complete test object.
    size_squared = INERTIA_PROXY_DIMS_M ** 2
    diagonal = mass / 12 * (size_squared.sum() - size_squared)
    return parts, origin, center_of_mass, diagonal


def configure_fixture(stage, target, mass):
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

    parts, origin, center_of_mass, diagonal = fixture_properties(target, mass)
    material = UsdShade.Material.Define(stage, MATERIAL)
    physical = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physical.CreateStaticFrictionAttr(STATIC_FRICTION)
    physical.CreateDynamicFrictionAttr(DYNAMIC_FRICTION)
    physical.CreateRestitutionAttr(0.0)
    PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr("average")

    def grip_surface(prim):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
        collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        collision.CreateContactOffsetAttr(CONTACT_OFFSET_M)
        collision.CreateRestOffsetAttr(0.0)

    payload = UsdGeom.Xform.Define(stage, PAYLOAD)
    payload.AddTranslateOp().Set(Gf.Vec3d(*origin))
    body = payload.GetPrim()
    rigid = UsdPhysics.RigidBodyAPI.Apply(body)
    rigid.CreateKinematicEnabledAttr(False)
    # Keep reporting the resting specimen across the release window.
    PhysxSchema.PhysxRigidBodyAPI.Apply(body).CreateSleepThresholdAttr(0.0)
    mass_api = UsdPhysics.MassAPI.Apply(body)
    mass_api.CreateMassAttr(mass)
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*center_of_mass))
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*diagonal))
    mass_api.CreatePrincipalAxesAttr(Gf.Quatf(1.0))
    for part in parts:
        shape = UsdGeom.Cube.Define(stage, f"{PAYLOAD}/{part['name']}")
        shape.CreateSizeAttr(1.0)
        shape.AddTranslateOp().Set(Gf.Vec3d(*part["center_xyz_m"]))
        shape.AddScaleOp().Set(Gf.Vec3f(*part["size_xyz_m"]))
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        grip_surface(shape.GetPrim())
    # The stock hand meshes are instance proxies. Make their owning instances
    # editable in this anonymous stage so we can set the contact surface properties.
    shapes, instances = [], set()
    for prim in Usd.PrimRange(stage.GetPrimAtPath(ROBOT), Usd.TraverseInstanceProxies()):
        api = UsdPhysics.CollisionAPI(prim)
        if api and api.GetCollisionEnabledAttr().Get() and hand_link("", str(prim.GetPath())):
            shapes.append(prim.GetPath())
            ancestor = prim
            while ancestor and ancestor.GetPath() != stage.GetPseudoRoot().GetPath():
                if ancestor.IsInstance():
                    instances.add(ancestor.GetPath())
                ancestor = ancestor.GetParent()
    if len(shapes) != 16:
        raise RuntimeError(f"Expected sixteen active G1 hand shapes, found {len(shapes)}")
    for path in sorted(instances, key=lambda item: (item.pathElementCount, str(item))):
        stage.GetPrimAtPath(path).SetInstanceable(False)
    for path in shapes:
        prim = stage.GetPrimAtPath(path)
        grip_surface(prim)
        bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        if bound.GetPath() != material.GetPath():
            raise RuntimeError(f"Unexpected effective contact material on {path}: {bound.GetPath()}")
    return parts, {
        "payload_initial_origin_xyz_m": origin.tolist(),
        "payload_authored_diagonal_inertia_kg_m2": diagonal.tolist(),
        "payload_authored_com_local_m": center_of_mass.tolist(),
        "payload_inertia_proxy_dimensions_m": INERTIA_PROXY_DIMS_M.tolist(),
        "payload_sleep_threshold": 0.0,
        "shape_parts": parts,
        "hand_collision_shapes": [str(path) for path in shapes],
        "grip_contact_material": {
            "static_friction": STATIC_FRICTION, "dynamic_friction": DYNAMIC_FRICTION,
            "restitution": 0.0, "friction_combine_mode": "average",
            "contact_offset_m_per_shape": CONTACT_OFFSET_M, "rest_offset_m_per_shape": 0.0,
        },
    }


def prepare_stage(app, target, mode, mass, names, root, schedule, physics_substeps, *, control_hz=PHYSICS_HZ):
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    stage = create_stage(app)
    initial = dict(zip(names, np.rad2deg(schedule["joint_requested_target_rad"][0])))
    drives, self_collision = configure_stance(stage, initial, root[2])
    mount = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Robot"))
    mount.GetOrderedXformOps()[0].Set(Gf.Vec3d(*root))
    scene = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath("/World/Physics"))
    scene.GetTimeStepsPerSecondAttr().Set(control_hz * physics_substeps)
    parts, metadata = [], {}
    if mode != "unloaded":
        parts, metadata = configure_fixture(stage, target, mass)
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
    # Static floor registration covers non-foot impacts even when the other actor sleeps.
    PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(GROUND)).CreateThresholdAttr(0.0)
    articulation = PhysxSchema.PhysxArticulationAPI(stage.GetPrimAtPath(PELVIS))
    metadata.update({
        "self_collision_enabled": self_collision,
        "physx_solver_type": str(scene.GetSolverTypeAttr().Get()),
        "articulation_position_iterations": articulation.GetSolverPositionIterationCountAttr().Get(),
        "articulation_velocity_iterations": articulation.GetSolverVelocityIterationCountAttr().Get(),
    })
    return stage, drives, parts, metadata


def body_corners(parts):
    signs = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    return np.vstack([part["center_xyz_m"] + signs * np.asarray(part["size_xyz_m"]) / 2 for part in parts])


def balance_ankles(robot, reference, limits, ankle_roll, pitch_chains, foot_links,
                   schedule, i, settings, filtered_force):
    """Correct pelvis roll through the ankles of the planned support feet."""
    base = robot.get_root_transforms()[0]
    velocity = robot.get_root_velocities()[0]
    orientation = Rotation.from_quat(base[3:])
    desired = Rotation.from_quat(schedule["base_target_quaternion_xyzw"][i])
    roll_error = (desired.inv() * orientation).as_rotvec()[0]
    roll_rate = desired.inv().apply(velocity[3:])[0]
    change = settings["roll_gain"] * roll_error + settings["roll_rate_gain_s"] * roll_rate
    if settings.get("lateral_rate_gain_rad_s_m"):
        position_error = base[1] - schedule["base_target_xyz_m"][i, 1]
        velocity_error = velocity[1] - schedule["base_target_velocity_xyz_m_s"][i, 1]
        change -= settings["lateral_error_gain_rad_m"] * position_error
        change -= settings["lateral_rate_gain_rad_s_m"] * velocity_error
    support = schedule["planned_support"][i]
    change = np.clip(change, -settings["max_trim_rad"], settings["max_trim_rad"])
    # The mirrored stock ankles both rotate about +X. On a grounded foot,
    # positive ankle rotation applies a restoring rotation to a positive body roll.
    driven = reference.copy()
    driven[ankle_roll] += change * support
    if settings.get("land_height_gain_rad_per_m") and support.all():
        foot_z = robot.get_link_transforms()[0, foot_links, 2]
        target_z = schedule["foot_target_xyz_m"][i, :, 2]
        # Extend an unloaded foot toward its planned support height. Counter-rotate
        # the hip and ankle pitch to preserve the nominal foot pitch to first order.
        extension = np.clip(settings["land_height_gain_rad_per_m"] * (foot_z - target_z),
                            0.0, settings["land_max_knee_trim_rad"])
        driven[pitch_chains] += extension[:, None] * np.array([0.5, -1.0, 0.5])
    if settings.get("land_load_gain_rad") and support.all():
        left_y, right_y = schedule["foot_target_xyz_m"][i, :, 1]
        y = schedule["base_target_xyz_m"][i, 1]
        expected_right = np.clip((left_y - y) / (left_y - right_y), 0.10, 0.90)
        measured_right = filtered_force[1] / max(1.0, filtered_force.sum())
        correction = settings["land_load_gain_rad"] * (expected_right - measured_right)
        correction = np.clip(correction, -settings["land_max_knee_trim_rad"], settings["land_max_knee_trim_rad"])
        driven[pitch_chains] += np.array([-correction, correction])[:, None] * np.array([0.5, -1.0, 0.5])
    return np.clip(driven, limits[:, 0], limits[:, 1])


def collect(stage, target, parts, drives, planned_names, schedule, physics_substeps, *, control_hz=PHYSICS_HZ):
    import omni.physics.tensors as tensors

    dt = 1 / (control_hz * physics_substeps)
    # This filter consumes every physics sample. The control tick reads its
    # current value, so updates over a control period compose to exp(-Tc/tau).
    foot_force_alpha = 1 - math.exp(-dt / 0.045)
    metadata = {}
    corners = body_corners(parts) if parts else np.zeros((1, 3))
    bar_centers = np.array([next(part["center_xyz_m"] for part in parts if part["name"] == f"{side}_bar")
                            for side in SIDES]) if parts else np.zeros((2, 3))
    allowed = target.get("allowed_hand_parts", ["index", "thumb"] if target.get("grip") == "pinch"
                         else ["palm", "index", "middle", "thumb"])
    guard = target.get("thumb_guard", {"axis": "z", "sign": 1})
    recorder = ContactRecorder(dt, parts, allowed, ("xyz".index(guard["axis"]), int(guard["sign"])))
    data = []
    current_phase = None
    termination = "completed"
    with manual_simulation(stage) as (simulation, stage_id):
        # The authored JointState/Drive targets provide command zero before PhysX views exist.
        simulation.simulate(dt, 0.0)
        simulation.fetch_results()
        view = tensors.create_simulation_view("numpy", stage_id)
        robot = view.create_articulation_view(PELVIS)
        if robot.count != 1 or robot.shared_metatype.fixed_base:
            raise RuntimeError("Expected one floating-base G1")
        names = tuple(robot.shared_metatype.dof_names)
        if set(names) != set(planned_names):
            raise RuntimeError(f"PhysX DOFs differ from the planned G1: {names}")
        order = [planned_names.index(name) for name in names]
        reference = schedule["joint_requested_target_rad"][:, order]
        requested = np.asarray(reference, dtype=np.float32)
        stiffness, damping, limits = np.asarray([drives[name] for name in names]).T
        dof_limits = robot.get_dof_limits()[0]
        if not ((requested >= dof_limits[:, 0] - 1e-6) & (requested <= dof_limits[:, 1] + 1e-6)).all():
            bad = np.argwhere((requested < dof_limits[:, 0] - 1e-6) | (requested > dof_limits[:, 1] + 1e-6))[0]
            i, j = bad
            raise ValueError(f"Joint target outside stock limit at {i / control_hz:.3f}s: {names[j]} "
                             f"{requested[i, j]:.5f} vs {dof_limits[j]}")
        foot_paths = [f"{ROBOT}/{side}_ankle_roll_link" for side in SIDES]
        feet = [view.create_rigid_contact_view(path, [GROUND]) for path in foot_paths]
        if any(foot.sensor_count != 1 or foot.filter_count != 1 for foot in feet):
            raise RuntimeError("Foot contact tensor views could not be matched to the floor")
        link_paths = list(robot.link_paths[0])
        foot_links = [link_paths.index(path) for path in foot_paths]
        wrist_links = [link_paths.index(f"{ROBOT}/{side}_wrist_yaw_link") for side in SIDES]
        link_mass = robot.get_masses()[0].copy()
        link_com = robot.get_coms()[0, :, :3].copy()
        balance = target.get("step_balance")
        ankle_roll = [names.index(f"{side}_ankle_roll_joint") for side in SIDES]
        pitch_chains = np.array([[names.index(f"{side}_{name}_joint") for name in ("hip_pitch", "knee", "ankle_pitch")]
                                 for side in SIDES])
        payload = view.create_rigid_body_view(PAYLOAD) if parts else None
        if payload:
            if payload.count != 1:
                raise RuntimeError("Exactly one compound dynamic payload must be present")
            actual_mass = float(payload.get_masses()[0, 0])
            local_com = payload.get_coms()[0].copy()
            metadata.update(mass_kg=actual_mass, payload_com_pose_local=local_com.tolist(),
                            payload_inertia_tensor_local_kg_m2=np.asarray(payload.get_inertias()[0]).reshape(3, 3).tolist())
        else:
            actual_mass = 0.0
        metadata.update(robot_mass_kg=float(link_mass.sum()), dof_count=len(names),
                        contact_allowed_hand_parts=list(allowed), thumb_guard_surface=guard)
        robot_index = np.array([0], dtype=np.int32)
        drive_target = requested[0]
        filtered_force = np.zeros(2)
        for step in range(len(requested) * physics_substeps):
            control_step, substep = divmod(step, physics_substeps)
            phase = schedule["phase"][control_step]
            if step:
                if not substep:
                    drive_target = requested[control_step]
                    if balance and phase.removeprefix("carry_step_") in balance["active_phases"]:
                        drive_target = balance_ankles(
                            robot, drive_target, dof_limits, ankle_roll, pitch_chains, foot_links,
                            schedule, control_step, balance, filtered_force,
                        )
                    robot.set_dof_position_targets(drive_target[None, :], robot_index)
                simulation.simulate(dt, step * dt)
                simulation.fetch_results()
            if phase != current_phase:
                print(f"{step * dt:.3f} s {phase}", flush=True)
                current_phase = phase
            base = robot.get_root_transforms()[0].copy()
            links = robot.get_link_transforms()[0]
            joint_targets = robot.get_dof_position_targets()[0].copy()
            np.testing.assert_allclose(joint_targets, drive_target, rtol=0, atol=1e-6)
            target_velocities = robot.get_dof_velocity_targets()[0].copy()
            if np.any(target_velocities):
                raise RuntimeError("Expected zero joint velocity targets in the stock position controller")
            joint_angles = robot.get_dof_positions()[0].copy()
            joint_velocity = robot.get_dof_velocities()[0].copy()
            torque = robot.get_dof_projected_joint_forces()[0].copy()
            foot_normal = np.stack([foot.get_normal_contact_force_matrix(dt)[0, 0] for foot in feet])
            filtered_force += foot_force_alpha * (
                np.maximum(foot_normal[:, 2], 0.0) - filtered_force
            )
            if payload:
                box = payload.get_transforms()[0].copy()
                box_v = payload.get_velocities()[0].copy()
            else:
                box = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
                box_v = np.zeros(6)
            box_rotation = Rotation.from_quat(box[3:])
            world_to_box = box_rotation.inv()
            hand_relative = world_to_box.apply(links[wrist_links, :3] - box[:3]) - bar_centers
            bottom = float((box_rotation.apply(corners) + box[:3])[:, 2].min())
            contacts = recorder.read(simulation, step, box[:3], world_to_box, foot_normal)
            world_link_com = links[:, :3] + Rotation.from_quat(links[:, 3:]).apply(link_com)
            combined_moment = link_mass @ world_link_com
            if payload:
                combined_moment += actual_mass * (box[:3] + box_rotation.apply(local_com[:3]))
            combined_com = combined_moment / (link_mass.sum() + actual_mass)
            tilt = Rotation.from_quat(base[3:]).as_matrix()[2, 2]
            fell = bool(tilt < math.cos(math.radians(45)) or base[2] < 0.45)
            demand = stiffness * np.rad2deg(joint_targets - joint_angles) - damping * np.rad2deg(joint_velocity)
            base_velocity = robot.get_root_velocities()[0].copy()
            data.append({
                "step": step, "time_s": (step + 1) * dt, "control_step": control_step, "phase": phase,
                "command_time_s": schedule["command_time_s"][control_step],
                "joint_requested_target_rad": reference[control_step],
                "joint_drive_target_rad": joint_targets, "joint_angle_rad": joint_angles,
                "joint_drive_velocity_target_rad_s": target_velocities, "joint_velocity_rad_s": joint_velocity,
                "joint_projected_torque_nm": torque,
                "drive_torque_pd_request_nm": demand, "drive_torque_pd_estimate_nm": np.clip(demand, -limits, limits),
                "base_xyz_m": base[:3], "base_quaternion_xyzw": base[3:],
                "base_velocity_xyz_m_s": base_velocity[:3], "base_angular_velocity_xyz_rad_s": base_velocity[3:],
                "base_target_xyz_m": schedule["base_target_xyz_m"][control_step],
                "base_target_quaternion_xyzw": schedule["base_target_quaternion_xyzw"][control_step],
                "foot_xyz_m": links[foot_links, :3], "planned_support": schedule["planned_support"][control_step],
                "ground_normal_force_xyz_n": foot_normal, "box_xyz_m": box[:3], "box_quaternion_xyzw": box[3:],
                "box_velocity_xyz_m_s": box_v[:3], "box_angular_velocity_xyz_rad_s": box_v[3:],
                "box_bottom_height_m": bottom, "hand_bar_local_y_m": hand_relative[:, 1],
                "wrist_xyz_m": links[wrist_links, :3], "wrist_quaternion_xyzw": links[wrist_links, 3:],
                "combined_com_ground_xy_m": combined_com[:2],
                "box_target_lift_m": schedule["box_target_lift_m"][control_step], "fell": fell,
                **contacts,
            })
            if "foot_target_xyz_m" in schedule:
                data[-1]["foot_target_xyz_m"] = schedule["foot_target_xyz_m"][control_step]
            if fell:
                termination = "fell"
                break
        del payload, feet, robot, view
    rows = {key: np.asarray([sample[key] for sample in data]) for key in data[0]}
    rows.update(joint_name=np.asarray(names), side=np.asarray(SIDES), finger=np.asarray(["index", "middle"]),
                drive_max_torque_nm=limits, drive_stiffness_nm_per_deg=stiffness,
                drive_damping_nm_per_deg_s=damping)
    if not all(np.isfinite(values).all() for values in rows.values() if values.dtype.kind == "f"):
        raise RuntimeError("The PhysX trace contains a non-finite observation")
    contact_rows = recorder.archive()
    metadata.update({
        "termination_reason": termination,
        "step_balance": target.get("step_balance"),
        "physx_report_impulse_actor0_multiplier": recorder.force_sign,
        "foot_report_vs_tensor_max_delta_n": float(np.max(np.abs(
            rows["ground_normal_force_xyz_n"] - rows["feet_report_normal_force_xyz_n"]))),
        "contact_event_rows": len(contact_rows["step"]),
    })
    return rows, contact_rows, metadata


def main(physics_substep_choices=(1, 2), *, control_hz_choices=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", choices=["new", "old"], default="new")
    parser.add_argument("--grip", choices=["wrap", "pinch"], default="wrap")
    parser.add_argument("--mode", choices=["carry", "contact", "unloaded"], default="carry")
    parser.add_argument("--mass", type=float, default=0.5)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--contact-side", choices=["left", "right", "both", "singles", "all"], default="both")
    parser.add_argument("--contact-hold-s", type=float, default=1.0)
    parser.add_argument("--physics-substeps", type=int, choices=physics_substep_choices)
    if control_hz_choices is not None:
        parser.add_argument("--control-hz", type=int, choices=control_hz_choices, default=PHYSICS_HZ)
        parser.add_argument("--physics-hz", type=int, choices=(120, 200, 240, 400, 600))
    parser.add_argument("--repeats", type=int, choices=[1, 2, 3], default=1)
    args = parser.parse_args()
    control_hz = getattr(args, "control_hz", PHYSICS_HZ)
    physics_hz = getattr(args, "physics_hz", None)
    if physics_hz is not None:
        if args.physics_substeps is not None:
            parser.error("Use either --physics-hz or --physics-substeps")
        args.physics_substeps, remainder = divmod(physics_hz, control_hz)
        if remainder or args.physics_substeps < 1:
            parser.error("Physics frequency must be an integer multiple of the control frequency")
    else:
        args.physics_substeps = args.physics_substeps or 1
    if args.mode != "contact" and args.contact_side != "both":
        parser.error("--contact-side is only used in contact mode")
    if args.contact_hold_s <= 0:
        parser.error("--contact-hold-s must be positive")
    if args.mode == "unloaded" and args.target is None:
        parser.error("Unloaded mode requires --target")
    target_path = args.target or DATA / f"{args.geometry}_{args.grip}_target.json"
    target = json.loads(target_path.read_text(encoding="utf-8"))
    if args.mode != "unloaded":
        for key in ("geometry", "grip"):
            if key in target and target[key] != getattr(args, key):
                parser.error(f"Target {key}={target[key]} does not match --{key}")
        target.update(geometry=args.geometry, grip=args.grip)
    # Experiment five uses the same standard experience as experiment four's accepted standing run.
    os.environ["ISAAC_ATTEMPT04_STANDARD_KIT"] = "1"
    side_options = {"singles": SIDES, "all": (*SIDES, "both")}.get(args.contact_side, (args.contact_side,))
    trials = []
    for side in side_options:
        directory = args.output_dir / side if len(side_options) > 1 else args.output_dir
        active = SIDES if side == "both" else (side,)
        names, root, schedule = control_schedule(
            target, args.mode, active, args.contact_hold_s, control_hz=control_hz,
        )
        for repeat in range(args.repeats):
            output = directory if args.repeats == 1 else directory / f"run_{repeat + 1:02}"
            trials.append((output, active, names, root, schedule))
    for directory, *_ in trials:
        if any((directory / file).exists() for file in ("trace.npz", "contacts.npz", "run.json", "target.json")):
            parser.error(f"Output directory already contains recorded data: {directory}")
    with simulation_app() as app:
        for directory, active, names, root, schedule in trials:
            stage, drives, parts, configuration = prepare_stage(
                app, target, args.mode, args.mass, names, root, schedule, args.physics_substeps, control_hz=control_hz,
            )
            print(f"Experiment 05 {args.mode}, {args.target or target_path}, output {directory}", flush=True)
            rows, contacts, result = collect(
                stage, target, parts, drives, names, schedule, args.physics_substeps, control_hz=control_hz,
            )
            result.update(
                configuration, isaac_sim=version("isaacsim-app"), kit_experience=experience_name(),
                backend="PhysX CPU, stock force-limited angular drives", free_floating_base=True,
                mode=args.mode, geometry=args.geometry, grip=args.grip,
                requested_mass_kg=args.mass if parts else None,
                gravity_m_s2=GRAVITY, active_hands=list(active) if parts else [],
                floor_static_friction=0.8, floor_dynamic_friction=0.7, floor_restitution=0.0,
                time_step_s=1 / (control_hz * args.physics_substeps), control_time_step_s=1 / control_hz,
                physics_substeps=args.physics_substeps, initial_pelvis_xyz_m=root.tolist(),
                coordinate_system="USD world +X forward, +Y left and along unloaded bars, +Z up; xyzw quaternions",
                hand_slip_reference="wrist_yaw_link origin, projected into the specimen local Y-axis",
                contact_support_definition="positive vertical underside normal force, per index and middle digit",
                contact_face_margin_m=SURFACE_MARGIN_M, contact_face_normal_min_component=FACE_NORMAL_MIN_COMPONENT,
                contact_active_min_impulse_ns=1e-9,
                all_own_hand_bar_contacts=True,
                pd_estimate="USD degree-based Kp/Kd times angle error and negative observed velocity; velocity targets zero",
                step_convention="0-based physics steps; command is held within a control period; observation after fetch_results",
                samples=len(rows["step"]),
            )
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "target.json").write_text(json.dumps(target, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            np.savez_compressed(directory / "trace.npz", **rows)
            np.savez_compressed(directory / "contacts.npz", **contacts)
            (directory / "run.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            with np.load(directory / "trace.npz", allow_pickle=False) as readback:
                np.testing.assert_array_equal(readback["time_s"], rows["time_s"])
                np.testing.assert_array_equal(readback["joint_drive_target_rad"], rows["joint_drive_target_rad"])
            print(f"Saved {len(rows['step'])} steps and {len(contacts['step'])} contact records to {directory}",
                  flush=True)
            del stage


if __name__ == "__main__":
    main()
