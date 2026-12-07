"""Run an unloaded standing trial on the stock free-base G1 articulation."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from physics_smoke import PHYSICS_HZ, create_stage, experience_name, manual_simulation, simulation_app


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/attempt_04"
G1 = ROOT / "data/attempt_01/isaac_6_2/Isaac/Robots/Unitree/G1/g1.usd"
ROBOT = "/World/Robot/G1"
PELVIS = f"{ROBOT}/pelvis"
GROUND = "/World/Ground"
SIDES = ("left", "right")
DT = 1 / PHYSICS_HZ
DURATION_S = 3.0
SETTLE_S = 0.25
ROOT_LOWERING_M = 0.003
LIMITS = {"tilt_deg": 5.0, "height_deviation_m": 0.05, "joint_error_deg": 10.0,
          "foot_vertical_force_n": 10.0, "both_feet_contact_fraction": 0.95}


def standing_target():
    with np.load(DATA / "reference_motion.npz", allow_pickle=False) as archive:
        lead = archive["role"].tolist().index("Lead")
        names = archive["joint_name"].tolist()
        target = dict(zip(names, np.rad2deg(archive["joint_angle_rad"][0, lead])))
        height = float(archive["root_xyz_m"][0, lead, 2] - ROOT_LOWERING_M)
    return target, height


def configure_stance(stage, joint_targets_deg, height):
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

    floor = UsdGeom.Cube.Define(stage, GROUND)
    floor.CreateSizeAttr(1.0)
    floor.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
    floor.AddScaleOp().Set(Gf.Vec3f(5, 5, 0.10))
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    material = UsdShade.Material.Define(stage, "/World/FloorMaterial")
    physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics_material.CreateStaticFrictionAttr(0.8)
    physics_material.CreateDynamicFrictionAttr(0.7)
    physics_material.CreateRestitutionAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(material, materialPurpose="physics")

    mount = UsdGeom.Xform.Define(stage, "/World/Robot")
    mount.AddTranslateOp().Set(Gf.Vec3d(0, 0, height))
    asset = UsdGeom.Xform.Define(stage, ROBOT).GetPrim()
    if not asset.GetReferences().AddReference(G1.as_posix()):
        raise RuntimeError(f"Could not reference the stock G1 at {G1}")
    asset.GetVariantSet("Physics").SetVariantSelection("PhysX")
    asset.GetVariantSet("Sensor").SetVariantSelection("None")
    pelvis = stage.GetPrimAtPath(PELVIS)
    if not pelvis.HasAPI(UsdPhysics.ArticulationRootAPI):
        raise RuntimeError("G1 articulation root was not composed")

    drives = {}
    for prim in Usd.PrimRange(asset):
        if prim.IsA(UsdPhysics.FixedJoint) and not UsdPhysics.Joint(prim).GetBody0Rel().GetTargets():
            raise RuntimeError(f"Expected a free base, found world joint {prim.GetPath()}")
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        name = prim.GetName()
        drive = UsdPhysics.DriveAPI.Get(prim, "angular")
        if not drive or drive.GetTypeAttr().Get() != "force":
            raise RuntimeError(f"Expected the stock angular force drive for {name}")
        if name not in joint_targets_deg:
            raise RuntimeError(f"No start posture target for {name}")
        target = float(joint_targets_deg[name])
        drive.CreateTargetPositionAttr(target)
        drive.CreateTargetVelocityAttr(0.0)
        state = PhysxSchema.JointStateAPI.Apply(prim, "angular")
        state.CreatePositionAttr(target)
        state.CreateVelocityAttr(0.0)
        drives[name] = [float(drive.GetStiffnessAttr().Get()), float(drive.GetDampingAttr().Get()),
                        float(drive.GetMaxForceAttr().Get())]
    for side in SIDES:
        foot = stage.GetPrimAtPath(f"{ROBOT}/{side}_ankle_roll_link")
        PhysxSchema.PhysxContactReportAPI.Apply(foot).CreateThresholdAttr(0.0)
    return drives, bool(pelvis.GetAttribute("physxArticulation:enabledSelfCollisions").Get())


def record_stance(stage, targets_deg, drives):
    import omni.physics.tensors as tensors

    steps = int(DURATION_S * PHYSICS_HZ)
    with manual_simulation(stage) as (simulation, stage_id):
        simulation.simulate(DT, 0.0)
        simulation.fetch_results()
        view = tensors.create_simulation_view("numpy", stage_id)
        robot = view.create_articulation_view(PELVIS)
        if robot.count != 1 or robot.shared_metatype.fixed_base:
            raise RuntimeError(f"Expected one floating-base articulation at {PELVIS}")
        names = tuple(robot.shared_metatype.dof_names)
        if len(names) != len(targets_deg) or set(names) != set(targets_deg):
            raise RuntimeError(f"PhysX DOF names do not match the standing target: {names}")
        target = np.deg2rad([targets_deg[name] for name in names])
        stiffness, damping, torque_limit = np.asarray([drives[name] for name in names]).T
        feet = [view.create_rigid_contact_view(f"{ROBOT}/{side}_ankle_roll_link", [GROUND]) for side in SIDES]
        if any(foot.sensor_count != 1 or foot.filter_count != 1 for foot in feet):
            raise RuntimeError("Could not match both G1 feet to the ground-contact views.")
        base_poses = np.empty((steps, 7))
        angles = np.empty((steps, len(names)))
        velocities = np.empty_like(angles)
        projected = np.empty_like(angles)
        commands = np.empty_like(angles)
        ground_force = np.empty((steps, 2, 3))
        print(f"PhysX standing: {len(names)} driven DOFs, {steps} records at {PHYSICS_HZ} Hz", flush=True)
        for step in range(steps):
            if step:
                simulation.simulate(DT, step * DT)
                simulation.fetch_results()
            base_poses[step] = robot.get_root_transforms()[0]
            angles[step] = robot.get_dof_positions()[0]
            velocities[step] = robot.get_dof_velocities()[0]
            projected[step] = robot.get_dof_projected_joint_forces()[0]
            commands[step] = robot.get_dof_position_targets()[0]
            ground_force[step] = [foot.get_normal_contact_force_matrix(DT)[0, 0] for foot in feet]
        del feet, robot, view

    demand = stiffness * np.rad2deg(commands - angles) - damping * np.rad2deg(velocities)
    with np.errstate(invalid="raise"):
        estimate = np.clip(demand, -torque_limit, torque_limit)
    rows = dict(
        time_s=np.arange(1, steps + 1) * DT, joint_name=np.array(names), side=np.array(SIDES),
        base_xyz_m=base_poses[:, :3], base_quaternion_xyzw=base_poses[:, 3:],
        joint_requested_target_rad=target, joint_drive_target_rad=commands, joint_angle_rad=angles,
        joint_velocity_rad_s=velocities, ground_normal_force_xyz_n=ground_force,
        joint_projected_torque_nm=projected, drive_torque_pd_estimate_nm=estimate,
        drive_stiffness_nm_per_deg=stiffness, drive_damping_nm_per_deg_s=damping,
        drive_max_torque_nm=torque_limit,
    )
    if not all(np.isfinite(value).all() for value in rows.values() if value.dtype.kind == "f"):
        raise RuntimeError("PhysX produced a non-finite observation.")
    np.testing.assert_allclose(commands[0], target, rtol=0, atol=1e-6)
    return rows


def summarize(rows, height, self_collision):
    names = rows["joint_name"]
    times = rows["time_s"]
    positions = rows["base_xyz_m"]
    quaternion = rows["base_quaternion_xyzw"]
    x, y = quaternion[:, :2].T
    tilt = np.rad2deg(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))
    heights = positions[:, 2]
    joint_error = np.rad2deg(np.abs(rows["joint_angle_rad"] - rows["joint_drive_target_rad"]))
    force = rows["ground_normal_force_xyz_n"][:, :, 2]
    both_contact = (force >= LIMITS["foot_vertical_force_n"]).all(axis=1)
    retained = times >= SETTLE_S - 1e-10
    contact_fraction = float(both_contact[retained].mean())
    checks = {
        "tilt": tilt.max() <= LIMITS["tilt_deg"],
        "pelvis_height": abs(heights - height).max() <= LIMITS["height_deviation_m"],
        "joint_tracking": joint_error.max() <= LIMITS["joint_error_deg"],
        "both_feet_on_ground": contact_fraction >= LIMITS["both_feet_contact_fraction"],
    }

    def peak(values):
        i, j = np.unravel_index(np.abs(values).argmax(), values.shape)
        return dict(time_s=float(times[i]), joint=str(names[j]), value=float(values[i, j]))

    invalid = np.flatnonzero(
        (tilt > LIMITS["tilt_deg"]) | (np.abs(heights - height) > LIMITS["height_deviation_m"])
        | (joint_error.max(axis=1) > LIMITS["joint_error_deg"])
    )
    rows.update(base_tilt_deg=tilt, joint_tracking_error_deg=joint_error, both_feet_contact=both_contact)
    return dict(
        isaac_sim=version("isaacsim"), kit_experience=experience_name(),
        backend="PhysX CPU, stock PhysX variant, force position drives",
        free_floating_base=True, self_collision_enabled=self_collision, gravity_m_s2=9.81,
        floor_static_friction=0.8, floor_dynamic_friction=0.7, floor_restitution=0.0,
        initial_pelvis_height_m=height, initial_joint_target_source="reference_motion.npz, Lead, 0 s",
        root_lowering_m=ROOT_LOWERING_M, duration_s=DURATION_S, time_step_s=DT, samples=len(times),
        first_sample_time_s=float(times[0]), contact_settle_s=SETTLE_S, limits=LIMITS,
        passed=all(checks.values()), checks={key: bool(value) for key, value in checks.items()},
        first_pose_or_tracking_failure_s=float(times[invalid[0]]) if len(invalid) else None,
        pelvis_height_m=dict(minimum=float(heights.min()), maximum=float(heights.max()), final=float(heights[-1])),
        max_tilt_deg=dict(value=float(tilt.max()), time_s=float(times[tilt.argmax()])),
        pelvis_horizontal_displacement_m=float(np.linalg.norm(positions[-1, :2])),
        both_feet_contact_fraction_after_settle=contact_fraction,
        ground_force_z_mean_n=dict(zip(SIDES, force[retained].mean(axis=0).tolist())),
        ground_force_z_max_n=dict(zip(SIDES, force.max(axis=0).tolist())),
        max_joint_tracking_error_deg=peak(joint_error),
        max_joint_projected_torque_nm=peak(rows["joint_projected_torque_nm"]),
        max_drive_torque_pd_estimate_nm=peak(rows["drive_torque_pd_estimate_nm"]),
        torque_note="PhysX projects incoming joint force on the revolute DOF. Drive-only torque is "
                    "a separate clamped PD estimate from measured state and authored force-drive gains.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DATA)
    args = parser.parse_args()
    targets, height = standing_target()
    print(f"Standing protocol: {DURATION_S:.1f} s, {PHYSICS_HZ} Hz, settling {SETTLE_S:.2f} s, "
          f"pelvis z={height:.3f} m. Limits: {LIMITS}", flush=True)
    with simulation_app() as app:
        stage = create_stage(app)
        drives, self_collision = configure_stance(stage, targets, height)
        rows = record_stance(stage, targets, drives)
        result = summarize(rows, height, self_collision)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        trace = args.output_dir / "standing_trace.npz"
        report = args.output_dir / "standing_validation.json"
        np.savez_compressed(trace, **rows)
        report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        with np.load(trace, allow_pickle=False) as readback:
            np.testing.assert_array_equal(readback["time_s"], rows["time_s"])
            np.testing.assert_array_equal(readback["joint_angle_rad"], rows["joint_angle_rad"])
        print(f"Standing passed={result['passed']}; saved {trace} and {report}", flush=True)
        del stage
    print("Kit closed", flush=True)


if __name__ == "__main__":
    main()
