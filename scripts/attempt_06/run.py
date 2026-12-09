"""Compare frozen G1 gait controllers on the experiment-five PhysX asset."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version
from itertools import product
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from navigation import Navigator, REVISION as NAVIGATION_REVISION, SETTINGS as NAVIGATION_SETTINGS, yaw_from_xyzw
from policies import WEIGHTS, load_policy

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.extend(str(SCRIPTS / name) for name in ("attempt_04", "attempt_05", "attempt_01"))
from carry import prepare_stage
from physics_smoke import experience_name, manual_simulation, simulation_app
from standing import G1, GROUND, PELVIS, ROBOT, ROOT, SIDES, standing_target


POLICIES = ("unitree", "wbc")
ARM_MODES = ("natural", "carry")
AXES = {"forward": (1, 0, 0), "backward": (-1, 0, 0), "left": (0, 1, 0),
        "right": (0, -1, 0), "turn_left": (0, 0, 1), "turn_right": (0, 0, -1)}
TASKS = ("stand", *AXES)
DISTANCE = {"forward": 5.0, "backward": 2.0, "left": 1.0, "right": 1.0}
SPEED = (0.2, 0.1, 0.3)
UPPER_BODY = ("shoulder_", "elbow_", "wrist_", "hand_")
HOLD_REFERENCE = ROOT / "data/attempt_05/new_wrap_target.json"
POLICY_HZ = 50
START_S = 2.0
RAMP_S = 0.4
STOP_OBSERVATION_S = 3.0
MIN_IMPULSE_NS = 1e-9
PHYSX_WORKER_SETTING = "/persistent/physics/numThreads"


@dataclass(frozen=True)
class Command:
    axis: np.ndarray
    magnitude: float
    speed: float
    start_s: float
    stop_s: float
    duration_s: float

    @classmethod
    def for_task(cls, task, distance_override, physics_hz):
        if task == "stand":
            return cls(np.zeros(3), 0.0, 0.0, 0.0, 0.0, 30.0)
        axis = np.asarray(AXES[task])
        speed = SPEED[np.flatnonzero(axis)[0]]
        magnitude = distance_override or DISTANCE.get(task, np.pi / 2)
        # The 50 Hz zero-order-held command has the same area as the trapezoid.
        duration = round((magnitude / speed + RAMP_S) * POLICY_HZ) / POLICY_HZ
        if duration < 2 * RAMP_S:
            raise ValueError(f"Command duration {duration} s is too short for two {RAMP_S} s ramps")
        speed = magnitude / (duration - RAMP_S)
        stop = START_S + duration
        return cls(axis, magnitude, speed, START_S, stop,
                   round((stop + STOP_OBSERVATION_S) * physics_hz) / physics_hz)

    def at(self, time_s):
        ramp = max(0.0, min(1.0, (time_s - self.start_s) / RAMP_S, (self.stop_s - time_s) / RAMP_S))
        return self.axis * self.speed * ramp


def configure_scene(app, physics_hz, arm_mode, heading_deg, shoulder_offset_deg, policy):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from g1_pose import Joint, chain_poses

    standing_deg, height = standing_target()
    reference = {name: math.radians(value) for name, value in standing_deg.items()}
    hold = next(frame for frame in json.loads(HOLD_REFERENCE.read_text(encoding="utf-8"))["keyframes"]
                if frame["phase"] == "hold")
    for name in reference:
        if name.removeprefix("left_").removeprefix("right_").startswith(UPPER_BODY):
            reference[name] = hold["joint_angle_rad"][name] if arm_mode == "carry" else 0.0
    initial = reference.copy()
    for side in SIDES:
        initial[f"{side}_shoulder_pitch_joint"] += math.radians(shoulder_offset_deg)

    names = tuple(reference)
    stage, drives, _, scene = prepare_stage(
        app, {}, "unloaded", 0.0, names, np.array([0, 0, height]),
        {"joint_requested_target_rad": np.array([[initial[name] for name in names]])}, 1,
    )
    stage.GetPrimAtPath("/World/Physics").GetAttribute("physxScene:timeStepsPerSecond").Set(physics_hz)
    ground = UsdGeom.Xformable(stage.GetPrimAtPath(GROUND))
    ground.GetOrderedXformOps()[1].Set(Gf.Vec3f(16, 16, 0.10))
    mount = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Robot"))
    mount.AddRotateZOp().Set(float(heading_deg))

    indices = {name: i for i, name in enumerate(policy.joint_names)}
    joints = {}
    mapping = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(ROBOT)):
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        name = prim.GetName()
        joint = joints[name] = Joint.from_prim(prim)
        drive = UsdPhysics.DriveAPI.Get(prim, "angular")
        action_index = policy.action_names.index(name) if name in policy.action_names else None
        observation_index = indices.get(name)
        stock_kp, stock_kd, effort = drives[name]
        if action_index is not None:
            kp = float(policy.kp[observation_index]) * np.pi / 180
            kd = float(policy.kd[observation_index]) * np.pi / 180
            drive.GetStiffnessAttr().Set(kp)
            drive.GetDampingAttr().Set(kd)
            drives[name] = (kp, kd, effort)
        kp, kd, _ = drives[name]
        usd_local_axis = joint.after[:3, :3].T[:, joint.axis]
        upstream_axis = policy.joint_axis[observation_index] if observation_index is not None else None
        if upstream_axis is not None and not np.allclose(usd_local_axis, upstream_axis, atol=1e-5):
            raise ValueError(f"Axis mismatch for {name}: USD {usd_local_axis} vs MuJoCo {upstream_axis}")
        mapping[name] = {
            "source": "policy" if action_index is not None else "posture_hold",
            "policy_action_index": action_index, "policy_observation_index": observation_index,
            "axis_in_usd_parent_link": joint.before[:3, joint.axis].tolist(),
            "axis_in_usd_child_link": usd_local_axis.tolist(),
            "axis_in_upstream_child_link": upstream_axis.tolist() if upstream_axis is not None else None,
            "usd_limit_rad": joint.limits, "shared_stock_effort_limit_nm": effort,
            "upstream_limit_rad": policy.joint_limit[observation_index].tolist() if observation_index is not None else None,
            "upstream_effort_limit_nm": (float(policy.effort_limit[observation_index])
                                         if action_index is not None else None),
            "kp_nm_per_rad": math.degrees(kp), "kd_nm_per_rad_s": math.degrees(kd),
            "stock_kp_nm_per_rad": math.degrees(stock_kp), "stock_kd_nm_per_rad_s": math.degrees(stock_kd),
            "upstream_default_rad": float(policy.default_q[observation_index]) if observation_index is not None else None,
            "initial_position_rad": initial[name], "posture_target_rad": reference[name],
        }
    if not set(policy.joint_names) <= joints.keys() or set(joints) != set(reference):
        raise RuntimeError("An upstream or reference joint has no stock articulation counterpart")
    wrist_target = None
    if arm_mode == "carry":
        from g1_pose import ARM

        # The verified experiment-five IK target is fixed in torso coordinates.
        # FK from the same IK joint solution gives the reference independently of waist motion.
        wrist_target = np.stack([
            chain_poses(np.eye(4), [joints[f"{side}_{part}_joint"] for part in ARM],
                        [reference[f"{side}_{part}_joint"] for part in ARM])[-1][:3, 3]
            for side in SIDES
        ])
    return stage, reference, initial, mapping, wrist_target, scene


def ground_contacts(simulation, link_index):
    from pxr import PhysicsSchemaTools

    @lru_cache(None)
    def decode(value):
        return str(PhysicsSchemaTools.intToSdfPath(value))

    def read():
        headers, normals, _ = simulation.get_full_contact_report()
        active = np.zeros(len(link_index), dtype=bool)
        for header in headers:
            actor0, actor1 = decode(header.actor0), decode(header.actor1)
            collider0, collider1 = decode(header.collider0), decode(header.collider1)
            if GROUND in (actor0, collider0):
                other = actor1
            elif GROUND in (actor1, collider1):
                other = actor0
            else:
                continue
            for i in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data):
                impulse = normals[i].impulse
                if sum(component * component for component in impulse) > MIN_IMPULSE_NS ** 2:
                    active[link_index[other]] = True
                    break
        return active

    return read


def collect(stage, reference, initial, mapping, wrist_target, policy, command, physics_hz, closed_loop=False):
    import omni.physics.tensors as tensors

    dt = 1 / physics_hz
    stride = physics_hz // POLICY_HZ
    rows, policy_rows = [], []
    with manual_simulation(stage) as (simulation, stage_id):
        # First physics step establishes the tensor views, with the authored common stance.
        simulation.simulate(dt, 0.0)
        simulation.fetch_results()
        view = tensors.create_simulation_view("numpy", stage_id)
        robot = view.create_articulation_view(PELVIS)
        if robot.count != 1 or robot.shared_metatype.fixed_base:
            raise RuntimeError("Expected one free-base G1")
        names = tuple(robot.shared_metatype.dof_names)
        observe_indices = [names.index(name) for name in policy.joint_names]
        action_indices = [names.index(name) for name in policy.action_names]
        for i, name in enumerate(names):
            mapping[name]["physx_index"] = i
        paths = list(robot.link_paths[0])
        feet_paths = [f"{ROBOT}/{side}_ankle_roll_link" for side in SIDES]
        feet_indices = [paths.index(path) for path in feet_paths]
        feet = [view.create_rigid_contact_view(path, [GROUND]) for path in feet_paths]
        if any(foot.sensor_count != 1 or foot.filter_count != 1 for foot in feet):
            raise RuntimeError("Expected one ankle-ground tensor view per foot")
        wrists = [paths.index(f"{ROBOT}/{side}_wrist_yaw_link") for side in SIDES]
        torso = paths.index(f"{ROBOT}/torso_link")
        read_contacts = ground_contacts(simulation, {path: i for i, path in enumerate(paths)})
        dof_limits = robot.get_dof_limits()[0].copy()
        stiffness = robot.get_dof_stiffnesses()[0].copy()
        damping = robot.get_dof_dampings()[0].copy()
        effort = robot.get_dof_max_forces()[0].copy()
        np.testing.assert_allclose(stiffness, [mapping[name]["kp_nm_per_rad"] for name in names], rtol=1e-5)
        np.testing.assert_allclose(damping, [mapping[name]["kd_nm_per_rad_s"] for name in names], rtol=1e-5)
        np.testing.assert_allclose(effort, [mapping[name]["shared_stock_effort_limit_nm"] for name in names], rtol=1e-5)
        postural = np.array([reference[name] for name in names], dtype=np.float32)
        target = np.array([initial[name] for name in names], dtype=np.float32)
        np.testing.assert_allclose(dof_limits, [mapping[name]["usd_limit_rad"] for name in names], atol=1e-6)
        if np.any(np.abs(target - np.clip(target, *dof_limits.T)) > 1e-6):
            raise ValueError("Initial stance has joints outside the stock range")
        robot_index = np.array([0], dtype=np.int32)
        current_command = np.zeros(3)
        expected_mass = float(robot.get_masses()[0].sum())
        termination = "completed"
        stop_time = command.stop_s
        run_end = command.duration_s
        navigator = None
        moving_navigation = closed_loop and np.any(command.axis)
        if moving_navigation:
            stop_time = None
            nav_deadline = START_S + 2.5 * (command.stop_s - START_S) + 6.0
            # Allow the rate-limited timeout brake as well as the stop window.
            run_end = nav_deadline + 1.0 + STOP_OBSERVATION_S
        max_steps = math.ceil(run_end * physics_hz) if moving_navigation else round(run_end * physics_hz)
        for step in range(max_steps):
            if step:
                if moving_navigation and stop_time is not None and step >= round(
                    (stop_time + STOP_OBSERVATION_S) * physics_hz
                ):
                    break
                if not step % stride:
                    time_s = step * dt
                    base = robot.get_root_transforms()[0]
                    root_orientation = Rotation.from_quat(base[3:])
                    velocity = robot.get_root_velocities()[0]
                    omega = root_orientation.inv().apply(velocity[3:])
                    if not moving_navigation:
                        current_command = command.at(time_s)
                    elif time_s >= command.start_s:
                        if navigator is None:
                            origin = base[:2].copy()
                            navigator = Navigator(origin, origin + command.axis[:2] * command.magnitude,
                                                  command.axis[2] * command.magnitude, command.speed,
                                                  turn_only=bool(command.axis[2]), dt=stride * dt)
                        if time_s >= nav_deadline and stop_time is None and not navigator.braking:
                            navigator.braking = True
                            termination = "navigation_timeout"
                        current_command = navigator.update(base[:2], yaw_from_xyzw(base[3:]),
                                                           velocity[:2], velocity[5])
                        if navigator.finished and stop_time is None:
                            stop_time = time_s
                    q = robot.get_dof_positions()[0, observe_indices].copy()
                    dq = robot.get_dof_velocities()[0, observe_indices].copy()
                    frame = policy.step(q, dq, base[3:], omega, current_command, time_s)
                    requested = postural.copy()
                    requested[action_indices] = frame.target
                    target = np.clip(requested, *dof_limits.T)
                    robot.set_dof_position_targets(target[None, :], robot_index)
                    policy_rows.append(dict(
                        time_s=time_s, mode=frame.mode, observation=frame.observation.copy(),
                        raw_action=frame.raw_action.copy(), requested_target_rad=requested,
                        applied_target_rad=target, command=current_command, qpos_rad=q, qvel_rad_s=dq,
                        base_quat_xyzw=base[3:].copy(), omega_body_rad_s=omega,
                    ))
                simulation.simulate(dt, step * dt)
                simulation.fetch_results()
            base = robot.get_root_transforms()[0].copy()
            velocity = robot.get_root_velocities()[0].copy()
            links = robot.get_link_transforms()[0]
            contacts = read_contacts()
            foot_force = np.array([foot.get_normal_contact_force_matrix(dt)[0, 0, 2] for foot in feet])
            driven = robot.get_dof_position_targets()[0].copy()
            if np.max(np.abs(driven - target)) > 1e-6:
                raise RuntimeError("Applied PhysX position target differs from the held drive target")
            unexpected = contacts.copy()
            unexpected[feet_indices] = False
            rows.append(dict(
                time_s=(step + 1) * dt, command=current_command, root_pos_m=base[:3], root_quat_xyzw=base[3:],
                root_lin_vel_mps=velocity[:3], root_ang_vel_rad_s=velocity[3:],
                qpos_rad=robot.get_dof_positions()[0].copy(), qvel_rad_s=robot.get_dof_velocities()[0].copy(),
                drive_target_rad=driven, projected_joint_force_nm=robot.get_dof_projected_joint_forces()[0].copy(),
                foot_normal_n=np.maximum(0.0, foot_force), foot_pos_m=links[feet_indices, :3].copy(),
                ground_contact_links=contacts, unexpected_ground_contact=unexpected.any(),
            ))
            if wrist_target is not None:
                wrist_measured = Rotation.from_quat(links[torso, 3:]).inv().apply(
                    links[wrists, :3] - links[torso, :3])
                rows[-1].update(wrist_pos_torso_m=wrist_measured, wrist_target_torso_m=wrist_target)
            if base[2] < 0.45 or Rotation.from_quat(base[3:]).as_matrix()[2, 2] < np.sqrt(0.5):
                termination = "fell"
                break
        del feet, robot, view

    def arrays(samples):
        values = {name: np.asarray([row[name] for row in samples]) for name in samples[0]} if samples else {}
        if not all(np.isfinite(value).all() for value in values.values() if value.dtype.kind == "f"):
            raise ValueError("Simulation produced a nonfinite sample")
        return values

    result = {
        "joint_names": names, "link_names": [path[len(ROBOT) + 1:] for path in paths],
        "termination_reason": termination, "robot_mass_kg": expected_mass,
    }
    if closed_loop:
        result["navigation"] = {
            "revision": NAVIGATION_REVISION,
            "settings": NAVIGATION_SETTINGS,
            "capture_reached": bool(navigator is not None and termination == "completed" and navigator.finished),
            "start_xy_m": navigator.start_xy.tolist() if navigator is not None else None,
            "goal_xy_m": navigator.goal_xy.tolist() if navigator is not None else None,
            "goal_yaw_rad": navigator.goal_yaw if navigator is not None else 0.0,
            "deadline_s": nav_deadline if moving_navigation else None,
        }
        result["navigation_stop_s"] = stop_time if stop_time is not None else rows[-1]["time_s"]
    return arrays(rows), arrays(policy_rows), result


def run(app, args, policy_name, arm_mode, task, heading_deg, shoulder_offset_deg, output):
    print(f"PhysX {policy_name}, {arm_mode}, {task} ({args.physics_hz} Hz) -> {output}", flush=True)
    started = perf_counter()
    policy = load_policy(policy_name, args.weights_dir)
    command = Command.for_task(task, args.distance_m, args.physics_hz)
    stage, reference, initial, mapping, wrists, scene = configure_scene(
        app, args.physics_hz, arm_mode, heading_deg, shoulder_offset_deg, policy,
    )
    closed_loop = getattr(args, "closed_loop", False)
    trace, policy_trace, result = collect(
        stage, reference, initial, mapping, wrists, policy, command, args.physics_hz, closed_loop,
    )
    stop_s = result.pop("navigation_stop_s", command.stop_s)
    if closed_loop:
        import carb.settings

        result["navigation"]["physics_worker_threads"] = carb.settings.get_settings().get(PHYSX_WORKER_SETTING)
        result["navigation"]["trial_through_collect_wall_s"] = perf_counter() - started
    result.update(
        scene, policy=policy_name, arm_mode=arm_mode, task=task,
        physics_hz=args.physics_hz, control_hz=POLICY_HZ, time_step_s=1 / args.physics_hz,
        command_start_s=command.start_s, stop_start_s=stop_s, command_end_s=stop_s,
        nominal_duration_s=(stop_s + STOP_OBSERVATION_S if closed_loop and task != "stand" else command.duration_s),
        command_ramp_s=None if closed_loop else RAMP_S, speed=command.speed,
        distance_m=command.magnitude if task in DISTANCE else None,
        angle_rad=command.magnitude if task.startswith("turn_") else None,
        initial_heading_deg=heading_deg, task_heading_rad=0.0, shoulder_offset_deg=shoulder_offset_deg,
        command_frame="base horizontal heading, vx/vy in m/s and yaw rate in rad/s",
        coordinate_system="USD world X forward, Y left, Z up; xyzw quaternions; angles in radians",
        trace_convention="feedback after physics; command and drive target held until next policy tick",
        isaac_sim=version("isaacsim-app"), kit_experience=experience_name(), backend="PhysX CPU",
        asset=G1.relative_to(ROOT).as_posix(), gravity_m_s2=9.81, seed=0, random_sampling=False,
        floor_size_m=[16.0, 16.0], floor_static_friction=0.8, floor_dynamic_friction=0.7,
        robot_ground_contact_min_impulse_ns=MIN_IMPULSE_NS,
        weight_sha256={path.name: WEIGHTS[path.name][1] for path in policy.weight_paths.values()},
        policy_action_joint_names=list(policy.action_names), policy_observation_joint_names=list(policy.joint_names),
        hold_reference=HOLD_REFERENCE.relative_to(ROOT).as_posix() if arm_mode == "carry" else None,
        samples=len(trace["time_s"]), policy_samples=len(policy_trace.get("time_s", ())),
    )
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "trace.npz", **trace)
    np.savez_compressed(output / "policy_trace.npz", **policy_trace)
    for name, record in (("run.json", result), ("joint_map.json", mapping)):
        (output / name).write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with np.load(output / "trace.npz", allow_pickle=False) as readback:
        np.testing.assert_array_equal(readback["time_s"], trace["time_s"])
        np.testing.assert_array_equal(readback["drive_target_rad"], trace["drive_target_rad"])
    with np.load(output / "policy_trace.npz", allow_pickle=False) as readback:
        for key in ("time_s", "raw_action", "applied_target_rad"):
            if key in policy_trace:
                np.testing.assert_array_equal(readback[key], policy_trace[key])
    print(f"{result['termination_reason']} at {trace['time_s'][-1]:.3f} s, {result['policy_samples']} policy updates",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, choices=(*POLICIES, "both"))
    parser.add_argument("--arm", required=True, choices=(*ARM_MODES, "both"))
    parser.add_argument("--task", required=True, choices=TASKS, nargs="+")
    parser.add_argument("--distance-m", type=float, help="Override positive translation target distance in metres")
    parser.add_argument("--physics-hz", type=int, choices=(200, 400, 600), default=200)
    parser.add_argument("--heading-deg", type=float, default=0.0)
    parser.add_argument("--shoulder-offset-deg", type=float, default=0.0)
    parser.add_argument("--disturbance-grid", action="store_true", help="Run the four heading/shoulder ±2° combinations")
    parser.add_argument("--closed-loop", action="store_true", help="Use world pose feedback with NVIDIA WBC")
    parser.add_argument("--physx-workers", type=int, help="Set CPU PhysX worker threads for this session")
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.closed_loop and args.policy != "wbc":
        parser.error("--closed-loop requires --policy wbc")
    if args.physx_workers is not None and args.physx_workers < 0:
        parser.error("--physx-workers must be nonnegative")
    if args.distance_m is not None and (not math.isfinite(args.distance_m) or args.distance_m <= 0
                                       or any(task not in DISTANCE and task != "stand" for task in args.task)):
        parser.error("--distance-m requires a positive finite translation distance")
    if not all(math.isfinite(value) for value in (args.heading_deg, args.shoulder_offset_deg)):
        parser.error("Initial offsets must be finite")
    if len(set(args.task)) != len(args.task):
        parser.error("Specify each task only once")
    if args.disturbance_grid and (args.heading_deg or args.shoulder_offset_deg):
        parser.error("The four-case disturbance grid cannot be combined with a manually set initial offset")
    policies = POLICIES if args.policy == "both" else (args.policy,)
    arms = ARM_MODES if args.arm == "both" else (args.arm,)
    offsets = tuple(product((-2, 2), repeat=2)) if args.disturbance_grid else [(args.heading_deg, args.shoulder_offset_deg)]
    cases = [(policy, arm, task, heading, shoulder)
             for policy, arm, task, (heading, shoulder) in product(policies, arms, args.task, offsets)]
    outputs = []
    for policy, arm, task, heading, shoulder in cases:
        directory = args.output_dir
        if len(cases) > 1:
            directory /= f"{policy}_{arm}_{task}"
        if args.disturbance_grid:
            directory /= f"heading_{heading:+d}_shoulder_{shoulder:+d}"
        outputs.append(directory)
    if any((output / "run.json").exists() or (output / "trace.npz").exists() for output in outputs):
        parser.error("Output directory already contains a recorded run")
    os.environ["ISAAC_ATTEMPT04_STANDARD_KIT"] = "1"
    with simulation_app() as app:
        settings = None
        if args.physx_workers is not None:
            import carb.settings

            settings = carb.settings.get_settings()
            previous_workers = settings.get(PHYSX_WORKER_SETTING)
            app.set_setting(PHYSX_WORKER_SETTING, args.physx_workers)
        try:
            for case, output in zip(cases, outputs):
                run(app, args, *case, output)
        finally:
            if settings is not None:
                if previous_workers is None:
                    settings.destroy_item(PHYSX_WORKER_SETTING)
                else:
                    app.set_setting(PHYSX_WORKER_SETTING, previous_workers)


if __name__ == "__main__":
    main()
