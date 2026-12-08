"""Run the pinned upstream MuJoCo deployment loops without their GUI."""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
from pathlib import Path
import runpy
import sys
import tempfile
from types import ModuleType
from unittest.mock import patch

import mujoco
import mujoco.viewer
import numpy as np
import torch
import yaml

from policies import ROOT, UNITREE_REF, WBC_REF, WEIGHTS_DIR, checked_weight, load_policy
from upstream_assets import (UNITREE_CONFIG, UNITREE_SCENE, UNITREE_SCRIPT, WBC_CONFIG, WBC_ROBOT, WBC_SCRIPT,
                             stage_upstream)


ORIGINAL_COMMAND = "python deploy/deploy_mujoco/deploy_mujoco.py g1.yaml"
FOOT_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")
# A 0.20 m/s command for 1.5 s requests 0.30 m after one second of standing.
FORWARD_BEGIN_S = 1.0
FORWARD_END_S = 2.5
WALK_END_S = 5.5


def command_for(task, time_s):
    if task == "short" and FORWARD_BEGIN_S <= round(time_s, 9) < FORWARD_END_S:
        return (0.20, 0.0, 0.0)
    return (0.0, 0.0, 0.0)


class UpstreamRun:
    """Replace viewer timing and keyboard events, leaving controller statements intact."""

    def __init__(self, name, task, policy, directory):
        self.name = name
        self.task = task
        self.policy = policy
        self.directory = directory
        self.end_s = WALK_END_S if task == "short" else 30.0
        self.rows = []
        self.first_failure = None
        self.first_modes = {}

    def launch(self, model, data):
        self.model = model
        self.data = data
        self.floor = model.geom("floor").id
        self.feet = [model.body(name).id for name in FOOT_NAMES]
        self.initial = model.qpos0[:3].copy()
        self.check_asset()
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exception_info):
        return False

    def is_running(self):
        return self.data.time + 1e-9 < self.end_s and self.first_failure is None

    def check_asset(self):
        joints = [self.model.joint(i).name for i in range(1, self.model.njnt)]
        actuators = [self.model.actuator(i).name for i in range(self.model.nu)]
        assert tuple(joints) == self.policy.joint_names
        assert joints == actuators
        self.adapter_qpos_columns = [self.model.jnt_qposadr[self.model.joint(name).id]
                                     for name in self.policy.joint_names]
        self.adapter_qvel_columns = [self.model.jnt_dofadr[self.model.joint(name).id]
                                     for name in self.policy.joint_names]
        np.testing.assert_allclose(self.model.jnt_axis[1:], self.policy.joint_axis, atol=1e-8)
        np.testing.assert_allclose(self.model.jnt_range[1:], self.policy.joint_limit, atol=1e-8)
        np.testing.assert_allclose(self.model.jnt_actfrcrange[1:, 1], self.policy.effort_limit, atol=1e-8)

    def floor_force(self):
        force = np.zeros(6)
        feet = np.zeros(2)
        other = []
        for i, contact in enumerate(self.data.contact):
            if self.floor not in contact.geom:
                continue
            geom = int(contact.geom[0] if contact.geom[1] == self.floor else contact.geom[1])
            body = int(self.model.geom_bodyid[geom])
            mujoco.mj_contactForce(self.model, self.data, i, force)
            vertical = float(abs(contact.frame.reshape(3, 3).T[2] @ force[:3]))
            if body in self.feet:
                feet[self.feet.index(body)] += vertical
            elif vertical > 1e-3:
                other.append(self.model.body(body).name)
        return feet, other

    def sync(self):
        # Stock loops call viewer.sync immediately after updating observation, action and target.
        variables = inspect.currentframe().f_back.f_locals
        time_s = self.data.time
        if self.name == "unitree":
            command = variables["cmd"]
            config = variables["config"]
            observation, action, target = (variables[key] for key in ("obs", "action", "target_dof_pos"))
            counter, mode = variables["counter"], "unitree"
        else:
            controller = variables["self"]
            command = controller.control_dict["loco_cmd"]
            config = controller.config
            observation, action, target = controller.obs, controller.action, controller.target_dof_pos
            counter = controller.counter
            mode = "balance" if np.linalg.norm(command) <= 0.05 else "walk"
        position = self.data.qpos[:3].copy()
        orientation = self.data.qpos[[4, 5, 6, 3]].copy()
        tilt_deg = float(np.rad2deg(np.arccos(np.clip(1 - 2 * (orientation[0] ** 2 + orientation[1] ** 2), -1, 1))))
        feet, nonfoot_floor = self.floor_force()
        if position[2] < 0.45:
            self.fail("pelvis_height_m", "pelvis", float(position[2]), 0.45)
        elif tilt_deg > 45.0:
            self.fail("base_tilt_deg", "pelvis", tilt_deg, 45.0)
        elif nonfoot_floor:
            self.fail("unintended_floor_contact", nonfoot_floor, True, False)
        if counter % config["control_decimation"] == 0:
            q = self.data.qpos[self.adapter_qpos_columns].copy()
            dq = self.data.qvel[self.adapter_qvel_columns].copy()
            omega = self.data.qvel[3:6].copy()
            reference = self.policy.step(q, dq, orientation, omega, command, counter * self.model.opt.timestep)
            diff = np.asarray([np.abs(a - b).max() for a, b in
                               zip((observation, action, target), (reference.observation, reference.raw_action,
                                                                 reference.target))])
            assert reference.mode == mode
            if mode not in self.first_modes:
                self.first_modes[mode] = len(self.rows)
            self.rows.append(dict(time_s=time_s, command_body=np.asarray(command).copy(),
                                  pelvis_position_m=position, pelvis_quaternion_xyzw=orientation,
                                  pelvis_velocity_world_m_s=self.data.qvel[:3].copy(),
                                  pelvis_omega_body_rad_s=omega, pelvis_tilt_deg=tilt_deg,
                                  upstream_joint_rad=q, upstream_joint_vel_rad_s=dq,
                                  upstream_observation=observation.copy(), upstream_action=action.copy(),
                                  upstream_target_rad=target.copy(), adapter_observation=reference.observation,
                                  adapter_action=reference.raw_action, adapter_target_rad=reference.target,
                                  upstream_pd_torque_command_nm=self.data.ctrl.copy(),
                                  upstream_actuator_torque_nm=self.data.qfrc_actuator[6:].copy(), foot_force_z_n=feet,
                                  policy_mode=mode, alignment_max_abs=diff))
        command[:] = command_for(self.task, time_s + self.model.opt.timestep)

    def fail(self, quantity, part, measured, threshold):
        self.first_failure = dict(time_s=float(self.data.time), quantity=quantity, part=part,
                                  measured=measured, threshold=threshold)

    def archive(self, upstream_hashes):
        self.directory.mkdir(parents=True, exist_ok=True)
        columns = {key: np.asarray([row[key] for row in self.rows]) for key in self.rows[0]}
        columns["joint_names"] = np.asarray(self.policy.joint_names)
        np.savez_compressed(self.directory / "trace.npz", **columns)
        first = {mode: {key: np.asarray(value).tolist() for key, value in self.rows[i].items()}
                 for mode, i in self.first_modes.items()}
        (self.directory / "first_cycle.json").write_text(json.dumps(first, indent=2) + "\n", encoding="utf-8")
        position = columns["pelvis_position_m"]
        times = columns["time_s"]
        movement_origin = self.initial
        origin_time_s = 0.0
        speed_rmse = None
        if self.task == "short" and (times >= FORWARD_BEGIN_S - 1e-9).any():
            origin_index = int(np.flatnonzero(times < FORWARD_BEGIN_S - 1e-9)[-1])
            movement_origin = position[origin_index]
            origin_time_s = float(times[origin_index])
            active = (times >= FORWARD_BEGIN_S - 1e-9) & (times < FORWARD_END_S - 1e-9)
            vx = columns["pelvis_velocity_world_m_s"][active, 0]
            speed_rmse = float(np.sqrt(np.mean((vx - 0.20)**2)))
        final_displacement = position[-1] - movement_origin
        tracked = times >= origin_time_s - 1e-9
        path_error = np.abs(position[:, 1] - movement_origin[1])
        end_rows = columns["time_s"] >= (self.end_s - 1 - 1e-9)
        stop_velocity = np.linalg.norm(columns["pelvis_velocity_world_m_s"][end_rows], axis=1)
        both_feet = (columns["foot_force_z_n"][end_rows] >= 10).all(axis=1)
        stop = dict(samples=int(end_rows.sum()), dual_support_fraction=float(both_feet.mean()) if len(both_feet) else None,
                    pelvis_velocity_max_m_s=float(stop_velocity.max()) if len(stop_velocity) else None)
        x_ok = abs(final_displacement[0] - 0.30) <= 0.1
        path_ok = bool(path_error[tracked].max() <= 0.15)
        alignment = columns["alignment_max_abs"].max(axis=0)
        passed = (self.first_failure is None and stop["samples"] >= 50 and stop["dual_support_fraction"] >= 0.95
                  and stop["pelvis_velocity_max_m_s"] <= 0.05 and (self.task != "short" or (x_ok and path_ok)))
        if self.first_failure is None and not passed:
            if stop["pelvis_velocity_max_m_s"] > 0.05:
                local_index = int(np.flatnonzero(stop_velocity > 0.05)[0])
                self.first_failure = dict(time_s=float(columns["time_s"][np.flatnonzero(end_rows)[local_index]]),
                                          quantity="pelvis_velocity_m_s", part="pelvis",
                                          measured=float(stop_velocity[local_index]), threshold=0.05)
            elif stop["dual_support_fraction"] < 0.95:
                self.fail("dual_support_fraction", list(FOOT_NAMES), stop["dual_support_fraction"], 0.95)
            elif not path_ok:
                index = int(np.flatnonzero(tracked & (path_error > 0.15))[0])
                self.first_failure = dict(time_s=float(columns["time_s"][index]), quantity="cross_track_m",
                                          part="pelvis", measured=float(path_error[index]), threshold=0.15)
            else:
                self.fail("final_forward_error_m", "pelvis", float(abs(final_displacement[0] - 0.30)), 0.10)
        result = {
            "controller": self.name, "task": self.task, "mujoco_version": mujoco.__version__,
            "upstream_ref": UNITREE_REF if self.name == "unitree" else WBC_REF,
            "upstream_files_sha256": upstream_hashes, "physics_dt_s": self.model.opt.timestep, "policy_hz": 50,
            "upstream_entry_point": ORIGINAL_COMMAND if self.name == "unitree" else f"python {WBC_SCRIPT}",
            "overlay": "Upstream loop with GUI, keyboard and wall-clock sleep replaced by deterministic simulation-time inputs. "
                       "Explicit local weight paths and CPU inference for the WBC; stock XML and PD.",
            "coordinates": "MuJoCo +X forward, +Y left, +Z up, xyzw quaternion, m, N, rad, s",
            "command_schedule": ([[0, 1, 0], [1, 2.5, 0.2], [2.5, 5.5, 0]] if self.task == "short" else [[0, 30, 0]]),
            "command_schedule_columns": ["start_s", "end_s", "vx_m_s"],
            "samples": len(self.rows), "duration_s": self.data.time,
            "alignment_max_abs_observation_action_target": alignment.tolist(), "alignment_pass": bool(alignment[1] <= 1e-5),
            "first_cycle_rows_by_mode": self.first_modes,
            "robot_mass_kg": float(mujoco.mj_getTotalmass(self.model)), "initial_pelvis_m": self.initial.tolist(),
            "initial_joint_rad": self.model.qpos0[7:].tolist(),
            "movement_origin_time_s": origin_time_s, "movement_origin_m": movement_origin.tolist(),
            "final_displacement_xyz_m": final_displacement.tolist(),
            "displacement_from_reset_xyz_m": (position[-1] - self.initial).tolist(),
            "forward_speed_rmse_m_s": speed_rmse, "cross_track_peak_m": float(path_error[tracked].max()),
            "minimum_pelvis_z_m": float(position[:, 2].min()), "maximum_base_tilt_deg": float(columns["pelvis_tilt_deg"].max()),
            "stop_last_1s": stop, "passed": bool(passed), "first_failure": self.first_failure,
        }
        (self.directory / "run.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: result[key] for key in ("controller", "task", "passed", "first_failure",
                                                        "final_displacement_xyz_m", "alignment_max_abs_observation_action_target")}))


def run_unitree(checkout, weights, replay):
    config = yaml.safe_load((checkout / UNITREE_CONFIG).read_text(encoding="utf-8"))
    config["policy_path"] = str(checked_weight("motion.pt", weights).resolve())
    config["xml_path"] = str(checkout / UNITREE_SCENE)
    config["cmd_init"] = list(command_for(replay.task, 0))
    overlay = (checkout / UNITREE_CONFIG).with_name("g1_attempt06_headless.yaml")
    overlay.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    suite_root = ModuleType("legged_gym")
    suite_root.LEGGED_GYM_ROOT_DIR = str(checkout)
    entry = checkout / UNITREE_SCRIPT
    with (patch.dict(sys.modules, {"legged_gym": suite_root}), patch.object(sys, "argv", [str(entry), overlay.name]),
          patch.object(mujoco.viewer, "launch_passive", replay.launch), patch("time.sleep", return_value=None)):
        runpy.run_path(str(entry), run_name="__main__")


def run_wbc(checkout, weights, replay):
    import onnxruntime as ort

    config = yaml.safe_load((checkout / WBC_CONFIG).read_text(encoding="utf-8"))
    config["policy_path"] = str(checked_weight("GR00T-WholeBodyControl-Balance.onnx", weights).resolve())
    config["walk_policy_path"] = str(checked_weight("GR00T-WholeBodyControl-Walk.onnx", weights).resolve())
    config["xml_path"] = str(checkout / WBC_ROBOT)
    config["cmd_init"] = list(command_for(replay.task, 0))
    overlay = checkout / "attempt06_headless"
    overlay.mkdir(exist_ok=True)
    (overlay / "g1_gear_wbc.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("upstream_gear_wbc", checkout / WBC_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    stub = ModuleType("pynput")
    stub.keyboard = None
    with patch.dict(sys.modules, {"pynput": stub}):
        spec.loader.exec_module(module)
    module.CONFIG_PATH = str(overlay)

    class HeadlessWbc(module.GearWbcController):
        def keyboard_listener(self, control_dict, config):
            pass

        def load_onnx_policy(self, path):
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            model = ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])
            inputs = model.get_inputs()[0].name

            def run_inference(tensor):
                return torch.from_numpy(model.run(None, {inputs: tensor.cpu().numpy()})[0])

            return run_inference

    with patch.object(mujoco.viewer, "launch_passive", replay.launch):
        HeadlessWbc(str(overlay)).run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=("unitree", "wbc", "all"), default="all")
    parser.add_argument("--task", choices=("stand", "short", "all"), default="all")
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "isaac_attempt06_upstream")
    parser.add_argument("--weights-dir", type=Path, default=WEIGHTS_DIR)
    parser.add_argument("--output", type=Path, default=ROOT / "data/attempt_06/upstream")
    args = parser.parse_args()
    controllers = ("unitree", "wbc") if args.controller == "all" else (args.controller,)
    tasks = ("stand", "short") if args.task == "all" else (args.task,)
    torch.set_num_threads(1)
    for name in controllers:
        checkout = args.cache.resolve() / name
        hashes = stage_upstream(name, checkout)
        run = run_unitree if name == "unitree" else run_wbc
        policy = load_policy(name, args.weights_dir)
        for task in tasks:
            policy.reset()
            replay = UpstreamRun(name, task, policy, args.output / name / task)
            run(checkout, args.weights_dir, replay)
            replay.archive(hashes)


if __name__ == "__main__":
    main()
