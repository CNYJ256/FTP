"""Adjust index angles on the short predock while preserving seated grasp and wrist poses."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution

from grasp import Course, Experiment, GraspCheck, ROLES, SIDES
from g1_pose import axis_matrix, chain_poses
from grasp_followup import DATA_DIR, Hand
from grasp_followup_check import check
from motion import ease


def envelope(seconds, role):
    delta = 0.10 if role == "Follow" else 0.
    return ease(seconds, 0.98 + delta, 1.35 + delta) * (1 - ease(seconds, 1.55 + delta, 1.76 + delta))


def _case(robot, raw_angles, name_list, model, root, yaw, center, carton_yaw):
    named = dict(zip(name_list, raw_angles))
    torso = chain_poses(np.eye(4), robot.waist, [named[j.name] for j in robot.waist])[-1]
    limb = robot.arms[model.side]
    wrist = chain_poses(torso, limb, [named[j.name] for j in limb])[-1]
    root_rotation = axis_matrix(2, np.deg2rad(yaw))[:3, :3]
    inverse = axis_matrix(2, -np.deg2rad(carton_yaw))[:3, :3]
    origin = inverse @ (root_rotation @ wrist[:3, 3] + root - center)
    rotation = inverse @ root_rotation @ wrist[:3, :3]
    fingers = np.asarray([named[j.name] for j in model.finger_joints])
    return origin, rotation, fingers


def calibrate(path, destination, output):
    experiment = Experiment()
    course = Course(experiment.floor.box_size)
    checker = GraspCheck(experiment.geometry)
    models = {side: Hand(experiment, course, checker, side) for side in SIDES}
    with np.load(path, allow_pickle=False) as src:
        data = dict(src)
    names = list(data["joint_name"])
    time = data["time_s"]
    roles = list(data["role"])
    indices = np.unique(np.argmin(abs(time[:, None] - np.arange(1.10, 1.90, 1 / 30)[None, :]), axis=0))
    calibration = {}
    for side, model in models.items():
        side_indices = [m for m, visual in enumerate(model.meshes) if visual.zone in ("index_0", "index_1")]
        if len(side_indices) != 2 or [j.name.rsplit("_", 2)[0] for j in model.finger_joints[:2]] != [
                f"{side}_hand_index", f"{side}_hand_index"]:
            raise ValueError("Unexpected G1 index joints.")
        bounds = np.asarray([j.limits for j in model.finger_joints[:2]]).T
        cases = []
        sign = 1. if side == "right" else -1.
        for role in roles:
            r = roles.index(role)
            for idx in indices:
                stamp = time[idx]
                ramp = envelope(stamp, role)
                if ramp <= 0:
                    continue
                pose = _case(experiment.robots[role], data["joint_angle_rad"][idx, r], names, model,
                             data["root_xyz_m"][idx, r], data["root_yaw_deg"][idx, r],
                             data["carton_xyz_m"][idx], data["carton_yaw_deg"][idx])
                cases.append((role, stamp, sign * ramp, *pose))

        def loss(delta):
            error = 0.
            for role, stamp, ramp, xyz, rotation, fingers in cases:
                adjusted = fingers.copy()
                adjusted[:2] = np.clip(adjusted[:2] + ramp * delta, *bounds)
                matrices = model.transforms(xyz, rotation, adjusted)
                selected = [model.meshes[i] for i in side_indices]
                # Robot roles differ in stage path and box end. The local visual model is shared.
                poses = [replace(visual.entry[-1], name=visual.entry[-1].name.replace("Lead/", role + "/"))
                         .pose(matrices[i][:3, :3], matrices[i][:3, 3]) for i, visual in zip(side_indices, selected)]
                result = checker.hand(poses, role, side, contact=course.handle_contact(stamp, role), hold=False,
                                      hand_error_m=0)
                clearance = result["unexpected"]["distance_m"]
                error += max(0., .0008 - clearance) ** 2
            return error + 5e-8 * float(delta @ delta)

        trial = differential_evolution(loss, ((-.60, .60), (-.80, .80)), seed=313, popsize=5,
                                       maxiter=35, polish=True, tol=.001, x0=np.zeros(2))
        corrected = list(trial.x)
        calibration[side] = {"add_in_right_sign_rad": corrected, "screened_frames": len(cases),
                             "loss": float(trial.fun), "unmodified_loss": float(loss(np.zeros(2)))}
        which = [names.index(j.name) for j in model.finger_joints[:2]]
        for r, role in enumerate(roles):
            ramp = sign * np.asarray([envelope(t, role) for t in time])[:, None]
            data["joint_angle_rad"][:, r, which] = np.clip(data["joint_angle_rad"][:, r, which] + ramp * trial.x,
                                                          *bounds)
        print(f"{side}: {corrected}, objective {trial.fun:.3g}", flush=True)
    data["index_predock_deltas_right_sign_rad"] = [calibration[side]["add_in_right_sign_rad"] for side in data["side"]]
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **data)
    result = check(destination, 1., True)
    result["source_before_adjustment"] = path.name
    result["gains"] = calibration
    result["scope"] = "Only index joints are adjusted during approach. Reads back every stored pose."
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Readback {result['passed']}/{result['samples']} passed. Saved {output}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--samples", type=Path, default=DATA_DIR / "grasp_followup_short_adjusted.npz")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "grasp_followup_short_adjusted.json")
    args = parser.parse_args()
    calibrate(args.source, args.samples, args.output)


if __name__ == "__main__":
    main()
