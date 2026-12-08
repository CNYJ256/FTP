"""Refine the carry-step landing grip, lower and release without changing leg targets."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from grasp import SIDES, arm_ik, chain_poses, make_robot, values
from step import ease


def release_frames(frames, start):
    """Insert two wrist clearance waypoints before the original finger extension."""
    index = next(i for i, frame in enumerate(frames) if frame["time_s"] == start)
    following = frames[index + 1]
    if following["time_s"] <= start + 0.14:
        raise ValueError("Release adjustment expects the original wrap opening sequence")
    frames[index + 1:index + 1] = [
        dict(frames[index], time_s=start + offset, joint_angle_rad=frames[index]["joint_angle_rad"].copy())
        for offset in (0.07, 0.14)
    ]


def adjust(target, preload_rad, outer_m, down_m):
    frames = target["keyframes"]
    phases = {}
    for frame in frames:
        phases.setdefault(frame["phase"], frame["time_s"])
    touchdown = phases["carry_step_recenter"]
    land, opening = (phases[name] for name in ("land", "open"))
    release_frames(frames, opening)
    preload = PchipInterpolator([touchdown - 0.17, touchdown - 0.08, touchdown + 0.13, touchdown + 0.35],
                                 [0., preload_rad, preload_rad, 0.], extrapolate=False)
    outward = PchipInterpolator([land - 0.15, land - 0.07, opening + 0.18, phases["withdraw"]],
                                 [0., outer_m, outer_m, 0.], extrapolate=False)
    downward = PchipInterpolator([opening, opening + 0.07, opening + 0.14, opening + 0.60],
                                  [0., down_m, down_m, 0.], extrapolate=False)
    robot, _, _ = make_robot()
    for frame in frames:
        t = frame["time_s"]
        angles = frame["joint_angle_rad"]
        for side, sign in zip(SIDES, [1, -1]):
            if touchdown - 0.17 <= t <= touchdown + 0.35:
                angles[f"{side}_hand_thumb_1_joint"] += sign * float(preload(t))
            offset_y = -float(outward(t)) if side == "right" and land - 0.15 <= t < phases["withdraw"] else 0.0
            offset_z = -float(downward(t)) if side == "right" and opening <= t <= opening + 0.60 else 0.0
            if not (offset_y or offset_z):
                continue
            torso = chain_poses(np.eye(4), robot.waist, values(angles, robot.waist))[-1]
            arm = robot.arms[side]
            seed = np.asarray(values(angles, arm))
            wrist = chain_poses(torso, arm, seed)[-1]
            target_xyz = wrist[:3, 3] + (0., offset_y, offset_z)
            solved, position_error, rotation_error = arm_ik(torso, arm, seed, target_xyz, wrist[:3, :3], seed[1])
            if position_error > 0.001 or rotation_error > 0.5:
                raise ValueError(f"{side} wrist trim exceeds its IK tolerance at {t:.3f} s")
            angles.update((joint.name, float(q)) for joint, q in zip(arm, solved))
    target["step_grip_adjustment"] = dict(thumb_preload_rad=preload_rad, right_wrist_outward_m=outer_m,
                                          wrist_down_on_open_m=down_m)


def adjust_support_fingers(target, preload_rad, outer_m, down_m):
    """Preload the bearing fingers and clear the grounded fixture with the right wrist."""
    frames = target["keyframes"]
    phases = {}
    for frame in frames:
        phases.setdefault(frame["phase"], frame["time_s"])
    touchdown, lower, opening, withdraw = (phases[name] for name in ("carry_step_recenter", "lower", "open", "withdraw"))
    robot, _, _ = make_robot()
    arm = robot.arms["right"]
    for frame in frames:
        t = frame["time_s"]
        angles = frame["joint_angle_rad"]
        trim = preload_rad * ease((t - touchdown + 0.18) / 0.10) * (1 - ease((t - touchdown - 0.18) / 0.25))
        if trim:
            for side, sign in zip(SIDES, (-1, 1)):
                for digit in ("index", "middle"):
                    angles[f"{side}_hand_{digit}_0_joint"] += float(sign * trim)
        tail = 1 - ease((t - withdraw - 0.35) / 0.50)
        dy = -outer_m * ease((t - lower - 0.59) / 0.145) * tail
        dz = -down_m * ease((t - opening + 0.15) / 0.16) * tail
        if not (dy or dz):
            continue
        torso = chain_poses(np.eye(4), robot.waist, values(angles, robot.waist))[-1]
        seed = np.asarray(values(angles, arm))
        wrist = chain_poses(torso, arm, seed)[-1]
        position = wrist[:3, 3] + (0., dy, dz)
        solved, error_m, error_deg = arm_ik(torso, arm, seed, position, wrist[:3, :3])
        if error_m > 0.001 or error_deg > 0.5:
            raise ValueError(f"Right wrist trim exceeds its IK tolerance at {t:.3f} s")
        angles.update((joint.name, float(value)) for joint, value in zip(arm, solved))
    target["step_grip_adjustment"] = dict(bearing_finger_preload_rad=preload_rad, right_wrist_outward_m=outer_m,
                                          right_wrist_down_before_open_m=down_m)
    feedback = target.get("step_balance")
    if feedback is not None:
        phases = (*feedback["active_phases"], "lower", "land", "open", "withdraw", "released")
        feedback["active_phases"] = list(dict.fromkeys(phases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--digit", choices=("support", "thumb"), default="support")
    parser.add_argument("--preload-rad", type=float)
    parser.add_argument("--right-outward-m", type=float, default=0.006)
    parser.add_argument("--open-down-m", type=float, default=0.003)
    args = parser.parse_args()
    target = json.loads(args.source.read_text(encoding="utf-8"))
    if args.digit == "support":
        adjust_support_fingers(target, args.preload_rad if args.preload_rad is not None else 0.009,
                               args.right_outward_m, args.open_down_m)
    else:
        adjust(target, args.preload_rad if args.preload_rad is not None else 0.021,
               args.right_outward_m, args.open_down_m)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(target, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
