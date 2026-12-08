"""Generate one-step G1 references from the stock stance or a carry hold."""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.extend(str(SCRIPTS / f"attempt_0{i}") for i in (4, 3, 1))
from g1_pose import G1Pose, chain_poses
from replay import apply_robot_pose
from standing import G1, standing_target

SIDES = ("left", "right")


def ease(value):
    x = np.clip(value, 0, 1)
    return x**3 * (10 + x * (-15 + 6 * x))


def model():
    stage = Usd.Stage.CreateInMemory()
    robot = G1Pose(stage, G1)
    asset = stage.GetPrimAtPath(robot.asset_path)
    asset.GetVariantSet("Physics").SetVariantSelection("PhysX")
    mass_records = []
    for prim in Usd.PrimRange(asset, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.MassAPI):
            api = UsdPhysics.MassAPI(prim)
            mass = float(api.GetMassAttr().Get())
            center = np.asarray(api.GetCenterOfMassAttr().Get(), dtype=float)
            if mass > 0 and np.isfinite(center).all():
                mass_records.append((prim, mass, np.r_[center, 1.0]))
    return robot, mass_records


def state(robot, masses, base, feet, stance):
    joints = dict(stance)
    ankles = []
    for side, target in zip(SIDES, feet):
        leg = robot.legs[side]
        q = robot._leg_angles(side, tuple(np.round(target - base, 6)))
        joints.update((j.name, float(a)) for j, a in zip(leg, q))
        ankles.append(base + chain_poses(np.eye(4), leg, q)[-1][:3, 3])
    apply_robot_pose(robot, base, 0.0, joints, Usd.TimeCode.Default())
    cache = UsdGeom.XformCache()
    com = np.average([center @ np.asarray(cache.GetLocalToWorldTransform(prim))
                      for prim, _, center in masses], axis=0,
                     weights=[mass for _, mass, _ in masses])[:3]
    return joints, np.asarray(ankles), com


def make_step(carry=None, profile="quick", support_y=None, early_recenter=None):
    robot, masses = model()
    degrees, height = standing_target()
    stance = {name: float(np.deg2rad(value)) for name, value in degrees.items()}
    base = np.array([0., 0., height])
    carried_mass = 0.0
    load_offset = np.zeros(2)
    if carry is not None:
        lowered = next(frame for frame in carry["keyframes"] if frame["phase"] == "lower")
        stance = lowered["joint_angle_rad"].copy()
        carried_mass = 0.5
        load_offset = np.asarray(carry["payload_origin_xyz_m"][:2], dtype=float)
    start_feet = np.array([base + chain_poses(np.eye(4), leg, [stance[j.name] for j in leg])[-1][:3, 3]
                           for leg in (robot.legs[side] for side in SIDES)])
    narrow_stance = profile == "narrow"
    if narrow_stance:
        start_feet[:, 1] = (0.075, -0.075)
        stance, _, _ = state(robot, masses, base, start_feet, stance)
    _, _, start_com = state(robot, masses, base, start_feet, stance)
    total_mass = sum(m for _, m, _ in masses)
    combined_mass = total_mass + carried_mass
    start_com[:2] = (total_mass * start_com[:2] + carried_mass * (base[:2] + load_offset)) / combined_mass
    if profile == "slow":
        transfer_s, swing_s, touchdown_s, recenter_s, supported_y, swing_height = (
            3.0, 1.8, 0.35, 2.4, start_feet[0, 1], 0.030
        )
    else:
        transfer_s, swing_s, touchdown_s, recenter_s, supported_y, swing_height = (
            2.3, 0.6, 0.1, 1.1, 0.102, 0.025
        )
    foot_height_feedback = profile == "inward_feedback"
    inward_step = profile in ("inward", "inward_feedback") or narrow_stance
    feedback = profile in ("balanced", "crouch") or inward_step
    crouch_landing = profile == "crouch"
    capture_landing = profile in ("capture", "balanced", "crouch") or inward_step
    if crouch_landing:
        recenter_s = 0.85
    if inward_step:
        swing_s, swing_height, recenter_s = 0.45, 0.019, 0.90
    step_xy = np.array([0.030, 0.065]) if inward_step else np.array([0.060, 0.0])
    if narrow_stance:
        transfer_s, swing_s, recenter_s, supported_y = 2.15, 0.50, 1.40, 0.065
        swing_height = 0.016
        step_xy = np.array([0.045, 0.015])
    if support_y is not None:
        supported_y = support_y
    swing_start = 1.0 + transfer_s
    touchdown = swing_start + swing_s
    recenter = touchdown + touchdown_s if not capture_landing else touchdown
    stable = recenter + recenter_s
    unload_start = swing_start if not capture_landing else swing_start - 0.35
    phases = {0.: "stand", 1.: "transfer", swing_start: "swing", touchdown: "touchdown",
              recenter: "recenter", stable: "standing", stable + 0.65: "end"}
    if capture_landing:
        phases[unload_start] = "unload"
    phase_times = sorted((round(t, 9), label) for t, label in phases.items())
    start_phase, labels = tuple(zip(*phase_times))
    last = start_phase[-1]
    rows = []
    foot_errors = []
    for t in np.unique(np.round(np.r_[np.linspace(0., last, 93), start_phase], 9)):
        phase = int(np.searchsorted(start_phase, t, side="right") - 1)
        transfer = ease((t - 1.0) / transfer_s)
        swing = (t - swing_start) / swing_s
        land = ease((t - recenter) / recenter_s)
        unload = transfer * (1 - land)
        if capture_landing:
            # Start moving the mass back toward the future double support before the
            # swing foot touches. A small vertical drive preload holds the landing.
            center_early = ease((t - (swing_start + 0.25 * swing_s)) / (0.75 * swing_s))
            early_weight = 0.21 if crouch_landing else (0.17 if feedback else 0.26)
            if narrow_stance:
                early_weight = 0.13
            elif inward_step:
                early_weight = 0.28
            if early_recenter is not None:
                early_weight = early_recenter
            unload *= 1 - early_weight * center_early
        feet = start_feet.copy()
        feet[1, :2] += step_xy * ease(swing)
        feet[1, 2] += swing_height * np.sin(np.pi * np.clip(swing, 0., 1.)) ** 2
        if capture_landing:
            toe_clearance = 0.003 * ease((t - unload_start) / 0.14)
            descending = ease((t - (touchdown - 0.12)) / 0.12)
            feet[1, 2] += toe_clearance * (1 - descending)
            preload = 0.010 if crouch_landing else (0.004 if feedback else 0.012)
            if inward_step:
                preload = 0.003
            feet[1, 2] -= preload * descending * (1 - land)
        desired = start_com[:2] * (1 - unload) + np.array([0.030, supported_y]) * unload
        desired += 0.5 * step_xy * land
        crouch = 0.0
        if crouch_landing:
            settle_start = touchdown - 0.20
            settle_end = recenter + 0.50
            crouch = 0.041 * ease((t - settle_start) / 0.23) * (1 - ease((t - settle_end) / 0.70))
        base = np.r_[desired - start_com[:2], height - 0.008 * unload - crouch]
        for _ in range(4):
            targets, ankle, com = state(robot, masses, base, feet, stance)
            combined = (total_mass * com[:2] + carried_mass * (base[:2] + load_offset)) / combined_mass
            base[:2] += desired - combined
        targets, ankle, _ = state(robot, masses, base, feet, stance)
        foot_errors.append(float(np.max(np.linalg.norm(ankle - feet, axis=-1))))
        if t == 0:
            targets = stance
        rows.append(dict(time_s=round(float(t), 9), phase=labels[phase],
                         joint_angle_rad=targets,
                         planned_support=["left"] if unload_start - 1e-9 <= t < recenter - 1e-9 else list(SIDES),
                         base_target_xyz_m=base.tolist(), base_target_quaternion_xyzw=[0., 0., 0., 1.],
                         foot_target_xyz_m=feet.tolist()))
    motion = dict(pelvis_z_m=height, keyframes=rows)
    if feedback:
        motion["step_balance"] = {"roll_gain": 1.15, "roll_rate_gain_s": 0.16, "max_trim_rad": 0.055,
                                  "active_phases": ["transfer", "unload", "swing", "recenter", "standing"]}
    if crouch_landing or inward_step:
        motion["step_balance"].update(roll_gain=1.10, roll_rate_gain_s=0.04, max_trim_rad=0.044,
                                      active_phases=["unload", "swing", "recenter", "standing"])
    if foot_height_feedback:
        motion["step_balance"].update(lateral_error_gain_rad_m=0.55, lateral_rate_gain_rad_s_m=0.13,
                                      land_height_gain_rad_per_m=14.0, land_max_knee_trim_rad=0.14)
    if narrow_stance:
        motion["step_balance"].update(roll_gain=0.5, roll_rate_gain_s=0.03, max_trim_rad=0.026)
    return motion, dict(
        robot_mass_from_asset_kg=total_mass, standing_com_m=start_com.tolist(),
        standing_ankle_xyz_m=start_feet.tolist(), sample_count=len(rows),
        max_kinematic_ankle_error_m=max(foot_errors),
        nominal_peak_pelvis_shift_m=max(abs(row["base_target_xyz_m"][1]) for row in rows),
        swing_lift_m=swing_height, step_delta_xy_m=step_xy.tolist(), planned_support_com_y_m=supported_y,
        plan="Advance the right foot after shifting toward the left sole.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--carry-base", type=Path)
    parser.add_argument("--step-base", type=Path, help="splice a saved unloaded step into --carry-base")
    parser.add_argument("--support-y-m", type=float, help="nominal combined COM Y during single support")
    parser.add_argument("--early-recenter", type=float, help="fraction of lateral recentering during swing")
    parser.add_argument("--profile", choices=("slow", "quick", "capture", "balanced", "crouch", "inward",
                                             "inward_feedback", "narrow"), default="narrow")
    args = parser.parse_args()
    if args.support_y_m is not None and not np.isfinite(args.support_y_m):
        parser.error("--support-y-m must be finite")
    if args.early_recenter is not None and not 0 <= args.early_recenter <= 1:
        parser.error("--early-recenter must be between zero and one")
    carry = json.loads(args.carry_base.read_text(encoding="utf-8")) if args.carry_base else None
    if args.step_base is not None:
        if carry is None:
            parser.error("--step-base requires --carry-base")
        motion = json.loads(args.step_base.read_text(encoding="utf-8"))
        start, end = (np.asarray(motion["keyframes"][i]["foot_target_xyz_m"]) for i in (0, -1))
        swing_lift = max(frame["foot_target_xyz_m"][1][2] for frame in motion["keyframes"]) - start[1, 2]
        report = dict(source_step=str(args.step_base), step_delta_xy_m=(end[1] - start[1])[:2].tolist(),
                      swing_lift_m=float(swing_lift))
    else:
        motion, report = make_step(carry, args.profile, args.support_y_m, args.early_recenter)
    if carry is not None:
        motion = apply_step_to_carry(carry, motion, report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(motion, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def apply_step_to_carry(target, step, report):
    original = target["keyframes"]
    carry = copy.deepcopy(target)
    carry_setup_end = next(i for i, frame in enumerate(original) if frame["phase"] == "lower")
    start = original[carry_setup_end]["time_s"]
    local_frames = step["keyframes"]
    offset = local_frames[-1]["time_s"]
    static_feet = local_frames[0]["foot_target_xyz_m"]
    def leg_angles(frame):
        return {name: value for name, value in frame["joint_angle_rad"].items()
                if any(token in name for token in ("_hip_", "_knee_", "_ankle_"))}

    initial_legs = leg_angles(local_frames[0])
    result = [dict(frame, foot_target_xyz_m=static_feet,
                   joint_angle_rad={**frame["joint_angle_rad"], **initial_legs})
              for frame in original[:carry_setup_end]]
    original_hold = original[carry_setup_end]
    hold_angles = original_hold["joint_angle_rad"]
    final_leg = {}
    for sample in local_frames:
        leg_targets = leg_angles(sample)
        phase = sample["phase"]
        result.append(dict(sample, time_s=round(start + sample["time_s"], 9),
                           phase="carry_step_" + phase, payload_lift_m=0.05,
                           joint_angle_rad={**hold_angles, **leg_targets}))
        final_leg = leg_targets

    suffix = dict(base_target_xyz_m=local_frames[-1]["base_target_xyz_m"],
                  base_target_quaternion_xyzw=local_frames[-1]["base_target_quaternion_xyzw"],
                  foot_target_xyz_m=local_frames[-1]["foot_target_xyz_m"],
                  planned_support=["left", "right"])
    # Use the end of the step as the settled start of lowering. Add the original
    # timed descent and release with the new foot support fixed.
    result[-1]["phase"] = "lower"
    result.extend(dict(frame, **suffix, time_s=round(frame["time_s"] + offset, 9),
                       joint_angle_rad={**frame["joint_angle_rad"], **final_leg})
                  for frame in original[carry_setup_end + 1:])
    carry["keyframes"] = result
    if "step_balance" in step:
        carry["step_balance"] = step["step_balance"]
    carry["step_reference"] = {"delta_xy_m": report["step_delta_xy_m"], "lift_m": report["swing_lift_m"],
                               "swing_foot": "right"}
    return carry

if __name__ == "__main__":
    main()
