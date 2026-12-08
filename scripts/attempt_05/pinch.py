"""Sweep an opposing index/thumb pinch with the two Attempt 05 handle geometries."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from grasp import (BAR_HEIGHT, BAR_X, HALF_SPAN, LIFT, SIDES, WRIST_TOLERANCE_DEG, WRIST_TOLERANCE_M,
                   ROOT, Hand, arm_ik, box_parts, chain_poses, make_robot, pinch_target, standing_target,
                   sweep, values)


PRELOAD_DELTA_RAD = {"thumb": (0.100, -0.125), "index": (-0.055, 0.110)}


def reference(robot, physical, geometry, tilt_deg, preload_diagnostic=None, preload_scale=1.0):
    degrees, height = standing_target()
    standing = {name: float(np.deg2rad(angle)) for name, angle in degrees.items()}
    pelvis = np.eye(4)
    pelvis[2, 3] = height
    torso = chain_poses(pelvis, robot.waist, values(standing, robot.waist))[-1]
    tilt = Rotation.from_euler("y", tilt_deg, degrees=True).as_matrix()
    with np.load(ROOT / "data/attempt_04/accepted/reference_motion.npz", allow_pickle=False) as archive:
        sample = int(np.argmin(abs(archive["time_s"] - 87.5)))
        lead = archive["role"].tolist().index("Lead")
        seed = dict(zip(archive["joint_name"], archive["joint_angle_rad"][sample, lead]))

    waypoints = [
        (0., "settle", None, 0., False), (1., "approach", None, 0., False),
        (2.4, "approach", -.080, 0., False),
        *[(time, "approach", offset, 0., False)
          for time, offset in zip(np.linspace(2.5, 3.15, 9), np.linspace(-.072, -.008, 9))],
        (3.25, "close", 0., 0., False), (4.3, "close", 0., 0., True), (5.1, "lift", 0., 0., True),
        *[(time, "lift", 0., rise, True)
          for time, rise in zip(np.linspace(5.18, 5.82, 9), np.linspace(.005, .045, 9))],
        (5.9, "hold", 0., LIFT, True), (9.0, "lower", 0., LIFT, True),
        *[(time, "lower", 0., rise, True)
          for time, rise in zip(np.linspace(9.08, 9.72, 9), np.linspace(.045, .005, 9))],
        (9.8, "land", 0., 0., True), (10.3, "open", 0., 0., True),
        (11.55, "withdraw", 0., 0., False),
        *[(time, "withdraw", offset, 0., False)
          for time, offset in zip(np.linspace(11.635, 12.315, 9), np.linspace(-.008, -.072, 9))],
        (12.40, "withdraw", -.080, 0., False),
        (13.8, "released", None, 0., False), (14.4, "released", None, 0., False),
    ]
    preload = {}
    if preload_diagnostic == "thumb":
        # From frozen 4.8–5.1 s PhysX poses, both thumbs were still unlocked from the rods.
        waypoints.append((4.85, "close", 0., 0., True))
        waypoints.sort(key=lambda frame: frame[0])
        preload = {"joint_part": "thumb_2",
                   "time_s": [4.3, 4.85, 10.3, 11.55], "scale": [0., 1., 1., 0.]}
    elif preload_diagnostic == "index":
        # From frozen 5.9–8.95 s PhysX poses once the payload had shifted on the thumbs.
        preload = {"joint_part": "index_1",
                   "time_s": [5.1, 5.34, 9.64, 9.8], "scale": [0., 1., 1., 0.]}
    if preload:
        preload.update(amplitude_fraction=preload_scale)
        for side, delta in zip(SIDES, PRELOAD_DELTA_RAD[preload_diagnostic]):
            preload[f"{side}_rad"] = delta * preload_scale
    hands, wrists = {}, {}
    for side, y in zip(SIDES, (HALF_SPAN, -HALF_SPAN)):
        hand = hands[side] = Hand(robot, side, physical)
        offset, rotation, opened, closed = pinch_target(robot, hand)
        wrists[side] = (np.array((BAR_X, y, BAR_HEIGHT)) + tilt @ offset, tilt @ rotation, opened, closed)

    frames, failures = [], []
    for time, phase, x, lift, closed in waypoints:
        command = standing.copy()
        if x is not None:
            for side, hand in hands.items():
                wrist, rotation, open_digits, closed_digits = wrists[side]
                goal = wrist + (x, 0, lift)
                q, position_error, rotation_error = arm_ik(torso, hand.arm, np.asarray(values(seed, hand.arm)), goal, rotation)
                if position_error > WRIST_TOLERANCE_M or rotation_error > WRIST_TOLERANCE_DEG:
                    limits = np.asarray([joint.limits for joint in hand.arm])
                    nearest = int(np.min(np.abs(q[:, None] - limits), axis=1).argmin())
                    failures.append(dict(time_s=float(time), phase=phase, side=side, wrist_position_error_m=position_error,
                                         wrist_rotation_error_deg=rotation_error, joint_nearest_limit=hand.arm[nearest].name))
                command.update((joint.name, float(angle)) for joint, angle in zip(hand.arm, q))
                command.update(closed_digits if closed else open_digits)
                if preload and closed:
                    multiplier = np.interp(time, preload["time_s"], preload["scale"])
                    name = f"{side}_hand_{preload['joint_part']}_joint"
                    command[name] += float(multiplier * preload[f"{side}_rad"])
        frames.append(dict(time_s=float(time), phase=phase, joint_angle_rad=command, payload_lift_m=float(lift)))
    return dict(
        geometry=geometry, grip="pinch", pinch_tilt_about_world_y_deg=tilt_deg,
        coordinate_frame="USD +X toward specimen, +Y along the rods, +Z up. Joint targets in radians.",
        pelvis_z_m=height, robot_xy_m=[0., 0.], payload_origin_xyz_m=[BAR_X, 0., 0.],
        payload_center_of_mass_xyz_m=[0.0, 0.0, 0.65], parts=box_parts(geometry),
        thumb_guard={"axis": "z", "sign": -1}, keyframes=frames, ik_failures=failures,
        **({"preload_diagnostic": preload} if preload else {}),
        wrist_targets={side: dict(wrist_center_xyz_m=wrist.tolist(), world_from_wrist=rotation.tolist(),
                                  finger_open_rad=opened, finger_closed_rad=closed)
                       for side, (wrist, rotation, opened, closed) in wrists.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", choices=("old", "new"), required=True)
    parser.add_argument("--tilt-deg", type=float, default=12.)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sweep-hz", type=int, default=24)
    parser.add_argument("--preload-diagnostic", choices=("thumb", "index"),
                        help="Apply the associated contact calibration from a frozen physics pose")
    parser.add_argument("--preload-scale", type=float, default=1.0,
                        help="Scale both calibrated corrections by a shared fraction above zero and at most one")
    args = parser.parse_args()
    if not 0 < args.preload_scale <= 1:
        parser.error("--preload-scale must be greater than zero and at most one")
    if args.preload_scale != 1 and args.preload_diagnostic is None:
        parser.error("--preload-scale requires --preload-diagnostic")
    robot, physical, filtered = make_robot()
    planned = reference(robot, physical, args.geometry, args.tilt_deg, args.preload_diagnostic, args.preload_scale)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / f"{args.geometry}_pinch_target.json"
    target.write_text(json.dumps(planned, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {target} with {len(planned['ik_failures'])} IK failures", flush=True)
    result = sweep(robot, physical, filtered, planned, args.sweep_hz)
    geometry = args.output_dir / f"{args.geometry}_pinch_geometry.json"
    geometry.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
