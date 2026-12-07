"""Search fixed-grasp arm IK branches for clearance from the robot's own torso and limbs."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from collision import CollisionGeometry, PairIndices, PosedParts
from g1_pose import chain_poses
from grasp import Course, Experiment
from grasp_followup import DATA_DIR
from grasp_followup_motion import HandMotion, ROLE_NAMES, SIDE_NAMES
from geometry import _summarize, CONTACT_TOLERANCE
from replay import apply_robot_pose


def _fit_candidates(chain, torso, xyz, rotation, seed, *, random_count):
    lower, upper = np.asarray([j.limits for j in chain]).T
    random = np.random.default_rng(410)

    def error(q):
        end = chain_poses(torso, chain, q)[-1]
        dr = end[:3, :3] - rotation
        return np.r_[4 * (end[:3, 3] - xyz), dr.ravel()]

    seen = set()

    def accept(q):
        key = tuple(np.round(q, 3))
        if np.linalg.norm(error(q)) < .0005 and key not in seen:
            seen.add(key)
            return True
        return False

    def least(q0):
        return least_squares(error, np.clip(q0, lower, upper), bounds=(lower, upper), max_nfev=80,
                             ftol=1e-8, gtol=1e-8, xtol=1e-8).x

    starts = [seed, (lower + upper) / 2, *random.uniform(lower, upper, (random_count, len(seed)))]
    branches = []
    for start in starts:
        q = least(start)
        if accept(q):
            branches.append(q)
            yield q
    if not branches:
        return
    for j in (0, 1, 2, 3, 4):
        for fixed in np.linspace(lower[j], upper[j], 27):
            start = min(branches, key=lambda q: abs(q[j] - fixed)).copy()

            def constrained(q):
                return np.r_[error(q), .5 * (q[j] - fixed)]

            q = least_squares(constrained, start, bounds=(lower, upper), max_nfev=65).x
            if accept(q):
                yield q


def evaluate(experiment, course, geometry, motion, seconds, root_drop_m, random_count):
    rows = {}
    for role in ROLE_NAMES:
        robot = experiment.robots[role]
        sample = course.sample(seconds, role)
        vertical = np.array((0., 0., root_drop_m))
        sample = replace(sample, robot_root=np.asarray(sample.robot_root) - vertical,
                         feet={side: np.asarray(target) - vertical for side, target in sample.feet.items()})
        sample = robot.apply(sample, experiment.time_code)
        angles = motion.angles(seconds, role, sample)
        torso = chain_poses(np.eye(4), robot.waist, [angles[j.name] for j in robot.waist])[-1]
        old = angles.copy()
        rows[role] = {}
        for side in SIDE_NAMES:
            chain = robot.arms[side]
            xyz, rotation, _ = motion.targets(seconds, role, side, sample)
            prefix = f"{role}/{side}_"
            scope = ("shoulder_", "elbow_", "wrist_", "hand_")
            controlled = {i for i, part in enumerate(geometry.self_parts[role])
                          if part.shape.name.startswith(prefix) and part.shape.name[len(prefix):].startswith(scope)}
            pairs = geometry.new_self[role]
            checked = PairIndices([(i, j) for i, j in zip(pairs.i, pairs.j) if i in controlled or j in controlled])
            prefix_count = len(checked.i)
            fallbacks = Counter()

            def check(q):
                actual = angles.copy()
                actual.update((joint.name, v) for joint, v in zip(chain, q))
                apply_robot_pose(robot, sample.robot_root, sample.robot_yaw, actual, experiment.time_code)
                posed = PosedParts(geometry.posed_parts(experiment.time_code, "self")[role])
                measured = checked.summary(posed, posed, fallbacks)
                wrist = chain_poses(torso, chain, q)[-1]
                landmark = wrist[:3, 3] + wrist[:3, :3] @ motion.marker[side]
                desired = xyz + rotation @ motion.marker[side]
                return {
                    "distance": measured, "angle_by_name_rad": {j.name: float(v) for j, v in zip(chain, q)},
                    "grip_marker_error_m": float(np.linalg.norm(landmark - desired)),
                    "wrist_rotation_frobenius_error": float(np.linalg.norm(wrist[:3, :3] - rotation)),
                }

            seed = np.asarray([angles[joint.name] for joint in chain])
            initial = check(seed)
            candidates = [check(q) for q in _fit_candidates(chain, torso, xyz, rotation, seed, random_count=random_count)]
            candidates.sort(key=lambda x: x["distance"]["distance_m"], reverse=True)
            best = candidates[0] if candidates else initial
            if best["distance"]["distance_m"] > initial["distance"]["distance_m"]:
                angles.update(best["angle_by_name_rad"])
            rows[role][side] = {"pair_count": prefix_count, "sampled_valid_ik_branches": len(candidates),
                                "baseline": initial, "best": best,
                                "feasible_candidate_count": sum(not x["distance"]["collision"] for x in candidates),
                                "candidates": candidates[:8]}
        apply_robot_pose(robot, sample.robot_root, sample.robot_yaw, angles, experiment.time_code)
        posed = PosedParts(geometry.posed_parts(experiment.time_code, "self")[role])
        rows[role]["combined_self_geometry"] = geometry.new_self[role].summary(posed, posed, Counter())
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "grasp_followup_arm.json")
    parser.add_argument("--time", type=float, nargs="+", default=(1.86, 2.95))
    parser.add_argument("--random-count", type=int, default=56)
    parser.add_argument("--root-drop-m", type=float, default=.003)
    args = parser.parse_args()
    experiment = Experiment()
    course = Course(experiment.floor.box_size)
    geometry = CollisionGeometry(experiment.floor, course.box_size, experiment.robots)
    motion = HandMotion(experiment.robots, course, DATA_DIR / "grasp_followup_z.json",
                        DATA_DIR / "grasp_followup_left.json")
    records = {}
    for seconds in sorted(args.time):
        records[str(seconds)] = evaluate(experiment, course, geometry, motion, seconds, args.root_drop_m,
                                         args.random_count)
        print(f"Measured alternate arm geometry at {seconds:.3f} s.", flush=True)
    result = {
        "root_drop_m": args.root_drop_m, "tolerance_m": CONTACT_TOLERANCE,
        "neighbors_per_joint": 27, "random_seeds_per_arm_pose": args.random_count,
        "scope": "Fixed wrist pose and finger angles. Sample the feasible inverse kinematic branches with random "
                 "starts and solutions constrained at each of five arm-angle coordinates. The shoulder/arm "
                 "clearance excludes unaffected fixed pairs such as the torso and waist.",
        "poses": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.output}.", flush=True)


if __name__ == "__main__":
    main()
