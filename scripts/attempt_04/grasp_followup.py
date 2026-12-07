"""Evaluate the fixed nominal grasp point and search a new wrist-local hand target."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import fcl
import numpy as np
from pxr import UsdGeom
from scipy.optimize import differential_evolution, least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from grasp import (OUTPUT, CONTACT_TOLERANCE, PAD_EMBED_M, GraspCheck, Course, Experiment,
                   PALM_CONTACT, _part_zone)
from geometry import _triangle_mesh
from g1_pose import axis_matrix, chain_poses
from replay import apply_robot_pose


AT_S = 1.86
ROLE = "Lead"
DATA_DIR = OUTPUT.parent


def _matrix(cache, prim):
    return np.asarray(cache.GetLocalToWorldTransform(prim)).T


def _mesh_transform(cache, prim, scale):
    result = _matrix(cache, prim).copy()
    result[:3, :3] /= scale
    return result


def _wrist(cache, robot, side):
    return _matrix(cache, robot.stage.GetPrimAtPath(robot.arms[side][-1].child))


def _triangle_winding(prim, wrist_inverse, mesh_world):
    mesh = UsdGeom.Mesh(prim)
    vertices = np.asarray(mesh.GetPointsAttr().Get())
    triangles = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    m = wrist_inverse @ mesh_world
    wrist_vertices = vertices @ m[:3, :3].T + m[:3, 3]
    a, b, c = (wrist_vertices[triangles] - PALM_CONTACT).transpose(1, 0, 2)
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    numerator = np.einsum("ij,ij->i", a, np.cross(b, c))
    denominator = la * lb * lc + (np.einsum("ij,ij->i", a, b) * lc
                                  + np.einsum("ij,ij->i", a, c) * lb
                                  + np.einsum("ij,ij->i", b, c) * la)
    return float(np.arctan2(numerator, denominator).sum() / (2 * np.pi))


def obstruction(experiment, course, checker):
    robot = experiment.robots[ROLE]
    robot.apply(course.sample(AT_S, ROLE), experiment.time_code)
    cache = UsdGeom.XformCache(experiment.time_code)
    result = {}
    for side in robot.arms:
        prim, scale, shape = next((p, s, sh) for p, s, sh in checker.hand_parts[ROLE, side]
                                  if _part_zone(sh) == "palm")
        bar = next(part for part in checker.carton if part.shape.name == f"Carton/{ROLE}_{side}_handle")
        radius_bar = float(((bar.upper - bar.lower) / 2).min())
        wrist_inverse = np.linalg.inv(_wrist(cache, robot, side))
        m = wrist_inverse @ _mesh_transform(cache, prim, scale)
        points = shape.vertices @ m[:3, :3].T + m[:3, 3]
        hull = ConvexHull(points)
        inset = -(hull.equations[:, :3] @ PALM_CONTACT + hull.equations[:, 3])
        i = int(inset.argmin())
        target_error_m = 0.002
        lower_bound = float(inset[i] + radius_bar - target_error_m)
        result[side] = {
            "palm_prim": str(prim.GetPath()), "palm_hull_inscribed_ball_radius_m": float(inset[i]),
            "nearest_exit_direction_in_wrist": hull.equations[i, :3].tolist(),
            "bar_inscribed_ball_radius_m": radius_bar, "allowed_grasp_position_error_m": target_error_m,
            "translation_separation_lower_bound_m": lower_bound,
            "minimum_nominal_marker_shift_to_avoid_that_bound_m": lower_bound - PAD_EMBED_M,
            "original_triangle_winding_about_marker": _triangle_winding(prim, wrist_inverse, _matrix(cache, prim)),
            "passes_necessary_condition": lower_bound <= PAD_EMBED_M,
        }
    return {
        "wrist_marker_m": PALM_CONTACT.tolist(), "max_allowed_pad_embed_m": PAD_EMBED_M,
        "model": "Current experiment's palm visual convex hull and unchanged solid bar. Two inscribed spheres "
                 "centered at the wrist-local marker and the bar center imply the stated translational lower "
                 "bound for any wrist orientation or digit posture. The source-triangle winding is diagnostic; "
                 "the bound is for the accepted convex hull model.",
        "sides": result,
    }


@dataclass
class Visual:
    entry: tuple
    joint_index: int | None
    transform: np.ndarray
    vertices: np.ndarray
    hull_plane: np.ndarray
    zone: str


class Hand:
    """The stock wrist and its seven actuated finger joints, with wrist motion free."""

    def __init__(self, experiment, course, checker, side):
        robot = self.robot = experiment.robots[ROLE]
        self.side = side
        self.sample = robot.apply(course.sample(AT_S, ROLE), experiment.time_code)
        self.code = experiment.time_code
        self.checker = checker
        cache = UsdGeom.XformCache(self.code)
        wrist = _wrist(cache, robot, side)
        self.grip = self.sample.grips[side]
        self.original_xyz = wrist[:3, 3] - self.grip
        self.original_rotation = wrist[:3, :3]
        self.finger_joints = []
        self.chains = []
        self.hand_offset = robot.hands[side][1]
        link_frames = {}
        for chain, _, _ in robot.fingers[side]:
            start = len(self.finger_joints)
            old = [self.sample.joints[joint.name] for joint in chain]
            self.chains.append((start, chain))
            self.finger_joints.extend(chain)
            for j, joint, pose in zip(range(start, start + len(chain)), chain, chain_poses(wrist @ self.hand_offset,
                                                                                         chain, old)):
                link_frames[joint.child] = j, pose
        self.meshes = []
        for entry in checker.hand_parts[ROLE, side]:
            prim, scale, shape = entry
            link = next((link for link in link_frames if str(prim.GetPath()).startswith(link + "/")), None)
            index, parent = link_frames[link] if link is not None else (None, wrist)
            matrix = np.linalg.inv(parent) @ _mesh_transform(cache, prim, scale)
            planes = ConvexHull(shape.vertices).equations
            _, indices = np.unique(np.round(planes[:, :3], 1), axis=0, return_index=True)
            self.meshes.append(Visual(entry, index, matrix, shape.vertices, planes[indices], _part_zone(shape)))
        self.box_origin = self.grip - self.sample.box_center
        self.bar = next(box for box in checker.carton if box.shape.name == f"Carton/Lead_{side}_handle")
        self.bar_lower, self.bar_upper = self.bar.lower - self.box_origin, self.bar.upper - self.box_origin
        obstacles = [box for box in checker.carton if box is not self.bar and
                     np.max(np.maximum(0, np.maximum(box.lower - self.box_origin,
                                                     self.box_origin - box.upper))) < .27]
        self.obstacles = [(box.lower - self.box_origin, box.upper - self.box_origin) for box in obstacles]
        self.bar_points = np.asarray(np.meshgrid(*[
            np.linspace(lo, hi, n) for lo, hi, n in zip(self.bar_lower, self.bar_upper, (3, 17, 3))
        ])).reshape(3, -1).T
        self.bounds = [(-0.205, -0.022), (-0.135, 0.135), (-0.135, 0.135),
                       (-np.pi, np.pi), (-np.pi / 2, np.pi / 2), (-np.pi, np.pi),
                       *(joint.limits for joint in self.finger_joints)]

    def transforms(self, xyz, rotation, finger_angles):
        wrist = np.eye(4)
        wrist[:3, :3] = rotation
        wrist[:3, 3] = xyz
        fingers = {}
        for start, chain in self.chains:
            fingers.update(enumerate(chain_poses(wrist @ self.hand_offset, chain,
                                                  finger_angles[start:start + len(chain)]), start))
        return [(wrist if visual.joint_index is None else fingers[visual.joint_index]) @ visual.transform
                for visual in self.meshes]

    def transforms_from_vector(self, vector):
        rotation = Rotation.from_euler("xyz", vector[3:6]).as_matrix()
        return self.transforms(vector[:3], rotation, vector[6:])

    def measure(self, vector):
        transforms = self.transforms_from_vector(vector)
        poses = [visual.entry[-1].pose(m[:3, :3], m[:3, 3] + self.box_origin)
                 for visual, m in zip(self.meshes, transforms)]
        return self.checker.hand(poses, ROLE, self.side, contact=True, hold=True, hand_error_m=0)

    def score(self, vector, axis, finger_side):
        transforms = self.transforms_from_vector(vector)
        depths, bar_depths = [], []
        finger, opponent = [], []
        tangent = [j for j in range(3) if j != axis]
        for visual, matrix in zip(self.meshes, transforms):
            vertices = visual.vertices @ matrix[:3, :3].T + matrix[:3, 3]
            vmin, vmax = vertices.min(axis=0), vertices.max(axis=0)
            for lower, upper in self.obstacles:
                if np.any(vmin > upper) or np.any(vmax < lower):
                    continue
                depth = np.minimum(vertices - lower, upper - vertices).min(axis=1).max()
                depths.append(max(0, depth))
            if np.all(vmin <= self.bar_upper) and np.all(vmax >= self.bar_lower):
                depth = np.minimum(vertices - self.bar_lower, self.bar_upper - vertices).min(axis=1).max()
                hull_coord = (self.bar_points - matrix[:3, 3]) @ matrix[:3, :3]
                hull_values = hull_coord @ visual.hull_plane[:, :3].T + visual.hull_plane[:, 3]
                bar_depths.append(max(0, depth, -hull_values.max(axis=1).min()))
            if visual.zone in ("index_1", "middle_1"):
                options, side = finger, finger_side
            elif visual.zone in ("thumb_2", "palm"):
                options, side = opponent, -finger_side
            else:
                continue
            face = self.bar_upper[axis] if side > 0 else self.bar_lower[axis]
            signed = side * (vertices[:, axis] - face)
            along = vertices[:, tangent]
            outside = np.maximum(0, np.maximum(self.bar_lower[tangent] + .001 - along,
                                                along - self.bar_upper[tangent] + .001))
            gap = np.sqrt((signed - .001) ** 2 + (outside ** 2).sum(axis=1))
            options.append(float(gap.min() + 2 * max(0, -signed.min())))
        return (8 * sum(depths) + 6 * sum(bar_depths) + min(finger) + min(opponent)
                + .002 * abs(vector[1]) + .05 * max(0, -vector[0] - .17))

    def fit_arm(self, vector):
        arm, waist = self.robot.arms[self.side], self.robot.waist
        torso = chain_poses(np.eye(4), waist, [self.sample.joints[joint.name] for joint in waist])[-1]
        root_rotation = axis_matrix(2, np.deg2rad(self.sample.robot_yaw))[:3, :3]
        target = root_rotation.T @ (self.grip + vector[:3] - self.sample.robot_root)
        desired = Rotation.from_euler("xyz", vector[3:6]).as_matrix()
        orientation = root_rotation.T @ desired
        seed = np.asarray([self.sample.joints[joint.name] for joint in arm])
        lower, upper = np.asarray([joint.limits for joint in arm]).T

        def residual(angles):
            wrist = chain_poses(torso, arm, angles)[-1]
            return np.r_[4 * (wrist[:3, 3] - target), (wrist[:3, :3] - orientation).ravel(),
                         .0002 * (angles - seed)]

        seeds = [seed, (lower + upper) / 2]
        for wrist_roll in (-1.5, 0., 1.5):
            alternative = seed.copy()
            alternative[4] = wrist_roll
            seeds.append(alternative.clip(lower, upper))
        solved = min((least_squares(residual, start, bounds=(lower, upper), max_nfev=75) for start in seeds),
                     key=lambda row: row.cost)
        current = dict(self.sample.joints)
        current.update((joint.name, float(angle)) for joint, angle in zip(arm, solved.x))
        current.update((joint.name, float(angle)) for joint, angle in zip(self.finger_joints, vector[6:]))
        apply_robot_pose(self.robot, self.sample.robot_root, self.sample.robot_yaw, current, self.code)
        cache = UsdGeom.XformCache(self.code)
        wrist = _wrist(cache, self.robot, self.side)
        virtual_grip = desired.T @ -vector[:3]
        achieved = wrist[:3, :3] @ virtual_grip + wrist[:3, 3]
        error = np.linalg.norm(achieved - self.grip)
        poses = []
        for visual in self.meshes:
            prim, scale, shape = visual.entry
            m = _mesh_transform(cache, prim, scale)
            poses.append(shape.pose(m[:3, :3], m[:3, 3] - self.sample.box_center))
        kinematic = self.checker.hand(poses, ROLE, self.side, contact=True, hold=True, hand_error_m=error)
        return {
            "arm_and_fingers_joint_angle_rad": {joint.name: current[joint.name]
                                                for joint in [*arm, *self.finger_joints]},
            "nominal_handle_center_in_wrist_m": virtual_grip.tolist(),
            "wrist_xyz_m": wrist[:3, 3].tolist(),
            "wrist_axes_in_root": (root_rotation.T @ wrist[:3, :3]).tolist(),
            "wrist_target_xyz_error_m": float(np.linalg.norm(wrist[:3, 3] - self.grip - vector[:3])),
            "wrist_target_orientation_error_deg": float(Rotation.from_matrix(desired.T @ wrist[:3, :3]).magnitude()
                                                      * 180 / np.pi),
            "kinematic": kinematic,
            "triangle_check": self.triangle_check(cache, poses, kinematic["opposing_contacts"]),
        }

    def triangle_check(self, cache, poses, opposing):
        contacts = set() if opposing is None else {row["part"] for row in opposing}
        checked, unexpected, measured = 0, [], []
        for visual, posed in zip(self.meshes, poses):
            prim, scale, _ = visual.entry
            m = _mesh_transform(cache, prim, scale)
            triangles = _triangle_mesh(prim, scale)
            obj = fcl.CollisionObject(triangles, fcl.Transform(m[:3, :3], m[:3, 3] - self.sample.box_center))
            for box in self.checker.carton:
                pad = box is self.bar and posed.shape.name in contacts
                bounds_gap = np.linalg.norm(np.maximum(0, np.maximum(posed.lower - box.upper, box.lower - posed.upper)))
                if not pad and bounds_gap > 0:
                    continue
                checked += 1
                pair = [posed.shape.name, box.shape.name]
                collision = bool(fcl.collide(obj, box.object, fcl.CollisionRequest(), fcl.CollisionResult()))
                if collision and not pad:
                    unexpected.append(pair)
                if pad:
                    result = fcl.DistanceResult()
                    distance = fcl.distance(obj, box.object, fcl.DistanceRequest(enable_nearest_points=True), result)
                    measured.append({"pair": pair, "triangle_intersection": collision,
                                     "gap_m_if_separated": None if collision else float(distance)})
        return {"checked_aabb_intersecting_or_designated_pairs": checked,
                "unexpected_triangle_intersections": unexpected, "designated_triangle_contacts": measured}


def _mirrored_vector(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    right = next(np.asarray(candidate["search_vector"]) for candidate in data["candidates"]
                 if candidate["realized"] and candidate["realized"]["kinematic"]["passed"])
    mirror = np.diag((1, -1, 1))
    r = Rotation.from_euler("xyz", right[3:6]).as_matrix()
    return np.r_[mirror @ right[:3], Rotation.from_matrix(mirror @ r @ mirror).as_euler("xyz"), -right[6:]]


def search(hand, axis, finger_side, generations, seed, mirror_from=None):
    print(f"Searching opposite {'XYZ'[axis]} faces with finger side {finger_side:+d}.", flush=True)
    bounds, initial = hand.bounds, None
    if mirror_from:
        initial = _mirrored_vector(mirror_from)
        bounds = [(float(value), float(value)) if i < 10 else bound
                  for i, (value, bound) in enumerate(zip(initial, bounds))]
    result = differential_evolution(hand.score, bounds, args=(axis, finger_side), seed=seed, x0=initial,
                                    maxiter=generations, popsize=7, tol=0.003, polish=True)
    comparators = [result.x, *result.population[np.argsort(result.population_energies)[:10]]]
    candidates = []
    for vector in comparators:
        if any(np.linalg.norm(vector - row["search_vector"]) < 1e-6 for row in candidates):
            continue
        measurement = hand.measure(vector)
        if measurement["passed"] or len(candidates) < 3:
            actual = hand.fit_arm(vector)
        else:
            actual = None
        candidates.append({"search_vector": vector.tolist(), "proxy_objective_m": hand.score(vector, axis, finger_side),
                           "free_wrist_and_fingers": measurement, "realized": actual})
        if actual and actual["kinematic"]["passed"] and not actual["triangle_check"]["unexpected_triangle_intersections"]:
            break
    return {
        "time_s": AT_S, "role": ROLE, "hand": hand.side, "attested_pose_source": "G1 composed source USD",
        "assumption": "The wrist-local grasp point is inferred from the selected wrist and the handle center. "
                      "The package, handle solids, targets in world, and geometry thresholds stay fixed.",
        "axis": "XYZ"[axis], "finger_side": finger_side, "seed": seed, "iterations": result.nit,
        "evaluations": result.nfev, "search_bounds": bounds, "nominal_wrist_m": hand.original_xyz.tolist(),
        "mirrored_from": None if mirror_from is None else mirror_from.name,
        "candidates": candidates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "grasp_followup_obstruction.json")
    parser.add_argument("--axis", choices=("X", "Z"))
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--mirror-from", type=Path, help="Fix the mirrored wrist and fingers, then adjust left thumb.")
    parser.add_argument("--finger-side", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    exp = Experiment()
    course = Course(exp.floor.box_size)
    checker = GraspCheck(exp.geometry)
    result = (obstruction(exp, course, checker) if args.axis is None else
              search(Hand(exp, course, checker, args.side), "XYZ".index(args.axis), args.finger_side,
                     args.generations, args.seed, args.mirror_from))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.output}.", flush=True)


if __name__ == "__main__":
    main()
