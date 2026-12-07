"""Verify the three initial G1 collision pairs using USD paths and joint sweeps."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

import fcl
import numpy as np
from pxr import UsdGeom, UsdPhysics
from scipy.optimize import differential_evolution, least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

from collision import (
    CollisionGeometry, Course, Experiment, OUTPUT, ROLES, SIDES, apply_robot_pose,
    check_input, door_controls, read_archive, replay_sample, self_conflicts,
)
from g1_pose import PALM_CONTACT, axis_matrix, chain_poses
from geometry import CONTACT_TOLERANCE, _closest, _minimum, _triangle_mesh


TORSO = "torso_link"
WAIST_YAW = "waist_yaw_link"
SHOULDERS = {side: f"{side}_shoulder_yaw_link" for side in SIDES}
JOINT_BODIES = (WAIST_YAW, *SHOULDERS.values())
IDENTITY = np.eye(4)


def rigid_body(prim):
    return _closest(prim, lambda p: p.HasAPI(UsdPhysics.RigidBodyAPI))


class DrawMesh:
    """Use unique source paths, original triangles and independent topology diagnostics."""

    def __init__(self, prim, scale):
        self.path = str(prim.GetPath())
        self.scale = scale
        mesh = UsdGeom.Mesh(prim)
        self.points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float) * scale
        self.faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int).reshape(-1, 3)
        assert np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3)
        self.model = _triangle_mesh(prim, scale)
        self.matrix = None
        self.witnesses = None

    def transform(self, matrix):
        self.matrix = matrix
        self.rotation = matrix[:3, :3].T / self.scale
        self.position = matrix[3, :3]
        self.object = fcl.CollisionObject(self.model, fcl.Transform(self.rotation, self.position))
        self.triangles = self.points[self.faces] @ self.rotation.T + self.position
        self.lower = self.triangles.min(axis=(0, 1))
        self.upper = self.triangles.max(axis=(0, 1))

    def topology(self, weld_m=1e-9):
        _, mapping = np.unique(np.rint(self.points / weld_m).astype(np.int64), axis=0, return_inverse=True)
        faces = mapping[self.faces]
        edges = np.sort(faces[:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2), axis=1)
        unique, valence = np.unique(edges, axis=0, return_counts=True)
        count = int(mapping.max()) + 1
        graph = coo_matrix((np.ones(len(unique)), unique.T), shape=(count, count))
        n_components, components = connected_components(graph, directed=False)
        face_components = components[faces[:, 0]]
        edge_components = components[unique[:, 0]]
        area = np.linalg.norm(np.cross(self.points[self.faces[:, 1]] - self.points[self.faces[:, 0]],
                                       self.points[self.faces[:, 2]] - self.points[self.faces[:, 0]]), axis=1)
        records, witnesses = [], []
        for i in range(n_components):
            rows = np.flatnonzero(face_components == i)
            if not len(rows):
                continue
            values = valence[edge_components == i]
            degenerate = int((area[rows] <= 1e-18).sum())
            records.append({"component": i, "face_count": len(rows), "boundary_edges": int((values == 1).sum()),
                            "non_manifold_edges": int((values > 2).sum()), "degenerate_triangles": degenerate,
                            "closed_edge_topology": bool((values == 2).all() and degenerate == 0)})
            # With disjoint boundaries one point per connected surface suffices
            # for containment against a valid closed boundary. Sample four for diagnostics.
            chosen = rows[np.linspace(0, len(rows) - 1, num=min(len(rows), 4), dtype=int)]
            witnesses.append((i, self.points[self.faces[chosen]].mean(axis=1)))
        self.witnesses = witnesses
        return {"prim": self.path, "weld_quantization_m": weld_m, "faces": len(self.faces),
                "used_vertex_count_after_weld": count, "components": records,
                "boundary_edges": int((valence == 1).sum()), "non_manifold_edges": int((valence > 2).sum()),
                "closed_edge_topology": all(row["closed_edge_topology"] for row in records)}


RAY_DIRECTIONS = np.array(((1., .149, .433), (-.37, 1., .256), (.362, -.475, 1.),
                           (.825, -.437, -.643), (-.441, -.687, .843)))
RAY_DIRECTIONS /= np.linalg.norm(RAY_DIRECTIONS, axis=1)[:, None]


def ray_parity(points, target):
    """Diagnostic containment only. Edge topology must independently support solid semantics."""
    points = np.asarray(points)
    inside_aabb = ((points >= target.lower) & (points <= target.upper)).all(axis=1)
    result = np.zeros((len(points), len(RAY_DIRECTIONS)), dtype=bool)
    if not inside_aabb.any():
        return result
    tri = target.triangles
    p0 = tri[:, 0]
    e1, e2 = tri[:, 1] - p0, tri[:, 2] - p0
    for j, direction in enumerate(RAY_DIRECTIONS):
        h = np.cross(direction, e2)
        det = np.einsum("ij,ij->i", e1, h)
        active = np.abs(det) > 1e-15
        for i in np.flatnonzero(inside_aabb):
            delta = points[i] - p0[active]
            det_inv = 1. / det[active]
            u = np.einsum("ij,ij->i", delta, h[active]) * det_inv
            q = np.cross(delta, e1[active])
            v = (q @ direction) * det_inv
            t = np.einsum("ij,ij->i", e2[active], q) * det_inv
            hits = np.sort(t[(u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)])
            # Merge duplicate coplanar hits separated only by roundoff.
            ray_hits = len(hits) - int((np.diff(hits) < 1e-9).sum())
            result[i, j] = bool(ray_hits % 2)
    return result


def mesh_pose_groups(experiment, role):
    cache = UsdGeom.XformCache(experiment.time_code)
    meshes = {}
    for prim, scale, _ in experiment.geometry.parts[role]:
        body = rigid_body(prim).GetName()
        if body not in (TORSO, *JOINT_BODIES):
            continue
        mesh = DrawMesh(prim, scale)
        mesh.transform(np.asarray(cache.GetLocalToWorldTransform(prim)))
        meshes.setdefault(body, []).append(mesh)
    return meshes


def surface_review(experiment):
    lead = mesh_pose_groups(experiment, "Lead")
    topology = {m.path: m.topology() for group in lead.values() for m in group}
    rows = []
    for a in lead[TORSO]:
        for b in (mesh for body in JOINT_BODIES for mesh in lead[body]):
            intersects = bool(fcl.collide(a.object, b.object, fcl.CollisionRequest(), fcl.CollisionResult()))
            clearance = fcl.distance(a.object, b.object, fcl.DistanceRequest(), fcl.DistanceResult())
            directions = {}
            if not intersects:
                for source, target in ((a, b), (b, a)):
                    directions[source.path] = []
                    for component, centers in source.witnesses:
                        centers = centers @ source.rotation.T + source.position
                        inside = ray_parity(centers, target)
                        directions[source.path].append({
                            "component": component, "probe_points_world_m": centers.tolist(),
                            "inside_votes_per_point_of_five": inside.sum(axis=1).tolist(),
                        })
            rows.append({"prims": [a.path, b.path], "triangle_intersection": intersects,
                         "unsigned_surface_gap_m": float(clearance), "containment_rays_from": directions,
                         "both_closed_edge_topology": all(topology[m.path]["closed_edge_topology"] for m in (a,b))})
    return {"role": "Lead", "topology": topology, "per_prim_pair": rows,
            "ray_direction_world": RAY_DIRECTIONS.tolist(),
            "containment_interpretation": "Ray probes on open or non-manifold targets are diagnostic only."}


def bound_parts(model, role, body, cache):
    result = []
    for part in model.self_parts[role]:
        owner = rigid_body(part.owner)
        if owner.GetName() != body:
            continue
        owner_local = cache.GetLocalToWorldTransform(part.owner) * cache.GetLocalToWorldTransform(owner).GetInverse()
        result.append((part.shape, part.local @ np.asarray(owner_local), part.scale))
    if not result:
        raise ValueError(f"No selected self-collision shapes for {body}")
    return result


class JointPair:
    def __init__(self, fixed, moving, chain):
        self.fixed = self.pose(fixed, IDENTITY)
        self.moving = moving
        self.chain = chain
        self.limits = np.array([j.limits for j in chain])
        self.fallbacks = Counter()

    @staticmethod
    def pose(bound_parts, matrix):
        parts = []
        for shape, local, scale in bound_parts:
            draw = local @ matrix.T
            parts.append(shape.pose(draw[:3, :3].T / scale, draw[3, :3]))
        return parts

    def check(self, angles):
        body = chain_poses(IDENTITY, self.chain, angles)[-1]
        moving = self.pose(self.moving, body)
        return _minimum([(a, b) for a in self.fixed for b in moving], CONTACT_TOLERANCE, self.fallbacks)

    def distance(self, angles):
        return self.check(angles)["distance_m"]

    def grid(self, count):
        angles = np.array(tuple(product(*(np.linspace(*bounds, count) for bounds in self.limits))))
        distances = np.array([self.distance(q) for q in angles])
        i = np.argmax(distances)
        return {"samples": len(angles), "points_per_joint": count,
                "joint_names": [j.name for j in self.chain], "limits_deg": np.rad2deg(self.limits).tolist(),
                "closest_m": float(distances.min()), "largest_m": float(distances[i]),
                "largest_clearance_angles_deg": np.rad2deg(angles[i]).tolist(),
                "collision_samples": int((distances < -CONTACT_TOLERANCE).sum())}, angles, distances


def enclosed_waist_surface_vertices(experiment, pair, cache, center, divisions=24):
    """Cover the joint limits with cells and bound actual waist surface points inside the torso hull."""
    main = next(entry for entry in pair.moving if "/torso_link_rev_1_0/" in entry[0].name)
    torso = ConvexHull(pair.pose([main], IDENTITY)[0].points)
    normals = torso.equations[:, :3]
    bias = torso.equations[:, 3]
    source, _, _ = next(entry for entry in experiment.geometry.parts["Lead"]
                        if entry[2].name == f"Lead/{WAIST_YAW}")
    body = rigid_body(source)
    mesh = UsdGeom.Mesh(source)
    local = np.asarray(cache.GetLocalToWorldTransform(source)
                       * cache.GetLocalToWorldTransform(body).GetInverse())
    vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    vertices = np.unique(vertices, axis=0) @ local[:3, :3] + local[3, :3]

    def nomination(points, pose):
        origin = pose[:3, 3]
        axes = pose[:3, :3]
        local_points = (points - origin) @ axes
        return -(local_points @ normals.T + bias).max(axis=1)

    # Try the best exact surface vertices at the rest pose first. A failed
    # certificate cell below can still try every original vertex without subsampling.
    deepest = np.argsort(nomination(vertices, chain_poses(IDENTITY, pair.chain, center)[-1]))[-128:]
    boundaries = [np.linspace(*bounds, divisions + 1) for bounds in pair.limits]
    tested = []
    for i, j in product(range(divisions), repeat=2):
        cells = np.array([boundaries[0][i:i+2], boundaries[1][j:j+2]])
        midpoint = cells.mean(axis=1)
        halfwidth = np.diff(cells, axis=1)[:, 0] / 2
        pose = IDENTITY
        joint_axes = []
        for joint, angle in zip(pair.chain, midpoint):
            joint_frame = pose @ joint.before
            joint_axes.append((joint_frame[:3, 3], joint_frame[:3, joint.axis]))
            pose = joint_frame @ axis_matrix(joint.axis, angle) @ joint.after
        for selected in (deepest, np.arange(len(vertices))):
            points = vertices[selected]
            penetration = nomination(points, pose)
            displacement = np.zeros(len(points))
            for (axis_center, axis), angular_bound in zip(joint_axes, halfwidth):
                radius = np.linalg.norm(np.cross(points - axis_center, axis), axis=1)
                displacement += 2. * radius * np.sin(angular_bound / 2.)
            margin = penetration - displacement
            choice = int(margin.argmax())
            if margin[choice] > CONTACT_TOLERANCE:
                break
        tested.append({"cell_deg": np.rad2deg(cells).tolist(), "point_waist_link_xyz_m": points[choice].tolist(),
                       "inward_depth_to_nearest_face_at_center_m": float(penetration[choice]),
                       "max_point_displacement_bound_m": float(displacement[choice]),
                       "guaranteed_inside_hull_depth_m": float(margin[choice])})
    merged = {
        "torso_collider": main[0].name,
        "waist_source_visual_prim": str(source.GetPath()), "sampled_original_xyz_vertices": len(vertices),
        "cells": len(tested), "cells_covered": sum(item["guaranteed_inside_hull_depth_m"] > CONTACT_TOLERANCE
                                                  for item in tested),
        "minimum_certificate_margin_m": min(item["guaranteed_inside_hull_depth_m"] for item in tested),
        "certificate": "Apply authored roll then pitch in their sequence about the part-local axes. At each cell "
                       "center find an original visual waist vertex within the torso convex hull. Its minimum "
                       "distance to all hull planes is the radius of an enclosed ball. The ball moves with the "
                       "torso. The sum of the two angular chord lengths bounds displacement of the ball center "
                       "through that cell. The remaining radius around the fixed original waist vertex is within "
                       "the torso hull throughout the cell. Distances use the offline authored-hull reconstruction.",
        "bounds_and_witnesses": tested,
    }
    return merged


def direction_preserving_arm_trials(robot, side, pair, poses, distances, start, old, waist):
    """Solve for the original relaxed palm target while opening the colliding shoulder gap."""
    chain = robot.arms[side]
    torso = chain_poses(IDENTITY, robot.waist, waist)[-1]
    old_torso = chain_poses(IDENTITY, robot.waist, [old[j.name] for j in robot.waist])[-1]
    desired = chain_poses(old_torso, chain, start)[-1]
    target = desired[:3, :3] @ PALM_CONTACT + desired[:3, 3]
    lower, upper = np.array([j.limits for j in chain]).T
    clear_grid = np.flatnonzero(distances >= .005)
    if len(clear_grid):
        near = np.linalg.norm(poses[clear_grid] - start[:3], axis=1)
        seeds = clear_grid[np.argsort(near)[:8]]
    else:
        seeds = np.argsort(distances)[-8:]
    checked = []
    for initial in (start, *(np.hstack((poses[index], start[3:])) for index in seeds)):
        def residual(angles):
            wrist = chain_poses(torso, chain, angles)[-1]
            palm = wrist[:3, :3] @ PALM_CONTACT + wrist[:3, 3]
            gap = pair.distance(angles[:3])
            return np.concatenate((palm - target, [.7 * max(0., .002 - gap)],
                                   .004 * (angles - start), .004 * (wrist[:3, 0] - desired[:3, 0])))

        solved = least_squares(residual, initial, bounds=(lower, upper), max_nfev=160, ftol=1e-7)
        angles = solved.x
        wrist = chain_poses(torso, chain, angles)[-1]
        error = np.linalg.norm(wrist[:3, :3] @ PALM_CONTACT + wrist[:3, 3] - target)
        gap = pair.distance(angles[:3])
        checked.append({"seed_deg": np.rad2deg(initial).tolist(), "joint_angle_deg": np.rad2deg(angles).tolist(),
                        "wrist_orientation_difference_deg": float(np.rad2deg(np.arccos(np.clip(
                            (np.trace(wrist[:3, :3].T @ desired[:3, :3]) - 1.) / 2, -1, 1)))),
                        "palm_position_error_m": float(error), "shoulder_clearance_m": gap,
                        "gap_and_hand_position_passed": bool(error <= .002 and gap >= .001),
                        "angle_change_norm_rad": float(np.linalg.norm(angles - start))})
    checked.sort(key=lambda row: (not row["gap_and_hand_position_passed"], row["palm_position_error_m"]))
    return checked


def startup_search(experiment, model, archive, output):
    cache = UsdGeom.XformCache(experiment.time_code)
    robot = experiment.robots["Lead"]
    q = dict(zip(archive["joint_name"], archive["joint_angle_rad"][0, 0]))
    shapes = {body: bound_parts(model, "Lead", body, cache) for body in (TORSO, *JOINT_BODIES)}
    waist = JointPair(shapes[WAIST_YAW], shapes[TORSO], robot.waist[1:])
    q_waist = np.array([q[j.name] for j in robot.waist])
    result = {"calibration_pose": "Attempt 03 archive native pose at 0 s", "sweeps": {}}
    compressed = {}
    stats, angles, distances = waist.grid(25)
    opt = differential_evolution(lambda values: -waist.distance(values), waist.limits,
                                 seed=23, popsize=8, maxiter=85, tol=1e-5)
    stats.update({"archived_pose": waist.check(q_waist[1:]), "searched": {
        "method": "Differential evolution with polish", "converged": opt.success, "evaluations": opt.nfev,
        "angles_deg": np.rad2deg(opt.x).tolist(), "largest_distance_found_m": float(-opt.fun),
        "pair": waist.check(opt.x)["pair"],
    }})
    result["sweeps"]["waist_roll_pitch"] = stats
    compressed.update(waist_angles_rad=angles, waist_clearance_m=distances)
    print(f"Waist checked {len(angles)} grid rows. Largest signed gap {-opt.fun * 1e3:.3f} mm", flush=True)
    certificate = enclosed_waist_surface_vertices(experiment, waist, cache, q_waist[1:])
    result["waist_enclosure_by_authored_torso_hull"] = certificate
    print(f"Waist original-surface enclosure certified in {certificate['cells_covered']}/{certificate['cells']} cells",
          flush=True)
    if -opt.fun >= .001:
        q_waist[1:] = opt.x
    arms = {}
    for side, shoulder in SHOULDERS.items():
        pair = JointPair(shapes[TORSO], shapes[shoulder], robot.arms[side][:3])
        q_arm = np.array([q[j.name] for j in robot.arms[side]])
        stats, angles, distances = pair.grid(13)
        trials = direction_preserving_arm_trials(robot, side, pair, angles, distances, q_arm, q, q_waist)
        stats.update({"archived_pose": pair.check(q_arm[:3]), "palm_preserving_solutions": trials})
        result["sweeps"][f"{side}_shoulder"] = stats
        compressed[f"{side}_shoulder_angles_rad"] = angles
        compressed[f"{side}_shoulder_clearance_m"] = distances
        arms[side] = trials
        print(f"{side} shoulder checked {len(angles)} grid rows. "
              f"Palm-preserving clear solutions {sum(row['gap_and_hand_position_passed'] for row in trials)}",
              flush=True)
    feasible = {side: [row for row in trials if row["gap_and_hand_position_passed"]][:3]
                for side, trials in arms.items()}
    samples = []
    if all(feasible.values()):
        samples.append(first_pose_candidate(experiment, model, archive, q_waist,
                                            {side: rows[0] for side, rows in feasible.items()}))
    result["first_pose_candidates"] = samples
    np.savez_compressed(output.with_suffix(".npz"), **compressed)
    return result


def first_pose_candidate(experiment, model, archive, q_waist, trials):
    course = Course(experiment.floor.box_size)
    sample = SimpleNamespace(box_yaw=archive["carton_yaw_deg"][0], box_center=archive["carton_xyz_m"][0])
    candidates = []
    for i, role in enumerate(ROLES):
        robot = experiment.robots[role]
        angles = dict(zip(archive["joint_name"], archive["joint_angle_rad"][0, i]))
        angles.update(zip((j.name for j in robot.waist), q_waist))
        for side, trial in trials.items():
            angles.update(zip((j.name for j in robot.arms[side]), np.deg2rad(trial["joint_angle_deg"])))
        root = archive["root_xyz_m"][0, i].copy()
        root[2] -= .003
        apply_robot_pose(robot, root, archive["root_yaw_deg"][0, i], angles, experiment.time_code)
        candidates.append({"role": role, "root_xyz_m": root.tolist(), "angle_rad_by_name": angles,
                           "root_yaw_deg": float(archive["root_yaw_deg"][0, i])})
    checks = model.check(experiment.time_code, {role: sample for role in ROLES}, **check_input(course, 0.))
    detail = []
    parts = model.posed_parts(experiment.time_code, "self")
    for role, posed in parts.items():
        torso = [p for p in posed if p.shape.name.startswith(f"{role}/{TORSO}/")]
        for body in JOINT_BODIES:
            selected = [p for p in posed if p.shape.name.split("/")[1].split("@")[0] == body]
            detail.append({"role": role, "body": body, "check": _minimum(
                [(a, b) for a in torso for b in selected], CONTACT_TOLERANCE, model.solver_fallbacks)})
    return {"poses": candidates, "initial_target_pair_distances": detail, "checks": checks,
            "all_self_conflicts": self_conflicts(model, experiment.time_code),
            "palm_error_reference": "Root-relative relaxed palm target. The 3 mm downward root shift moves "
                                    "the world palm and remains separate from arm IK target tracking.",
            "all_clearance_groups_passed": all(not result["collision"] for result in checks.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "collision_followup.json")
    parser.add_argument("--surface-only", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    experiment = Experiment()
    archive = read_archive()
    replay_sample(experiment, archive, 0)
    surface = surface_review(experiment)
    print("Verified all original 0 s torso visual prims and their topology", flush=True)
    diagnostics = {"surface_review": surface}
    if not args.surface_only:
        model = CollisionGeometry(experiment.floor, experiment.floor.box_size, experiment.robots)
        diagnostics["startup_search"] = startup_search(experiment, model, archive, args.output)
        diagnostics["door_controls"] = door_controls(experiment, model, archive)
    args.output.write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
