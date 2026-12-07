"""Conservative connected-component torso hulls for only the waist-yaw pair."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import fcl
import numpy as np
from pxr import UsdGeom
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError

from collision import CollisionGeometry, Experiment, OUTPUT, read_archive, replay_sample
from collision_followup import DrawMesh, IDENTITY, JointPair, TORSO, WAIST_YAW, bound_parts, rigid_body
from g1_pose import axis_matrix, chain_poses
from geometry import CONTACT_TOLERANCE, Shape, _convex, _minimum


WELD_M = 1e-9


def sources(experiment, cache, owner_name):
    """Use source-local coordinates with exact original vertices and triangle indices."""
    for prim, _, _ in experiment.geometry.parts["Lead"]:
        owner = rigid_body(prim)
        if owner.GetName() != owner_name:
            continue
        local = np.asarray(cache.GetLocalToWorldTransform(prim)
                           * cache.GetLocalToWorldTransform(owner).GetInverse())
        scale = np.linalg.norm(local[:3, :3], axis=1)
        visual = DrawMesh(prim, scale)
        visual.transform(local)
        yield visual, local


def component_envelope(visual):
    """Enclose all source triangles of each vertex-connected mesh component."""
    triangles = visual.faces
    coordinates = visual.points @ visual.rotation.T + visual.position
    _, vertex_index = np.unique(np.rint(coordinates / WELD_M).astype(np.int64), axis=0, return_inverse=True)
    welded_triangles = vertex_index[triangles]
    edges = welded_triangles[:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2)
    nodes = int(vertex_index.max()) + 1
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(nodes, nodes))
    count, labels = connected_components(graph, directed=False)
    face_components = labels[welded_triangles]
    if not np.all(face_components[:, :1] == face_components):
        raise ValueError(f"Inconsistent component assignment on {visual.path}")
    parts, records = [], []
    for component in range(count):
        face_count = int((face_components[:, 0] == component).sum())
        vertices = np.unique(coordinates[labels[vertex_index] == component], axis=0)
        if not face_count:
            continue
        name = f"{visual.path}#component_{component}"
        local = np.eye(4)
        try:
            hull = ConvexHull(vertices)
            points = vertices[hull.vertices]
            shape = Shape(name, _convex(points), points)
            face_residual = float((vertices @ hull.equations[:, :3].T + hull.equations[:, 3]).max())
            method = "convex hull of all exact source component vertices"
        except QhullError:
            low, high = vertices.min(axis=0), vertices.max(axis=0)
            dimensions = np.maximum(high - low, 2 * WELD_M)
            shape = Shape.box(name, dimensions)
            local[3, :3] = (low + high) / 2
            face_residual = float((np.abs(vertices - local[3, :3]) - dimensions / 2).max())
            method = "axis-aligned box with 2 nm minimum side for a degenerate component"
        if face_residual > WELD_M:
            raise AssertionError(f"Envelope does not contain all original vertices of {name}")
        parts.append((shape, local, np.ones(3)))
        records.append({"shape": name, "method": method, "source_triangles": face_count,
                        "source_vertices": len(vertices), "max_support_plane_residual_m": face_residual})
    if sum(r["source_triangles"] for r in records) != len(triangles):
        raise AssertionError(f"Envelope does not cover all original triangles of {visual.path}")
    return parts, records


def controls(torso, waist, pair):
    """Use the original triangles to verify first pose and overlap/separation controls."""
    wa_mesh, wa_local = waist
    fallbacks = Counter()

    def check(q, shift):
        transform = chain_poses(IDENTITY, pair.chain, q)[-1]
        translation = np.eye(4)
        translation[3, :3] = shift
        wa_mesh.transform(wa_local @ translation)
        draw = []
        for t_mesh, t_local in torso:
            t_mesh.transform(t_local @ transform.T)
            intersects = bool(fcl.collide(t_mesh.object, wa_mesh.object, fcl.CollisionRequest(),
                                          fcl.CollisionResult()))
            draw.append({"prim": t_mesh.path, "intersection": intersects,
                         "unsigned_surface_distance_m": float(
                             fcl.distance(t_mesh.object, wa_mesh.object, fcl.DistanceRequest(),
                                          fcl.DistanceResult()))})
        other = JointPair.pose(pair.moving, transform)
        fixed = [part.shape.pose(part.rotation, part.object.getTranslation() + shift) for part in pair.fixed]
        matched = [(a, b) for a in other for b in fixed]
        envelope = _minimum(matched, CONTACT_TOLERANCE, fallbacks)
        if envelope["collision"]:
            all_colliding = []
            for a, b in matched:
                hit = _minimum([(a, b)], CONTACT_TOLERANCE, fallbacks)
                if hit["collision"]:
                    all_colliding.append({"pair": hit["collision_pair"],
                                          "signed_distance_m": hit["collision_distance_m"]})
            envelope["all_colliding_components"] = all_colliding
        return {"waist_roll_pitch_deg": np.rad2deg(q).tolist(), "waist_synthetic_translation_m": shift.tolist(),
                "original_triangle_pairs": draw, "torso_component_hulls_vs_original_waist_hull": envelope}

    rest = np.zeros(2)
    first = check(rest, np.zeros(3))
    positive = None
    for roll_pitch in ((0., 20.), (0., -20.), (-20., 0.), (20., 0.), (-20., 20.)):
        test = check(np.deg2rad(roll_pitch), np.zeros(3))
        if any(row["intersection"] for row in test["original_triangle_pairs"]):
            positive = test
            break
    if positive is None:
        for shift in ((0, 0, .025), (.02, 0, .02), (0, 0, .06)):
            test = check(rest, np.asarray(shift))
            if any(row["intersection"] for row in test["original_triangle_pairs"]):
                positive = test
                break
    negative = check(rest, np.array((.5, 0., 0.)))
    assert positive is not None and positive["torso_component_hulls_vs_original_waist_hull"]["collision"]
    assert not any(row["intersection"] for row in negative["original_triangle_pairs"])
    assert negative["torso_component_hulls_vs_original_waist_hull"]["distance_m"] > 0
    return {"archive_first_pose": first, "original_triangle_intersection_control": positive,
            "separation_control": negative}


def surface_against_fixed_hull(source_visuals, pair, divisions=24):
    """Check whether an original torso mesh point is guaranteed inside the retained waist hull."""
    fixed = pair.fixed
    if len(fixed) != 1:
        raise ValueError("This certificate is only for the single fixed waist fallback hull")
    planes = ConvexHull(fixed[0].points).equations
    normals, bias = planes[:, :3], planes[:, 3]
    sources = [np.unique(mesh.points @ (local[:3, :3].T / mesh.scale).T + local[3, :3], axis=0)
               for mesh, local in source_visuals]
    vertices = np.concatenate(sources)

    def score(points):
        return -(points @ normals.T + bias).max(axis=1)

    pose0 = chain_poses(IDENTITY, pair.chain, np.zeros(2))[-1]
    at_first_pose = vertices @ pose0[:3, :3].T + pose0[:3, 3]
    nominal = score(at_first_pose)
    deepest = np.argsort(nominal)[-1024:]
    borders = [np.linspace(*limits, divisions + 1) for limits in pair.limits]
    cells = []
    for i, j in product(range(divisions), repeat=2):
        interval = np.array((borders[0][i:i+2], borders[1][j:j+2]))
        delta = np.diff(interval, axis=1)[:, 0] / 2
        center = interval.mean(axis=1)
        axes = []
        pose = IDENTITY
        for member, q in zip(pair.chain, center):
            frame = pose @ member.before
            axes.append((frame[:3, 3], frame[:3, member.axis]))
            pose = frame @ axis_matrix(member.axis, q) @ member.after
        for selected in (deepest, np.arange(len(vertices))):
            points = vertices[selected] @ pose[:3, :3].T + pose[:3, 3]
            lower = score(points)
            travel = np.zeros(len(points))
            for (point, direction), halfwidth in zip(axes, delta):
                radius = np.linalg.norm(np.cross(points - point, direction), axis=1)
                travel += 2 * radius * np.sin(halfwidth / 2)
            guaranteed = lower - travel
            best = int(guaranteed.argmax())
            if guaranteed[best] > CONTACT_TOLERANCE:
                break
        source_index = int(np.searchsorted(np.cumsum([len(points) for points in sources]), selected[best],
                                           side="right"))
        cells.append({"joint_intervals_deg": np.rad2deg(interval).tolist(),
                      "torso_local_visual_vertex_m": vertices[selected[best]].tolist(),
                      "source_prim": source_visuals[source_index][0].path,
                      "minimum_included_depth_bound_m": float(guaranteed[best]),
                      "included_depth_at_cell_center_m": float(lower[best]),
                      "max_motion_bound_m": float(travel[best])})
    return {"source_vertices": len(vertices), "first_pose_vertices_inside": int((nominal > 0).sum()),
            "first_pose_deepest_vertex_depth_m": float(nominal.max()),
            "first_pose_deepest_torso_local_vertex_m": vertices[int(nominal.argmax())].tolist(),
            "cells": len(cells), "certified_cells": sum(x["minimum_included_depth_bound_m"] > CONTACT_TOLERANCE
                                                       for x in cells),
            "minimum_certified_depth_bound_m": min(x["minimum_included_depth_bound_m"] for x in cells),
            "witness_cells": cells,
            "basis": "An original torso surface vertex is inside all supporting planes of the fixed waist hull. "
                     "The sum of angular chord bounds limits its motion through each closed joint-angle cell."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "collision_followup_refine.json")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    experiment = Experiment()
    archive = read_archive()
    replay_sample(experiment, archive, 0)
    model = CollisionGeometry(experiment.floor, experiment.floor.box_size, experiment.robots)
    cache = UsdGeom.XformCache(experiment.time_code)
    torso = list(sources(experiment, cache, TORSO))
    waist, = sources(experiment, cache, WAIST_YAW)
    parts, component_records = [], []
    for mesh, _ in torso:
        hulls, records = component_envelope(mesh)
        component_records.extend(records)
        parts.extend(hulls)
    original_waist = bound_parts(model, "Lead", WAIST_YAW, cache)
    pair = JointPair(original_waist, parts, experiment.robots["Lead"].waist[1:])
    print(f"Covered all source triangles in {len(parts)} conservative torso components", flush=True)
    stats, angles, distances = pair.grid(25)
    result = {
        "method": "Torso component hulls experimentally substitute only for the torso-to-waist-yaw pair. "
                  "The waist fallback and every other original collision check are unchanged.",
        "component_topology_weld_m": WELD_M,
        "component_coverage": component_records,
        "controls": controls(torso, waist, pair),
        "component_hull_sweep": stats,
        "retained_waist_hull_certificate": surface_against_fixed_hull(torso, pair),
        "distance_fallbacks": dict(pair.fallbacks),
    }
    certificate = result["retained_waist_hull_certificate"]
    print(f"Selected pair still collides in {stats['collision_samples']}/{stats['samples']} sweep poses. "
          f"Raw torso vertices inside waist hull certified in {certificate['certified_cells']}/{certificate['cells']} cells",
          flush=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(args.output.with_suffix(".npz"), roll_pitch_rad=angles, signed_clearance_m=distances)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
