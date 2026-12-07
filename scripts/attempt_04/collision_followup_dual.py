"""Compare two-sided component and locally refined solid envelopes for the waist pair."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from pxr import UsdGeom
from scipy.ndimage import binary_fill_holes
from scipy.spatial import cKDTree

from collision import Experiment, OUTPUT, read_archive, replay_sample
from collision_followup import IDENTITY, JointPair, TORSO, WAIST_YAW
from collision_followup_refine import WELD_M, component_envelope, controls, sources
from g1_pose import chain_poses


def asset_triangles(mesh, matrix):
    rotation = matrix[:3, :3].T / mesh.scale
    points = mesh.points @ rotation.T + matrix[3, :3]
    return points, mesh.faces


def cap_source_boundary(mesh, local):
    """Cap simple odd-valence loops and retain every original source triangle."""
    points, faces = asset_triangles(mesh, local)
    _, representatives, mapping = np.unique(np.rint(points / WELD_M).astype(np.int64),
                                            axis=0, return_inverse=True, return_index=True)
    edges = np.sort(mapping[faces][:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2), axis=1)
    unique, valence = np.unique(edges, axis=0, return_counts=True)
    odd = unique[valence % 2 == 1]
    neighbours = defaultdict(list)
    for a, b in odd:
        neighbours[a].append(b)
        neighbours[b].append(a)
    if any(len(linked) != 2 for linked in neighbours.values()):
        raise ValueError(f"Source boundary does not consist of simple cycles at {mesh.path}")
    remaining = set(neighbours)
    caps, records = [], []
    while remaining:
        start = min(remaining)
        loop = [start]
        prev = start
        current = min(neighbours[start])
        while current != start:
            loop.append(current)
            next_node = next(node for node in neighbours[current] if node != prev)
            prev, current = current, next_node
        remaining.difference_update(loop)
        ring = points[representatives[loop]]
        center = ring.mean(axis=0)
        cap = np.stack((np.repeat(center[None, :], len(ring), axis=0), ring, np.roll(ring, -1, axis=0)), axis=1)
        caps.append(cap)
        records.append({"vertices_body_xyz_m": ring.tolist(), "diameter_m": float(np.linalg.norm(
            ring[:, None, :] - ring[None, :, :], axis=-1).max())})
    boundary = np.concatenate(caps, axis=0) if caps else np.empty((0, 3, 3))
    return np.concatenate((points[faces], boundary)), {
        "prim": mesh.path, "original_triangles": len(faces), "nonmanifold_welded_edges": int((valence > 2).sum()),
        "welded_open_edges": len(odd), "cap_triangles": len(boundary), "synthetic_caps": records,
    }


@dataclass
class Voxels:
    lower: np.ndarray
    skin: np.ndarray
    solid: np.ndarray

    @property
    def upper(self):
        return self.lower + self.solid.shape

    def near_centers(self, other, padding):
        lower = np.maximum(self.lower, other.lower - padding)
        upper = np.minimum(self.upper, other.upper + padding)
        if np.any(lower >= upper):
            return np.empty((0, 3))
        overlap = array_region(lower, upper, self.lower)
        return np.argwhere(self.solid[overlap]) + lower


def array_region(lower, upper, grid_origin):
    return tuple(slice(a, b) for a, b in zip(lower - grid_origin, upper - grid_origin))


def mark_triangle_skin(grid, vertices, start, stop, origin, width):
    """Conservative triangle and voxel SAT with a 2 nm geometric allowance."""
    region = array_region(start, stop + 1, origin)
    if np.prod(stop - start + 1) <= 2:
        grid[region] = True
        return
    local = grid[region]
    need = np.argwhere(~local)
    if not len(need):
        return
    centers = (need + start + .5) * width
    edges = np.roll(vertices, -1, axis=0) - vertices
    axes = np.vstack((np.cross(edges[0], edges[1]), np.cross(edges[:, None, :], np.eye(3)).reshape(-1, 3)))
    lengths = np.linalg.norm(axes, axis=1)
    normals = axes[lengths > 1e-16] / lengths[lengths > 1e-16, None]
    projection = vertices @ normals.T
    radius = (width / 2.) * np.abs(normals).sum(axis=1) + 2 * WELD_M
    dots = centers @ normals.T
    present = ((projection.min(axis=0) - radius <= dots)
               & (dots <= projection.max(axis=0) + radius)).all(axis=1)
    local[tuple(need[present].T)] = True


def rasterize(triangles, width, narrow_roi):
    # Every original vertex and interpolated triangle point is covered. The
    # shared grid also contains the 1 nm welded seam perturbations.
    mins = np.floor((triangles.min(axis=1) - 2 * WELD_M) / width).astype(int)
    maxs = np.floor((triangles.max(axis=1) + 2 * WELD_M) / width).astype(int)
    origin = mins.min(axis=0) - 1
    upper = maxs.max(axis=0) + 2
    occupied = np.zeros(upper - origin, dtype=bool)
    for tri, start, stop in zip(triangles, mins, maxs):
        if narrow_roi is not None and np.all(stop >= narrow_roi[0]) and np.all(start <= narrow_roi[1]):
            mark_triangle_skin(occupied, tri, start, stop, origin, width)
        else:
            occupied[array_region(start, stop + 1, origin)] = True
    return Voxels(origin, occupied, binary_fill_holes(occupied))


def clearance(a, b, width):
    lower = np.maximum(a.lower, b.lower)
    upper = np.minimum(a.upper, b.upper)
    same_cell = 0
    overlap_detail = {}
    if np.all(upper > lower):
        rai = array_region(lower, upper, a.lower)
        rbi = array_region(lower, upper, b.lower)
        both = a.solid[rai] & b.solid[rbi]
        same_cell = int(both.sum())
        if same_cell:
            overlap_counts = {
                "both_source_surface_envelopes": int((both & a.skin[rai] & b.skin[rbi]).sum()),
                "only_torso_interior_fill": int((both & ~a.skin[rai] & b.skin[rbi]).sum()),
                "only_waist_interior_fill": int((both & a.skin[rai] & ~b.skin[rbi]).sum()),
                "both_interiors": int((both & ~a.skin[rai] & ~b.skin[rbi]).sum()),
            }
            cells = np.argwhere(both) + lower
            overlap_detail = {"overlap_by_surface_and_fill": overlap_counts,
                              "overlap_corner_min_m": (cells.min(axis=0) * width).tolist(),
                              "overlap_corner_max_m": ((cells.max(axis=0) + 1) * width).tolist()}
    if same_cell:
        return {"shared_cells": same_cell, "shared_volume_m3": same_cell * width ** 3,
                "certified_positive_clearance_lower_bound_m": 0.0, **overlap_detail}

    # Distance between centres minus the two circumscribed radii bounds the
    # physical distance between voxel boxes. The crop omits only distant boxes.
    pad = int(np.ceil(.020 / width)) + 2
    ac = a.near_centers(b, pad)
    bc = b.near_centers(a, pad)
    box_gap = np.maximum(np.maximum(a.lower - b.upper, b.lower - a.upper), 0)
    outer_bound = float(np.linalg.norm(box_gap) * width)
    centre_dist = float(cKDTree(bc).query(ac, k=1)[0].min()) if len(ac) and len(bc) else float(pad)
    centre_bound = width * max(0., min(centre_dist - np.sqrt(3), pad - 1))
    return {"shared_cells": 0, "shared_volume_m3": 0.0,
            "certified_positive_clearance_lower_bound_m": max(outer_bound, centre_bound)}


def rigidly_move(triangles, pose):
    return triangles @ pose[:3, :3].T + pose[:3, 3]


def compare_solid(torso, waist, pose, shift, width, narrow):
    a, b = rigidly_move(torso, pose), waist + shift

    def local_roi(other):
        return np.vstack((np.floor((other.min(axis=(0, 1)) - .01) / width),
                          np.ceil((other.max(axis=(0, 1)) + .01) / width))) if narrow else None

    av = rasterize(a, width, local_roi(b))
    bv = rasterize(b, width, local_roi(a))
    return {
        "voxel_width_m": width, "exact_triangle_box_sat_near_other_body": narrow,
        "torso_skin_voxels": int(av.skin.sum()), "torso_solid_voxels": int(av.solid.sum()),
        "waist_skin_voxels": int(bv.skin.sum()), "waist_solid_voxels": int(bv.solid.sum()),
        **clearance(av, bv, width),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "collision_followup_dual.json")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    experiment = Experiment()
    archive = read_archive()
    replay_sample(experiment, archive, 0)
    cache = UsdGeom.XformCache(experiment.time_code)
    torso = list(sources(experiment, cache, TORSO))
    waist, = sources(experiment, cache, WAIST_YAW)
    sources_closed = [cap_source_boundary(mesh, local) for mesh, local in (*torso, waist)]
    ts_closed = np.concatenate([points for points, _ in sources_closed[:-1]])
    ws_closed = sources_closed[-1][0]
    ts_parts, ts_stats = zip(*(component_envelope(mesh) for mesh, _ in torso))
    ws_parts, ws_stats = component_envelope(waist[0])
    pair = JointPair(ws_parts, sum(ts_parts, []), experiment.robots["Lead"].waist[1:])
    stats, angles, distances = pair.grid(17)
    comparison = controls(torso, waist, pair)
    for case, values in comparison.items():
        values["torso_and_waist_component_hulls"] = values.pop("torso_component_hulls_vs_original_waist_hull")
        angles_case = np.deg2rad(values["waist_roll_pitch_deg"])
        shift = np.asarray(values["waist_synthetic_translation_m"])
        pose = chain_poses(IDENTITY, pair.chain, angles_case)[-1]
        grids = [compare_solid(ts_closed, ws_closed, pose, shift, .001, False)]
        if case == "archive_first_pose" and not grids[0]["certified_positive_clearance_lower_bound_m"]:
            grids.append(compare_solid(ts_closed, ws_closed, pose, shift, .001, True))
            if not grids[-1]["certified_positive_clearance_lower_bound_m"]:
                grids.append(compare_solid(ts_closed, ws_closed, pose, shift, .0005, True))
        values["capped_mesh_solid_proxies"] = grids
        last = grids[-1]
        print(f"{case}: component {values['torso_and_waist_component_hulls']['distance_m']:.6f} m. "
              f"Solid proxy {last['shared_cells']} shared cells, "
              f"{last['certified_positive_clearance_lower_bound_m']:.6f} m lower bound", flush=True)
    result = {
        "scope": "Only torso-to-waist-yaw self geometry substituted. Stock PhysX geometry and other pairs retain "
                 "their selected rules. The original PhysX articulation has self-collisions disabled.",
        "component_envelope": {"torso": sum(ts_stats, []), "waist": ws_stats, "angle_sweep": stats},
        "capped_solid_scope": "The voxel cover contains every original triangle and synthetic boundary cap. "
                              "Interior fill conservatively includes all cavities closed by those surfaces. "
                              "The result describes the explicitly capped offline mesh reconstruction. "
                              "The source meshes have non-manifold edges and the geometry of the physical joint "
                              "beyond those source surfaces is unverified.",
        "capping_records": [record for _, record in sources_closed], "control_poses": comparison,
    }
    positive = comparison["original_triangle_intersection_control"]["capped_mesh_solid_proxies"][0]
    negative = comparison["separation_control"]["capped_mesh_solid_proxies"][0]
    assert positive["shared_cells"] > 0 and negative["certified_positive_clearance_lower_bound_m"] > 0
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(args.output.with_suffix(".npz"), roll_pitch_rad=angles, signed_clearance_m=distances)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
