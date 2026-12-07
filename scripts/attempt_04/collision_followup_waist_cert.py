"""Certify a capped-mesh waist pair throughout the pitch range used for Experiment 04."""

import argparse
from bisect import bisect_left
from contextvars import ContextVar
from functools import lru_cache
import json
from pathlib import Path

import fcl
import numpy as np
from pxr import UsdGeom

from collision import CollisionGeometry, Experiment, OUTPUT, PairIndices, read_archive, replay_sample
from collision_followup import IDENTITY, TORSO, WAIST_YAW, rigid_body
from collision_followup_dual import cap_source_boundary
from collision_followup_refine import sources
from g1_pose import chain_poses
from geometry import CONTACT_TOLERANCE, _summarize


CERTIFICATE = OUTPUT / "collision_followup_waist_certificate.json"
MOTION = OUTPUT / "grasp_followup_course.npz"
SOLID_BASE = OUTPUT / "collision_followup_dual.json"
ROUNDING_M = 1e-6
ANGLE_KEYS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")


def mesh_bvh(triangles):
    vertices = np.ascontiguousarray(triangles.reshape(-1, 3))
    indices = np.arange(len(vertices), dtype=np.int32).reshape(-1, 3)
    model = fcl.BVHModel()
    model.beginModel(len(vertices), len(indices))
    model.addSubModel(vertices, indices)
    model.endModel()
    return model


def model_for_range(experiment):
    cache = UsdGeom.XformCache(experiment.time_code)
    ts = [cap_source_boundary(mesh, local)[0] for mesh, local in sources(experiment, cache, TORSO)]
    ws = [cap_source_boundary(mesh, local)[0] for mesh, local in sources(experiment, cache, WAIST_YAW)]
    torso = np.concatenate(ts)
    waist = np.concatenate(ws)
    chain = experiment.robots["Lead"].waist[1:]
    pose = chain_poses(IDENTITY, chain, (0., 0.))[-1]
    pitch_frame = chain_poses(IDENTITY, chain[:1], (0.,))[-1] @ chain[1].before
    verts = torso.reshape(-1, 3) @ pose[:3, :3].T + pose[:3, 3]
    vecs = verts - pitch_frame[:3, 3]
    radius = float(np.linalg.norm(np.cross(vecs, pitch_frame[:3, chain[1].axis]), axis=1).max())
    bvh_torso, bvh_waist = mesh_bvh(torso), mesh_bvh(waist)
    waist_obj = fcl.CollisionObject(bvh_waist)

    @lru_cache(maxsize=4096)
    def gap(q):
        transform = chain_poses(IDENTITY, chain, (0., q))[-1]
        fcl_transform = fcl.Transform(transform[:3, :3], transform[:3, 3])
        torso_obj = fcl.CollisionObject(bvh_torso, fcl_transform)
        request = fcl.CollisionRequest()
        if fcl.collide(torso_obj, waist_obj, request, fcl.CollisionResult()):
            return 0.0
        return float(fcl.distance(torso_obj, waist_obj, fcl.DistanceRequest(), fcl.DistanceResult()))

    return radius, gap


def certify_range(pitch_range, radius, gap):
    stack = [tuple(pitch_range)]
    cells = []
    while stack:
        left, right = stack.pop()
        center = (left + right) / 2
        surface = gap(center)
        travel = 2 * radius * np.sin((right - left) / 4.)
        lower = surface - travel - ROUNDING_M
        if lower >= CONTACT_TOLERANCE or right - left <= 1e-5 or surface <= CONTACT_TOLERANCE:
            cells.append({"pitch_interval_rad": [left, right], "center_pitch_rad": center,
                          "capped_surface_gap_at_center_m": surface, "maximum_excursion_m": float(travel),
                          "conservative_gap_lower_bound_m": float(lower), "certified": bool(lower >= CONTACT_TOLERANCE)})
        else:
            stack.extend(((center, right), (left, center)))
    return cells


def load_motion_angles(path):
    with np.load(path, allow_pickle=False) as archive:
        indices = [int(np.flatnonzero(archive["joint_name"] == n)[0]) for n in ANGLE_KEYS]
        angles = archive["joint_angle_rad"][..., indices]
    if not np.isfinite(angles).all() or np.any(angles[..., :2] != 0):
        raise ValueError("Certificate derivation requires pure waist pitch about authored axes")
    return angles[..., 2]


class WaistCertificate:
    def __init__(self, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not data["continuous_range_certified"]:
            raise ValueError("The provided waist certificate does not cover a continuous pitch range")
        self.low, self.high = data["pitch_range_rad"]
        self.cells = tuple(data["pitch_cells"])
        self.ends = tuple(row["pitch_interval_rad"][1] for row in self.cells)
        expected = self.low
        margin = data["minimum_continuous_gap_lower_bound_m"]
        if not np.isfinite(margin) or margin < CONTACT_TOLERANCE:
            raise ValueError("Insufficient certified clearance for this checker")
        for row in self.cells:
            left, right = row["pitch_interval_rad"]
            bound = row["conservative_gap_lower_bound_m"]
            if left != expected or right < left or not row["certified"] or not np.isfinite(bound) or bound < margin:
                raise ValueError("Incomplete or invalid pitch cell")
            expected = right
        if expected != self.high:
            raise ValueError("Incomplete certified pitch domain")

    def gap(self, angles):
        if not np.isfinite(angles).all() or any(angle != 0. for angle in angles[:2]):
            return None
        pitch = angles[2]
        if pitch < self.low or pitch > self.high:
            return None
        return self.cells[bisect_left(self.ends, pitch)]["conservative_gap_lower_bound_m"]


class ScopedSelfChecks:
    def __init__(self, role, original, retained, context):
        self.role = role
        self.original = original
        self.retained = retained
        self.context = context

    def summary(self, a, b, fallbacks):
        gap = self.context.get().get(self.role)
        if gap is None:
            return self.original.summary(a, b, fallbacks)
        distance = self.retained.summary(a, b, fallbacks)
        if distance["distance_m"] is None or gap < distance["distance_m"]:
            pair = f"{self.role}/torso_link@certified_capped_mesh", f"{self.role}/waist_yaw_link@certified_capped_mesh"
            replacement = _summarize([(gap, pair, False)], CONTACT_TOLERANCE)
            for key in ("collision", "collision_pair", "collision_distance_m"):
                replacement[key] = distance[key]
            return replacement
        return distance


class CertifiedWaistGeometry(CollisionGeometry):
    """Use the revised pair only for known, directly verified joint poses."""

    def __init__(self, floor, box_size, robots, *, certificate_path=CERTIFICATE, **kwargs):
        super().__init__(floor, box_size, robots, **kwargs)
        self.waist_certificate = WaistCertificate(certificate_path)
        self.waist_pose_context = ContextVar("waist_pose_context", default={})
        self.waist_joints = {role: robot.waist[1:] for role, robot in robots.items()}
        self.waist_bodies = {}
        for role, parts in self.self_parts.items():
            body = [rigid_body(part.owner) for part in parts]
            names = [p.GetName() for p in body]
            self.waist_bodies[role] = body[names.index(WAIST_YAW)], body[names.index(TORSO)]
            original = self.new_self[role]
            retained = [(i, j) for i, j in zip(original.i, original.j) if {names[i], names[j]} != {WAIST_YAW, TORSO}]
            if len(retained) == len(original.i):
                raise ValueError("No authored torso-to-waist pairs matched the intended certificate scope")
            self.new_self[role] = ScopedSelfChecks(role, original, PairIndices(retained), self.waist_pose_context)

    def certifying_poses(self, time_code, samples):
        cache = UsdGeom.XformCache(time_code)
        selected = {}
        for role, (waist, torso) in self.waist_bodies.items():
            joints = getattr(samples.get(role), "joints", None)
            if joints is None or any(key not in joints for key in ANGLE_KEYS):
                continue
            angles = np.asarray([joints[k] for k in ANGLE_KEYS], dtype=float)
            gap = self.waist_certificate.gap(angles)
            if gap is None:
                continue
            actual = cache.GetLocalToWorldTransform(torso) * cache.GetLocalToWorldTransform(waist).GetInverse()
            expected = chain_poses(IDENTITY, self.waist_joints[role], angles[1:])[-1]
            if np.allclose(np.asarray(actual).T, expected, atol=5e-8, rtol=0):
                selected[role] = gap
        return selected

    def check(self, time_code, samples, **kwargs):
        selected = self.certifying_poses(time_code, samples)
        token = self.waist_pose_context.set(selected)
        try:
            return super().check(time_code, samples, **kwargs)
        finally:
            self.waist_pose_context.reset(token)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", type=Path, default=MOTION)
    parser.add_argument("--base-proof", type=Path, default=SOLID_BASE)
    parser.add_argument("--output", type=Path, default=CERTIFICATE)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.base_proof.read_text(encoding="utf-8"))
    control = data["control_poses"]
    initial = control["archive_first_pose"]["capped_mesh_solid_proxies"][-1]
    positive = control["original_triangle_intersection_control"]["capped_mesh_solid_proxies"][-1]
    negative = control["separation_control"]["capped_mesh_solid_proxies"][-1]
    if not initial["certified_positive_clearance_lower_bound_m"] or not positive["shared_cells"] or negative["shared_cells"]:
        raise ValueError("Capped mesh base placement and geometry controls are required")
    angles = load_motion_angles(args.motion)
    pitch_range = float(angles.min()), float(angles.max())
    if pitch_range[0] != 0.:
        raise ValueError("The certified angular path must include the solid-separation base pose at pitch zero")
    experiment = Experiment()
    replay_sample(experiment, read_archive(), 0)
    radius, gap = model_for_range(experiment)
    cells = certify_range(pitch_range, radius, gap)
    data = {
        "motion": args.motion.as_posix(), "base_placement_proof": args.base_proof.as_posix(),
        "motion_samples": len(angles), "yaw_roll_rad": [0., 0.], "pitch_range_rad": pitch_range,
        "pitch_circumradius_m": radius, "numerical_allowance_m": ROUNDING_M,
        "base_pose_solid_gap_lower_bound_m": initial["certified_positive_clearance_lower_bound_m"],
        "source": "The initial capped meshes separate as solids. Their boundary triangles remain separated "
                  "throughout connected pure-pitch intervals by a rotation-motion bound. Solid containment "
                  "or intersection cannot change along that interval without a boundary crossing.",
        "scope": "Offline capped mesh proxy only for waist-yaw against torso. All other pairs use the original rules.",
        "pitch_cells": cells, "continuous_range_certified": all(row["certified"] for row in cells),
        "minimum_continuous_gap_lower_bound_m": min(row["conservative_gap_lower_bound_m"] for row in cells),
    }
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Pitch interval {pitch_range} rad. Certified {sum(row['certified'] for row in cells)}/{len(cells)} cells. "
          f"Worst lower bound {data['minimum_continuous_gap_lower_bound_m']:.6f} m", flush=True)
    if data["continuous_range_certified"]:
        loaded = WaistCertificate(args.output)
        assert loaded.gap((0., 0., pitch_range[0])) is not None and loaded.gap((0., 0., pitch_range[1])) is not None
        assert loaded.gap((0., 0., pitch_range[1] + .01)) is None


if __name__ == "__main__":
    main()
