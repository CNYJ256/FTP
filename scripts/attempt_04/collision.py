"""Calibrate stock G1 collision geometry on the unchanged Attempt 03 motion."""

import argparse
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import fcl
import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull

SCRIPTS = Path(__file__).resolve().parents[1]
ROOT = SCRIPTS.parent
for folder in ("attempt_03", "attempt_02", "attempt_01"):
    directory = str(SCRIPTS / folder)
    if directory not in sys.path:
        sys.path.append(directory)

from g1_pose import axis_matrix
from geometry import (
    CONTACT_TOLERANCE, Geometry, Posed, Shape, _closest, _convex,
    _minimum, _pair_distance, _robot_shapes, _summarize, _triangle_mesh,
)
from isaac_capture import g1_asset
from replay import apply_robot_pose
from run import Experiment, OUTPUT as ATTEMPT03
from trajectory import Course, ROLES, SIDES


OUTPUT = ROOT / "data/attempt_04"
PHYSICS = "PhysX"


class RoundShape(Shape):
    """Exact FCL sphere or cylinder with pose-dependent exact AABB extrema."""

    def pose(self, rotation, translation):
        directions = np.vstack((rotation, -rotation))
        if isinstance(self.geometry, fcl.Sphere):
            support = directions * self.geometry.radius
        else:
            support = np.zeros_like(directions)
            norm = np.linalg.norm(directions[:, :2], axis=1)
            np.divide(directions[:, :2], norm[:, None], out=support[:, :2], where=norm[:, None] > 0)
            support[:, :2] *= self.geometry.radius
            support[:, 2] = np.sign(directions[:, 2]) * self.geometry.lz / 2
        points = support @ rotation.T + translation
        collision = fcl.CollisionObject(self.geometry, fcl.Transform(rotation, translation))
        return Posed(self, collision, points.min(axis=0), points.max(axis=0), rotation, points)


@dataclass
class Collider:
    path: str
    body: str
    local: np.ndarray
    scale: np.ndarray
    shape: Shape
    resolved: Usd.Prim
    kind: str
    parameters: dict

    def pose(self, cache, body=None):
        matrix = self.local @ np.asarray(cache.GetLocalToWorldTransform(body or self.resolved))
        return self.shape.pose(matrix[:3, :3].T / self.scale, matrix[3, :3])

    def record(self):
        return {
            "prim": str(self.resolved.GetPath()) + self.path[len(self.body):],
            "body": str(self.resolved.GetPath()),
            "kind": self.kind,
            "body_local_transform_usd_row_major": self.local.tolist(),
            "parameters": self.parameters,
        }


def stock_asset(variant):
    stage = Usd.Stage.Open(g1_asset())
    stage.SetEditTarget(stage.GetSessionLayer())
    asset = stage.GetDefaultPrim()
    if not asset.GetVariantSet("Physics").SetVariantSelection(variant):
        raise ValueError(f"Unavailable authored G1 physics variant {variant}")
    return stage, asset


def source_joint_rules(asset):
    paths = Usd.TraverseInstanceProxies()
    masters, moving, authored = {}, [], []
    for prim in Usd.PrimRange(asset, paths):
        if prim.HasAPI(UsdPhysics.FilteredPairsAPI):
            targets = UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets()
            authored.extend((str(prim.GetPath()), str(target)) for target in targets)
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        parent, child = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if len(parent) != 1 or len(child) != 1:
            continue
        pair = str(parent[0]), str(child[0])
        if prim.IsA(UsdPhysics.FixedJoint):
            masters[pair[1]] = pair[0]
        else:
            moving.append((prim.GetName(), *pair))
    return masters, moving, authored


def welded(path, masters):
    while path in masters:
        path = masters[path]
    return path


def collider_geometry(prim, scale):
    kind = prim.GetTypeName()
    if kind == "Mesh":
        approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
        if approximation != "convexHull":
            raise ValueError(f"Unknown mesh collision approximation at {prim.GetPath()}: {approximation}")
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float) * scale
        vertices = points[ConvexHull(points).vertices]
        return Shape("", _convex(vertices), vertices), {"approximation": approximation,
                                                       "hull_vertices": len(vertices)}
    if kind == "Cube":
        dimensions = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) * scale
        return Shape.box("", dimensions), {"dimensions_m": dimensions.tolist()}
    if kind == "Sphere" and np.allclose(scale, scale[0]):
        radius = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get()) * scale[0]
        vertices = np.vstack((np.eye(3), -np.eye(3))) * radius
        return RoundShape("", fcl.Sphere(radius), vertices), {"radius_m": radius}
    if kind == "Cylinder" and np.isclose(scale[0], scale[1]):
        cylinder = UsdGeom.Cylinder(prim)
        if cylinder.GetAxisAttr().Get() == "Z":
            radius = float(cylinder.GetRadiusAttr().Get()) * scale[0]
            length = float(cylinder.GetHeightAttr().Get()) * scale[2]
            a = np.arange(32) * np.pi / 16
            rim = np.column_stack((radius * np.cos(a), radius * np.sin(a), np.full(len(a), length / 2)))
            return RoundShape("", fcl.Cylinder(radius, length), np.vstack((rim, rim * (1, 1, -1)))), {
                "radius_m": radius, "height_m": length, "axis": "Z",
            }
    raise ValueError(f"Unsupported authored collider {kind} or scale at {prim.GetPath()}: {scale}")


@lru_cache(maxsize=2)
def authored_model(variant):
    stage, asset = stock_asset(variant)
    masters, moving, usd_filtered = source_joint_rules(asset)
    cache = UsdGeom.XformCache()
    colliders = []
    for prim in Usd.PrimRange(asset, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        body = _closest(prim, lambda p: p.HasAPI(UsdPhysics.RigidBodyAPI))
        if body == prim:
            raise ValueError(f"Missing rigid body for {prim.GetPath()}")
        local = np.asarray(cache.GetLocalToWorldTransform(prim)
                           * cache.GetLocalToWorldTransform(body).GetInverse())
        scale = np.linalg.norm(local[:3, :3], axis=1)
        axes = local[:3, :3] / scale[:, None]
        if not np.allclose(axes @ axes.T, np.eye(3), atol=1e-8) or np.linalg.det(axes) <= 0:
            raise ValueError(f"Sheared or reflected G1 collision transform {prim.GetPath()}")
        shape, params = collider_geometry(prim, scale)
        colliders.append(Collider(str(prim.GetPath()), str(body.GetPath()), local, scale, shape, body,
                                  prim.GetTypeName(), params))
    return stage, asset, colliders, masters, moving, usd_filtered


@dataclass
class Part:
    shape: Shape
    owner: Usd.Prim
    local: np.ndarray
    scale: np.ndarray

    def pose(self, cache):
        matrix = self.local @ np.asarray(cache.GetLocalToWorldTransform(self.owner))
        return self.shape.pose(matrix[:3, :3].T / self.scale, matrix[3, :3])


class VisualSurfaces:
    """Cache original triangle meshes and use the source draw transforms per pose."""

    def __init__(self, visual_parts):
        self.sources = {item[2].name: item for item in visual_parts}
        self.meshes = {}

    def intersection(self, names, cache):
        objects = []
        for name in names:
            prim, scale, _ = self.sources[name]
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
            if name not in self.meshes:
                self.meshes[name] = _triangle_mesh(prim, scale)
            transform = fcl.Transform(matrix[:3, :3].T / scale, matrix[3, :3])
            objects.append(fcl.CollisionObject(self.meshes[name], transform))
        return bool(fcl.collide(*objects, fcl.CollisionRequest(), fcl.CollisionResult()))


def physical_parts(role, robot, variant):
    _, asset, colliders, masters, joints, filtered = authored_model(variant)
    source = str(asset.GetPath())
    target = str(robot.asset_path)

    def rename(path):
        if not path.startswith(source + "/"):
            raise ValueError(f"Expected G1-local rigid body path: {path}")
        return target + path[len(source):]

    counts = Counter(c.body for c in colliders)
    parts = []
    for record in colliders:
        body = robot.stage.GetPrimAtPath(Sdf.Path(rename(record.body)))
        if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"Missing corresponding posed rigid body {rename(record.body)}")
        name = f"{role}/{body.GetName()}"
        if counts[record.body] > 1:
            name += "/" + "/".join(record.path[len(record.body) + 1:].split("/")[1:])
        kind = type(record.shape)
        hand = next(((role, side) for side in SIDES if body.GetName().startswith(f"{side}_hand_")), None)
        foot = next((side for side in SIDES if body.GetName() == f"{side}_ankle_roll_link"), None)
        shape = kind(f"{name}@{variant}", record.shape.geometry, record.shape.vertices,
                     rename(welded(record.body, masters)), hand, foot)
        parts.append(Part(shape, body, record.local, record.scale))
    adjacent = {frozenset((rename(welded(a, masters)), rename(welded(b, masters)))) for _, a, b in joints}
    explicit = {frozenset((rename(a), rename(b))) for a, b in filtered}
    return parts, adjacent, explicit


class PairIndices:
    """Static pairing with an AABB lower bound and exact distance where required."""

    def __init__(self, pairs):
        self.i, self.j = np.asarray(pairs, dtype=np.intp).reshape(-1, 2).T

    def distances(self, a, b, fallbacks, *, all_overlaps=False):
        if not len(self.i):
            return
        gap = np.maximum(0, np.maximum(a.lower[self.i] - b.upper[self.j], b.lower[self.j] - a.upper[self.i]))
        bounds = np.einsum("ij,ij->i", gap, gap)
        nearest = float("inf")
        for k in np.argsort(bounds):
            bound = bounds[k]
            if bound > (0 if all_overlaps else nearest):
                break
            left, right = a.parts[self.i[k]], b.parts[self.j[k]]
            distance = _pair_distance(left, right, np.sqrt(bound), fallbacks)
            nearest = min(nearest, max(0., distance) ** 2)
            yield distance, (left.shape.name, right.shape.name), False

    def summary(self, a, b, fallbacks):
        return _summarize(self.distances(a, b, fallbacks), CONTACT_TOLERANCE)


class PosedParts:
    def __init__(self, parts):
        self.parts = parts
        self.lower = np.asarray([part.lower for part in parts])
        self.upper = np.asarray([part.upper for part in parts])


def cross(n, m):
    return [(i, j) for i in range(n) for j in range(m)]


class CollisionGeometry(Geometry):
    """Authored physical self/sole checks plus physical and visual external checks."""

    def __init__(self, floor, box_size, robots, *, variant=PHYSICS, **kwargs):
        super().__init__(floor, box_size, robots, **kwargs)
        self.variant = variant
        self.physical = {}
        self.self_parts = {}
        self.self_filters = {}
        self.new_self = {}
        self.wall_pairs = {}
        self.package_pairs = {}
        self.wall_geometry = PosedParts(self.walls)
        self.carton_wall = PairIndices(cross(len(self.package), len(self.walls)))
        self.external_shapes = {}
        for role, robot in robots.items():
            physical, adjacent, explicit = physical_parts(role, robot, variant)
            visual = [Part(shape, prim, np.eye(4), scale) for prim, scale, shape in self.parts[role]]
            physical_bodies = {str(p.owner.GetPath()) for p in physical}
            fallback = [p for p in visual if str(_closest(
                p.owner, lambda prim: prim.HasAPI(UsdPhysics.RigidBodyAPI)).GetPath()) not in physical_bodies]
            self.physical[role] = physical
            self.self_parts[role] = physical + fallback
            self.external_shapes[role] = [p.shape for p in physical + visual]
            shapes = [part.shape for part in self.self_parts[role]]
            checked, excluded = [], []
            for j, a in enumerate(shapes):
                for i, b in enumerate(shapes[:j]):
                    pair = frozenset((a.link, b.link))
                    if a.link == b.link:
                        reason = "same body or authored fixed joint"
                    elif pair in adjacent:
                        reason = "one authored revolute joint"
                    elif pair in explicit:
                        reason = "authored USD filtered pair"
                    else:
                        checked.append((i, j))
                        continue
                    excluded.append({"pair": [a.name, b.name], "reason": reason})
            self.self_filters[role] = excluded
            self.new_self[role] = PairIndices(checked)
            self.wall_pairs[role] = PairIndices(cross(len(self.external_shapes[role]), len(self.walls)))
            for allowed in (False, True):
                self.package_pairs[role, allowed] = PairIndices([
                    (i, j) for i, a in enumerate(self.external_shapes[role]) for j, (b, _) in enumerate(self.package)
                    if not (allowed and a.hand is not None and a.hand == b.hand)
                ])
        self.robot_pair = PairIndices(cross(len(self.external_shapes["Lead"]), len(self.external_shapes["Follow"])))

    def posed_parts(self, time_code, model="physics"):
        cache = UsdGeom.XformCache(time_code)
        return self._posed(cache, model)

    def _posed(self, cache, model):
        if model == "physics":
            return {role: [p.pose(cache) for p in parts] for role, parts in self.physical.items()}
        if model == "self":
            return {role: [p.pose(cache) for p in parts] for role, parts in self.self_parts.items()}
        visual = {role: [Part(shape, prim, np.eye(4), scale).pose(cache) for prim, scale, shape in parts]
                  for role, parts in self.parts.items()}
        if model == "visual":
            return visual
        if model == "external":
            return {role: [p.pose(cache) for p in self.physical[role]] + parts for role, parts in visual.items()}
        raise ValueError(f"Unknown G1 clearance model {model}")

    def check(self, time_code, samples, *, allow_grip=False, allow_box_floor=False, support_feet=None,
              contact_filter=None):
        box = next(iter(samples.values()))
        rotation = axis_matrix(2, np.deg2rad(box.box_yaw))[:3, :3]
        carton = PosedParts([shape.pose(rotation, rotation @ center + box.box_center)
                             for shape, center in self.package])
        cache = UsdGeom.XformCache(time_code)
        external = {role: PosedParts(parts) for role, parts in self._posed(cache, "external").items()}
        all_parts = {"Carton": carton, **external}
        self.bounds = {k: (p.lower.min(axis=0), p.upper.max(axis=0)) for k, p in all_parts.items()}
        checks = {"Carton_wall": self.carton_wall.summary(carton, self.wall_geometry, self.solver_fallbacks)}
        for role, parts in external.items():
            checks[f"{role}_wall"] = self.wall_pairs[role].summary(parts, self.wall_geometry, self.solver_fallbacks)
        moving = sum((p.parts for p in all_parts.values()), [])
        for door in ("d01", "d02"):
            name = f"{door}_lintel"
            pairs = [(p, self.lintels[name]) for p in moving] if name in self.lintels else []
            checks[name] = _minimum(pairs, CONTACT_TOLERANCE, self.solver_fallbacks)
        checks["inter_robot"] = self.robot_pair.summary(external["Lead"], external["Follow"], self.solver_fallbacks)
        for role, source in external.items():
            parts = source.parts
            count = len(self.physical[role])
            fallback = [p.pose(cache) for p in self.self_parts[role][count:]]
            internal = PosedParts(parts[:count] + fallback)
            checks[f"{role}_self"] = self.new_self[role].summary(internal, internal, self.solver_fallbacks)
            if contact_filter is None:
                # Preserve the old grip exclusion for the unchanged-motion model comparison.
                allowed = allow_grip.get(role, False) if isinstance(allow_grip, Mapping) else allow_grip
                pairs = self.package_pairs[role, bool(allowed)]
            else:
                pairs = PairIndices([(i, j) for i, a in enumerate(parts) for j, b in enumerate(carton.parts)
                                     if not contact_filter(role, a.shape, b.shape)])
            checks[f"{role}_package"] = pairs.summary(source, carton, self.solver_fallbacks)
            feet = [(p.lower[2], (p.shape.name, "floor"), False) for p in parts[:count] if p.shape.foot]
            checks[f"{role}_foot_floor"] = _summarize(feet, self.ground_tolerance)
            support = () if support_feet is None else support_feet.get(role, ())
            if isinstance(support, Mapping):
                support = [side for side, down in support.items() if down]
            checks[f"{role}_foot_floor"]["support_feet"] = sorted(support)
            checks[f"{role}_body_floor"] = _summarize(
                [(p.lower[2], (p.shape.name, "floor"), False) for p in parts if not p.shape.foot],
                CONTACT_TOLERANCE,
            )
        checks["carton_floor"] = _summarize(
            [(p.lower[2], (p.shape.name, "floor"), False) for p in carton.parts], self.ground_tolerance)
        checks["carton_floor"]["support_allowed"] = bool(allow_box_floor)
        return checks


def read_archive():
    with np.load(ATTEMPT03 / "reference_motion.npz", allow_pickle=False) as archive:
        return dict(archive)


def replay_sample(experiment, archive, index):
    for role_i, role in enumerate(archive["role"]):
        sample_angles = dict(zip(archive["joint_name"], archive["joint_angle_rad"][index, role_i]))
        apply_robot_pose(experiment.robots[role], archive["root_xyz_m"][index, role_i],
                         archive["root_yaw_deg"][index, role_i], sample_angles, experiment.time_code)
    sample = SimpleNamespace(box_yaw=archive["carton_yaw_deg"][index], box_center=archive["carton_xyz_m"][index])
    return {role: sample for role in experiment.robots}


def check_input(course, t):
    return {
        "allow_grip": {role: course.handle_contact(t, role) for role in ROLES},
        "allow_box_floor": course.carton(t)[0][2] - course.box_size[2] / 2 <= 1e-9,
        "support_feet": {role: course.support_at(t, role) for role in ROLES},
    }


def anatomy(parts, link):
    return [p for p in parts if f"/{link}" in p.shape.name]


def closest_link(parts, link_a, link_b, fallbacks):
    return _minimum([(a, b) for a in anatomy(parts, link_a) for b in anatomy(parts, link_b)],
                    CONTACT_TOLERANCE, fallbacks)


def foot_knee(experiment, geometry, stamp):
    result = []
    physical = geometry.posed_parts(experiment.time_code, "physics")
    visual = geometry.posed_parts(experiment.time_code, "visual")
    for role in ROLES:
        for side in SIDES:
            foot, knee = f"{side}_ankle_roll_link", f"{side}_knee_link"
            names = f"{role}/{foot}", f"{role}/{knee}"
            result.append({
                "time_s": stamp, "role": role, "side": side,
                "visual_hulls": closest_link(visual[role], foot, knee, geometry.solver_fallbacks),
                "original_visual_triangles_intersect": experiment.geometry.surface_intersection(
                    names, experiment.time_code),
                "authored_physics": closest_link(physical[role], foot, knee, geometry.solver_fallbacks),
                "revolute_chain": [f"{side}_ankle_pitch_joint", f"{side}_ankle_roll_joint"],
                "filter_rule": "retained for physical self-collision, two revolute joints apart",
            })
    return result


def stock_foot_knee(variant, fallbacks):
    stage, asset, colliders, *_ = authored_model(variant)
    cache = UsdGeom.XformCache()
    # The asset's authored link transforms are checked before G1Pose overrides them.
    class StockPose:
        asset_path = asset.GetPath()
        arms = {}

        def __init__(self):
            self.stage = stage
            self._visual_hulls = []
            for prim in Usd.PrimRange(asset, Usd.TraverseInstanceProxies()):
                if prim.IsA(UsdGeom.Mesh) and "/visuals/" in str(prim.GetPath()):
                    points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
                    self._visual_hulls.append((prim, points[ConvexHull(points).vertices], None))

    original_parts, _ = _robot_shapes("stock", StockPose())
    original = [Part(shape, prim, np.eye(4), scale).pose(cache) for prim, scale, shape in original_parts]
    source_surfaces = VisualSurfaces(original_parts)
    stock = []
    for side in SIDES:
        foot, knee = f"{side}_ankle_roll_link", f"{side}_knee_link"
        wanted = set((foot, knee))
        parts = []
        for record in colliders:
            if record.resolved.GetName() not in wanted:
                continue
            posed = record.pose(cache)
            template = posed.shape
            path = record.path.split("/")[-1]
            posed.shape = Shape(f"stock/{record.resolved.GetName()}/{path}", template.geometry, template.vertices)
            parts.append(posed)
        names = f"stock/{foot}", f"stock/{knee}"
        stock.append({"side": side, "authored_physics": closest_link(parts, foot, knee, fallbacks),
                      "visual_hulls": closest_link(original, foot, knee, fallbacks),
                      "visual_prim_paths": [str(source_surfaces.sources[name][0].GetPath()) for name in names],
                      "original_visual_triangles_intersect": source_surfaces.intersection(names, cache)})
    return stock


def self_conflicts(geometry, time_code):
    result = {}
    for role, parts in geometry.posed_parts(time_code, "self").items():
        posed = PosedParts(parts)
        evaluated = geometry.new_self[role].distances(posed, posed, geometry.solver_fallbacks, all_overlaps=True)
        result[role] = [{"pair": pair, "signed_distance_m": distance}
                        for distance, pair, _ in evaluated if distance < -CONTACT_TOLERANCE]
    return result


def first_pose_review(experiment, geometry):
    """Describe every tested overlap on each model, with original triangle witnesses."""
    cache = UsdGeom.XformCache(experiment.time_code)
    _, asset, colliders, masters, joints, _ = authored_model(geometry.variant)
    joint_graph = joints + [("authored_fixed_joint", parent, child) for child, parent in masters.items()]
    rows = {}
    for role, robot in experiment.robots.items():
        visual_parts = geometry.parts[role]
        source = VisualSurfaces(visual_parts)
        visual_poses = PosedParts([Part(shape, prim, np.eye(4), scale).pose(cache)
                                   for prim, scale, shape in visual_parts])
        physical_by_name = dict(zip((p.shape.name for p in geometry.physical[role]), colliders))
        asset_path = str(asset.GetPath())
        robot_path = str(robot.asset_path)
        visual_by_body = {}
        for name, (prim, _, _) in source.sources.items():
            body = _closest(prim, lambda p: p.HasAPI(UsdPhysics.RigidBodyAPI))
            visual_by_body.setdefault(str(body.GetPath()), []).append(name)

        def original_body(name):
            if name in physical_by_name:
                return physical_by_name[name].body
            prim = source.sources[name][0]
            body = _closest(prim, lambda p: p.HasAPI(UsdPhysics.RigidBodyAPI))
            return asset_path + str(body.GetPath())[len(robot_path):]

        def shape_record(name):
            if name in physical_by_name:
                return physical_by_name[name].record()
            prim = source.sources[name][0]
            body = _closest(prim, lambda p: p.HasAPI(UsdPhysics.RigidBodyAPI))
            local = cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(body).GetInverse()
            return {"prim": asset_path + str(prim.GetPath())[len(robot_path):],
                    "body": original_body(name), "kind": "Visual mesh convex hull",
                    "body_local_transform_usd_row_major": np.asarray(local).tolist()}

        def path_between(start, end):
            queue = [(start, [])]
            visited = {start}
            for node, chain in queue:
                if node == end:
                    return chain
                for name, parent, child in joint_graph:
                    neighbor = child if parent == node else parent if child == node else None
                    if neighbor is not None and neighbor not in visited:
                        queue.append((neighbor, chain + [name]))
                        visited.add(neighbor)
            return None

        row = []
        self_poses = PosedParts([part.pose(cache) for part in geometry.self_parts[role]])
        selected_by_body = {}
        for part in self_poses.parts:
            selected_by_body.setdefault(original_body(part.shape.name), []).append(part)
        for model, pair_set, poses in (
            ("Attempt 03 visual hull", PairIndices(geometry.self_pairs[role]), visual_poses),
            ("Attempt 04 physical hull or fallback", geometry.new_self[role], self_poses),
        ):
            for distance, pair, _ in pair_set.distances(poses, poses, geometry.solver_fallbacks, all_overlaps=True):
                if distance >= -CONTACT_TOLERANCE:
                    continue
                bodies = [original_body(name) for name in pair]
                posed_bodies = [robot_path + body[len(asset_path):] for body in bodies]
                a, b = [visual_by_body.get(body, []) for body in posed_bodies]
                triangles = [{"prims": [str(source.sources[k][0].GetPath()) for k in (x, y)],
                              "intersects": source.intersection((x, y), cache)}
                             for x in a for y in b]
                a, b = [selected_by_body.get(body, []) for body in bodies]
                selected = _minimum([(left, right) for left in a for right in b],
                                    CONTACT_TOLERANCE, geometry.solver_fallbacks)
                if not selected["collision"] and selected["distance_m"] is not None:
                    reason = "Selected body shapes separate; preserve original geometry for external checks"
                elif any(item["intersects"] for item in triangles):
                    reason = "Original draw surfaces also intersect; keep distinct moving bodies checked"
                else:
                    reason = "Hull or primitive overlap; keep conservative failure for distinct moving bodies"
                row.append({"model": model, "pair": pair, "signed_distance_m": distance, "source_bodies": bodies,
                            "source_asset_shapes": [shape_record(name) for name in pair],
                            "joint_chain": path_between(*bodies), "visual_triangles": triangles,
                            "selected_shapes_for_same_body_pair": selected, "reason": reason})
        rows[role] = row
    return rows


def asset_record(variant):
    stage, asset, colliders, masters, joints, filtered = authored_model(variant)
    pelvis = stage.GetPrimAtPath(asset.GetPath().AppendChild("pelvis"))
    rigid = [str(prim.GetPath()) for prim in Usd.PrimRange(asset, Usd.TraverseInstanceProxies())
             if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    colliding = {c.body for c in colliders}
    return {
        "variant": variant, "shape_counts": dict(Counter(c.kind for c in colliders)),
        "self_collisions_enabled_as_authored": bool(pelvis.GetAttribute(
            "physxArticulation:enabledSelfCollisions").Get()),
        "authored_filtered_pairs": filtered,
        "rigid_bodies_without_enabled_shape": sorted(set(rigid) - colliding),
        "fixed_body_map": masters, "moving_joint_connections": joints,
        "colliders": [c.record() for c in colliders],
    }


def physical_model_smoke(fallbacks):
    _, _, colliders, *_ = authored_model(PHYSICS)
    shin = next(c.shape for c in colliders if c.body.endswith("/left_knee_link"))
    sole = next(c.shape for c in colliders if c.body.endswith("/left_ankle_roll_link"))
    box = Shape.box("synthetic_box", (.02, .02, .02))
    point = (shin.vertices.mean(axis=0) + shin.vertices[0]) / 2
    a = shin.pose(np.eye(3), np.zeros(3))
    b = sole.pose(np.eye(3), point)
    c = sole.pose(np.eye(3), np.array((1., 0., 0.)))
    d = box.pose(np.eye(3), np.zeros(3))
    e = sole.pose(np.eye(3), np.zeros(3))
    return {name: _pair_distance(left, right, np.linalg.norm(np.maximum(
        0, np.maximum(left.lower - right.upper, right.lower - left.upper))), fallbacks)
        for name, left, right in (("sphere_inside_shin_m", a, b), ("sphere_clear_of_shin_m", a, c),
                                   ("sphere_inside_box_m", d, e))}


def calibration(experiment, geometry, course, archive):
    keyframes, ankles, first_conflicts, review = [], [], {}, {}
    for t in (0., .81, 1.08, 1.3333333333333333, 1.45, 1.86, 2.95, 37.9, 38.65, 42.):
        nearest = int(np.abs(archive["time_s"] - t).argmin())
        if abs(archive["time_s"][nearest] - t) <= 1e-9:
            posed = replay_sample(experiment, archive, nearest)
            source = "archived"
        else:
            posed = {role: robot.apply(course.sample(t, role), experiment.time_code)
                     for role, robot in experiment.robots.items()}
            source = "Attempt 03 fixed seed re-solve"
        config = check_input(course, t)
        old = experiment.geometry.check(experiment.time_code, posed, **config)
        new = geometry.check(experiment.time_code, posed, **config)
        keyframes.append({"time_s": t, "phase": course.phase(t), "pose_source": source, "old": old, "new": new})
        if t in (0., .81, 1.08, 1.86, 2.95):
            ankles += foot_knee(experiment, geometry, t)
        if t == 0.:
            first_conflicts = self_conflicts(geometry, experiment.time_code)
            review = first_pose_review(experiment, geometry)
    return keyframes, ankles, first_conflicts, review


def foot_sweep(experiment, geometry, archive):
    """Measure the ankle hulls on the same archived leg with changed ankle angles only."""
    role = "Lead"
    robot = experiment.robots[role]
    t = experiment.time_code
    index = int(np.flatnonzero(archive["role"] == role)[0])
    angles = dict(zip(archive["joint_name"], archive["joint_angle_rad"][0, index]))
    actual_time_range = (0.81, 3.05)
    active = (archive["time_s"] >= actual_time_range[0]) & (archive["time_s"] <= actual_time_range[1])
    source_surfaces = VisualSurfaces(geometry.parts[role])
    rows = []
    for side in SIDES:
        names = [f"{side}_ankle_{axis}_joint" for axis in ("pitch", "roll")]
        indices = [int(np.flatnonzero(archive["joint_name"] == name)[0]) for name in names]
        observed = archive["joint_angle_rad"][active, index][:, indices]
        authored_limits = np.array([joint.limits for joint in robot.legs[side][-2:]])
        actual_limits = np.vstack((observed.min(axis=0), observed.max(axis=0))).T
        for label, limits, count in (("archived_grasp_ranges", actual_limits, 5), ("asset_limits", authored_limits, 9)):
            for pitch in np.linspace(*limits[0], count):
                for roll in np.linspace(*limits[1], count):
                    modified = dict(angles)
                    modified.update(zip(names, (pitch, roll)))
                    apply_robot_pose(robot, archive["root_xyz_m"][0, index], archive["root_yaw_deg"][0, index],
                                     modified, t)
                    physical = geometry.posed_parts(t, "physics")[role]
                    visual = geometry.posed_parts(t, "visual")[role]
                    foot, knee = f"{side}_ankle_roll_link", f"{side}_knee_link"
                    rows.append({
                        "side": side, "sweep": label, "ankle_pitch_deg": np.rad2deg(pitch),
                        "ankle_roll_deg": np.rad2deg(roll),
                        "physical_signed_distance_m": closest_link(physical, foot, knee,
                                                                   geometry.solver_fallbacks)["distance_m"],
                        "visual_hull_signed_distance_m": closest_link(visual, foot, knee,
                                                                      geometry.solver_fallbacks)["distance_m"],
                        "visual_triangles_intersect": source_surfaces.intersection(
                            (f"{role}/{foot}", f"{role}/{knee}"), UsdGeom.XformCache(t)),
                    })
    return {"base_pose_time_s": 0., "role": role, "observed_motion_range_s": actual_time_range, "samples": rows}


def door_controls(experiment, geometry, archive):
    result = []
    for t, variant, standoff, target_link in (
        (27.9375, "baseline", None, "right_ankle_roll_link"),
        (28., "baseline", .72, "right_shoulder_yaw_link"),
        (30.3125, "candidate", None, None),
        (30.375, "candidate", None, None),
    ):
        course = Course(experiment.floor.box_size, variant, lead_standoff_override=standoff)
        if variant == "candidate":
            index = int(np.flatnonzero(np.isclose(archive["time_s"], t, atol=1e-10, rtol=0))[0])
            posed = replay_sample(experiment, archive, index)
            source = "archived"
        else:
            posed = {role: robot.apply(course.sample(t, role), experiment.time_code)
                     for role, robot in experiment.robots.items()}
            source = "Attempt 03 fixed seed re-solve"
        old = experiment.geometry.check(experiment.time_code, posed, **check_input(course, t))
        new = geometry.check(experiment.time_code, posed, **check_input(course, t))
        jambs = [p for p in geometry.walls if p.shape.name.startswith("d02_jamb")]
        physical = geometry.posed_parts(experiment.time_code, "physics")["Lead"]
        visual = geometry.posed_parts(experiment.time_code, "visual")["Lead"]
        if target_link:
            physical, visual = anatomy(physical, target_link), anatomy(visual, target_link)
        pcheck = _minimum([(part, jamb) for part in physical for jamb in jambs],
                          CONTACT_TOLERANCE, geometry.solver_fallbacks)
        vcheck = _minimum([(part, jamb) for part in visual for jamb in jambs],
                          CONTACT_TOLERANCE, geometry.solver_fallbacks)
        intersects = (experiment.geometry.surface_intersection(vcheck["pair"], experiment.time_code)
                      if vcheck["pair"] else None)
        result.append({"time_s": t, "variant": variant, "lead_standoff_override_m": standoff,
                       "pose_source": source, "target_link": target_link,
                       "old_lead_wall": old["Lead_wall"], "new_lead_wall": new["Lead_wall"],
                       "new_carton_wall": new["Carton_wall"], "d02_jamb_visual_hull": vcheck,
                       "d02_jamb_visual_triangles_intersect": intersects, "d02_jamb_authored_physics": pcheck})
    return result


def compare_archive(experiment, geometry, course, archive, destination):
    times, phases = archive["time_s"], archive["phase"]
    categories = list(archive["geometry_category"])
    distances = np.empty_like(archive["clearance_m"])
    collisions = np.empty_like(archive["collision"])
    pairs = []
    for index, t in enumerate(times):
        posed = replay_sample(experiment, archive, index)
        checks = geometry.check(experiment.time_code, posed, **check_input(course, float(t)))
        distances[index] = [checks[k]["distance_m"] for k in categories]
        collisions[index] = [checks[k]["collision"] for k in categories]
        pairs.append([checks[k]["pair"] or ["", ""] for k in categories])
        if (index + 1) % 300 == 0:
            print(f"Compared {index + 1}/{len(times)} archived poses", flush=True)
    pairs = np.asarray(pairs)
    np.savez_compressed(destination, time_s=times, phase=phases, category=categories,
                        old_clearance_m=archive["clearance_m"], old_collision=archive["collision"],
                        new_clearance_m=distances, new_collision=collisions, new_nearest_pair=pairs)
    summary = {}
    for i, name in enumerate(categories):
        old = archive["collision"][:, i]
        new = collisions[:, i]
        at = int(np.nanargmin(distances[:, i]))
        first = np.flatnonzero(new)
        summary[name] = {"old_collision_samples": int(old.sum()), "new_collision_samples": int(new.sum()),
                         "resolved_samples": int((old & ~new).sum()), "new_only_samples": int((new & ~old).sum()),
                         "new_minimum": {"time_s": float(times[at]), "phase": str(phases[at]),
                                         "distance_m": float(distances[at, i]), "pair": pairs[at, i].tolist()},
                         "new_first_collision_time_s": float(times[first[0]]) if len(first) else None}
    return {"sample_count": len(times), "by_category": summary,
            "old_clearance_pass_samples": int((~archive["collision"].any(axis=1)).sum()),
            "new_clearance_pass_samples": int((~collisions.any(axis=1)).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--archive", action="store_true", help="Compare every unchanged archived sample")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    archive = read_archive()
    experiment = Experiment()
    course = Course(experiment.floor.box_size)
    geometry = CollisionGeometry(experiment.floor, course.box_size, experiment.robots)
    print("Loaded G1 collider composition; checking anchor poses and ankle sweep", flush=True)
    assets = {name: asset_record(name) for name in ("SimplifiedPhysX", PHYSICS)}
    keyframes, ankles, first_conflicts, first_pose_mixed = calibration(experiment, geometry, course, archive)
    stock = stock_foot_knee(PHYSICS, geometry.solver_fallbacks)
    smoke = physical_model_smoke(geometry.solver_fallbacks)
    assert smoke["sphere_inside_shin_m"] < -CONTACT_TOLERANCE
    assert smoke["sphere_inside_box_m"] < -CONTACT_TOLERANCE
    assert smoke["sphere_clear_of_shin_m"] > 0
    controls = door_controls(experiment, geometry, archive)
    assert all(control["new_lead_wall"]["collision"] for control in controls[:2])
    assert all(not control["new_lead_wall"]["collision"] for control in controls[2:])
    sweep = foot_sweep(experiment, geometry, archive)
    data = {
        "variant": PHYSICS, "openusd_version": ".".join(map(str, Usd.GetVersion())),
        "python_fcl_version": version("python-fcl"), "contact_tolerance_m": CONTACT_TOLERANCE,
        "ground_penetration_tolerance_m": geometry.ground_tolerance,
        "source_motion": "data/attempt_03/reference_motion.npz",
        "source_asset": Path(g1_asset()).relative_to(ROOT).as_posix(),
        "rules": {
            "self": "Authored physical convex hulls and primitives plus visual hull for an otherwise uncovered body",
            "external": "Union of authored collision shapes and visual hulls for wall, lintel, carton and robot pairs",
            "ground": "Authored ankle-roll spheres for soles, external geometry for remaining robot parts",
            "self_pair_exclusion": "Same body, authored fixed cluster, directly joined cluster or authored filtered pair",
            "grip": "Retain Attempt 03 grip exemptions only to isolate the geometry-model change",
            "physx_difference": "Offline self checks enabled; USD pelvis self-collision disabled; convex hulls built "
                                "offline and no solver cooking, contact offsets, dynamics or friction simulated",
        },
        "model": assets,
        "checked_self_pairs": {role: len(pair.i) for role, pair in geometry.new_self.items()},
        "excluded_self_pairs": geometry.self_filters["Lead"],
        "visual_fallback_shapes": {role: [p.shape.name for p in shapes[len(geometry.physical[role]):]]
                                   for role, shapes in geometry.self_parts.items()},
        "stock_pose_ankle_and_shin": stock,
        "archive_or_resolved_keyframes": keyframes,
        "first_pose_physical_self_conflicts": first_conflicts,
        "first_pose_collision_review": first_pose_mixed,
        "keyframe_ankle_and_shin": ankles,
        "ankle_sweep": sweep,
        "door_controls": controls,
        "deliberate_pair_controls": smoke,
        "fcl_fallbacks": dict(geometry.solver_fallbacks),
    }
    path = args.output_dir / "collision_calibration.json"
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path}", flush=True)
    if args.archive:
        comparison = args.output_dir / "collision_comparison.npz"
        summary = compare_archive(experiment, geometry, course, archive, comparison)
        summary["source_motion"] = "data/attempt_03/reference_motion.npz"
        summary["fcl_fallbacks_including_calibration"] = dict(geometry.solver_fallbacks)
        stats = args.output_dir / "collision_comparison.json"
        stats.write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {comparison} and {stats}", flush=True)


if __name__ == "__main__":
    main()
