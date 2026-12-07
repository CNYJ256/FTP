"""Verify the first G1 self-contact and grasp conflicts against source triangles."""

import argparse
import json
from pathlib import Path

import fcl
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from trajectory import Course
from geometry import _triangle_mesh
from isaac_capture import g1_asset
from run import Experiment, OUTPUT


def stock_ankle_contact():
    stage = Usd.Stage.Open(g1_asset())
    prims = tuple(Usd.PrimRange(stage.GetDefaultPrim(), Usd.TraverseInstanceProxies()))
    cache = UsdGeom.XformCache()
    rows = []
    for side in ("left", "right"):
        links = [f"{side}_{name}_link" for name in ("knee", "ankle_pitch", "ankle_roll")]
        models, objects = [], []
        for name in (links[0], links[-1]):
            prim = next(p for p in prims if p.IsA(UsdGeom.Mesh) and f"/{name}/visuals/" in str(p.GetPath()))
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
            scale = np.linalg.norm(matrix[:3, :3], axis=1)
            model = _triangle_mesh(prim, scale)
            models.append(model)
            objects.append(fcl.CollisionObject(model, fcl.Transform(matrix[:3, :3].T / scale, matrix[3, :3])))
        joints = []
        for prim in prims:
            if prim.IsA(UsdPhysics.RevoluteJoint):
                joint = UsdPhysics.RevoluteJoint(prim)
                connection = joint.GetBody0Rel().GetTargets() + joint.GetBody1Rel().GetTargets()
                if len(connection) == 2 and all(path.name in links for path in connection):
                    joints.append({"name": prim.GetName(), "links": [path.name for path in connection]})
        rows.append({"links": [links[0], links[-1]], "revolute_connections": joints,
                     "surface_intersection": bool(fcl.collide(*objects, fcl.CollisionRequest(),
                                                              fcl.CollisionResult()))})
    return {"stock_authored_pose": rows,
            "stock_usd_filtered_pairs_api_prims": [str(p.GetPath()) for p in prims
                                                   if p.HasAPI(UsdPhysics.FilteredPairsAPI)]}


def experimental_contacts():
    experiment = Experiment()
    course = Course(experiment.floor.box_size)
    groups = {
        0.0: [(f"{role}/{side}_ankle_roll_link", f"{role}/{side}_knee_link")
              for role in experiment.robots for side in ("left", "right")],
        1.45: [("Lead/left_hand_middle_1_link", "Carton/Lead_left_strap"),
               ("Lead/right_hand_middle_1_link", "Carton/Lead_right_strap")],
        1.50: [("Lead/right_hand_middle_1_link", "Carton/Lead_right_strap")],
        1.625: [("Follow/left_hand_middle_1_link", "Carton/Follow_left_strap")],
        1.86: [(f"{role}/{side}_hand_middle_0_link", f"Carton/{role}_{side}_strap")
               for role in experiment.robots for side in ("left", "right")],
        2.95: [(f"{role}/{side}_hand_middle_0_link", f"Carton/{role}_{side}_strap")
               for role in experiment.robots for side in ("left", "right")],
    }
    rows = []
    for t, pairs in groups.items():
        samples = {role: robot.apply(course.sample(t, role), experiment.time_code)
                   for role, robot in experiment.robots.items()}
        for pair in pairs:
            intersects = experiment.geometry.surface_intersection(pair, experiment.time_code, box=samples["Lead"])
            rows.append({"time_s": t, "phase": course.phase(t), "pair": pair, "surface_intersection": intersects})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "surface_confirmation.json")
    args = parser.parse_args()
    if not hasattr(Usd, "Stage"):
        parser.exit(2, "OpenUSD Python bindings are required. See the Attempt 03 report for setup.\n")
    result = {"test": "FCL BVH intersection of original USD visual triangles with triangles or strap solids",
              "openusd_version": ".".join(map(str, Usd.GetVersion())),
              **stock_ankle_contact(), "experimental_poses": experimental_contacts()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
