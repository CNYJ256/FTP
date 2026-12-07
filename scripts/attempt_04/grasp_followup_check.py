"""Read a dual-G1 candidate and recheck the corrected four-hand grip on its saved poses."""

import argparse
import json
from pathlib import Path

import fcl
import numpy as np
from pxr import UsdGeom

from grasp import Course, Experiment, GraspCheck, PAD_GAP_M, SIDES, ROLES
from geometry import _triangle_mesh
from grasp_followup import DATA_DIR, _mesh_transform, _wrist
from replay import apply_robot_pose


TRIANGLE_TIMES_S = (1.76, 1.86, 2.95, 3.05, 13.25, 30.3125, 36.8, 37.90, 38.65)


def _surface_results(checker, cache, models, role, side, center, inverse, pads):
    qualified = {} if pads is None else {row["part"]: row for row in pads}
    found, hit = [], []
    for prim, scale, shape in checker.hand_parts[role, side]:
        m = _mesh_transform(cache, prim, scale)
        rotation, translation = inverse @ m[:3, :3], inverse @ (m[:3, 3] - center)
        posed = shape.pose(rotation, translation)
        obj = fcl.CollisionObject(models[shape.name], fcl.Transform(rotation, translation))
        for box in checker.carton:
            pad = shape.name in qualified and box.shape.name == f"Carton/{role}_{side}_handle"
            bounds_gap = np.maximum(0, np.maximum(posed.lower - box.upper, box.lower - posed.upper))
            if np.any(bounds_gap > 0) and not pad:
                continue
            intersects = bool(fcl.collide(obj, box.object, fcl.CollisionRequest(), fcl.CollisionResult()))
            pair = [shape.name, box.shape.name]
            if pad:
                distance = None if intersects else float(fcl.distance(
                    obj, box.object, fcl.DistanceRequest(), fcl.DistanceResult()))
                found.append({"pair": pair, "intersection": intersects, "gap_m_if_separated": distance})
            elif intersects:
                hit.append(pair)
    return {"designated_pad_results": found, "forbidden_surface_intersections": hit,
            "designated_separated_but_too_far": [row for row in found if not row["intersection"]
                                                 and not 0 <= row["gap_m_if_separated"] <= PAD_GAP_M]}


def check(path, scale, sample_all):
    from g1_pose import axis_matrix
    exp = Experiment()
    course = Course(exp.floor.box_size)
    checker = GraspCheck(exp.geometry)
    with np.load(path, allow_pickle=False) as loaded:
        data = dict(loaded)
    time = data["time_s"]
    role_names, side_names, names = map(data.__getitem__, ("role", "side", "joint_name"))
    assert set(role_names) == set(ROLES) and set(side_names) == set(SIDES)
    assert np.all(np.isfinite(data["wrist_grasp_marker_m"])) and np.all(np.diff(time) > 0)
    selected = {int(np.argmin(np.abs(time - seconds * scale))) for seconds in TRIANGLE_TIMES_S}
    models = {shape.name: _triangle_mesh(prim, size) for entries in checker.hand_parts.values()
              for prim, size, shape in entries}
    records, triangle_rows, first_failure = [], [], None
    for i in (range(len(time)) if sample_all else sorted(selected)):
        stamp = float(time[i])
        orig = stamp / scale
        event = next((t for t in TRIANGLE_TIMES_S if abs(orig - t) < 1e-10), orig)
        center, yaw = data["carton_xyz_m"][i], data["carton_yaw_deg"][i]
        error = {}
        for r, role in enumerate(role_names):
            robot = exp.robots[role]
            apply_robot_pose(robot, data["root_xyz_m"][i, r], data["root_yaw_deg"][i, r],
                             dict(zip(names, data["joint_angle_rad"][i, r])), exp.time_code)
            cache = UsdGeom.XformCache(exp.time_code)
            error[role] = {}
            for s, side in enumerate(side_names):
                wrist = _wrist(cache, robot, side)
                mark = data["wrist_grasp_marker_m"][r, s]
                actual = wrist[:3, :3] @ mark + wrist[:3, 3]
                error[role][side] = np.linalg.norm(actual - data["hand_grasp_xyz_m"][i, r, s])
        result = checker.check(event, exp.time_code, center, yaw,
                               contact={role: course.handle_contact(event, role) for role in role_names},
                               hold={role: course.grasp_active(event, role) for role in role_names},
                               hand_error_m=error)
        report = {"time_s": stamp, "original_time_s": event, **result}
        records.append(result["passed"])
        if first_failure is None and not result["passed"]:
            first_failure = report
        if i in selected:
            inv = axis_matrix(2, np.deg2rad(-yaw))[:3, :3]
            for role in role_names:
                for side in side_names:
                    row = report["hands"][f"{role}_{side}"]
                    row["raw_triangle_check"] = _surface_results(
                        checker, cache, models, role, side, center, inv, row["opposing_contacts"])
            triangle_rows.append(report)
    return {"source": path.name, "time_scale": scale, "samples": len(records), "passed": sum(records),
            "first_failure": first_failure, "source_triangle_frames": triangle_rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "grasp_followup_readback.json")
    parser.add_argument("--time-scale", type=float, default=1.)
    parser.add_argument("--all", action="store_true", help="Re-run the convex checks on all stored frames.")
    args = parser.parse_args()
    if args.time_scale <= 0:
        parser.error("--time-scale must be positive")
    result = check(args.source, args.time_scale, args.all)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Readback {result['passed']}/{result['samples']}. Saved {args.output}.", flush=True)


if __name__ == "__main__":
    main()
