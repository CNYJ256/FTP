"""Check the four actual G1 hand meshes against the fixed Attempt 03 handles."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import fcl
import numpy as np
from pxr import Usd, UsdGeom


SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS / "attempt_03"))

from trajectory import Course, RELEASE_END, RELEASE_START, ROLES, SIDES
from g1_pose import PALM_CONTACT, axis_matrix
from geometry import CONTACT_TOLERANCE, _minimum, _pair_distance
from motion import ease
from replay import apply_robot_pose
from run import Experiment


OUTPUT = SCRIPTS.parent / "data/attempt_04/grasp_validation.json"
PAD_GAP_M = 0.0025
PAD_EMBED_M = 0.0008
GRIP_ERROR_M = 0.002
FACE_MARGIN_M = 0.0003
FACE_MIN_DIRECTION_COS = 0.8
OPPOSING_GROUP = {"thumb_2": "thumb_or_palm", "palm": "thumb_or_palm",
                  "index_1": "fingers", "middle_1": "fingers"}
_WITNESS = fcl.DistanceRequest(enable_nearest_points=True, gjk_solver_type=fcl.GJKSolverType.GST_LIBCCD)
_CONTACT = fcl.CollisionRequest(num_max_contacts=1, enable_contact=True)


def _distance(part, box, fallbacks):
    bound = np.linalg.norm(np.maximum(0, np.maximum(part.lower - box.upper, box.lower - part.upper)))
    return _pair_distance(part, box, bound, fallbacks)


def _bar_face(part, handle, gap):
    """Locate a near point on one longitudinal bar face with a matching contact direction."""
    if not -PAD_EMBED_M <= gap <= PAD_GAP_M:
        return None
    center = (handle.upper + handle.lower) / 2
    half = (handle.upper - handle.lower) / 2
    if gap <= 0:
        result = fcl.CollisionResult()
        fcl.collide(part.object, handle.object, _CONTACT, result)
        if not result.contacts:
            return None
        point = np.asarray(result.contacts[0].pos)
        direction = -np.asarray(result.contacts[0].normal)
    else:
        result = fcl.DistanceResult()
        fcl.distance(part.object, handle.object, _WITNESS, result)
        near = result.nearest_points
        if len(near) != 2 or any(p is None for p in near):
            return None
        point = np.asarray(near[1])
        direction = np.asarray(near[0]) - point
    norm = np.linalg.norm(direction)
    if norm <= 1e-10:
        return None
    local = point - center
    direction = direction / norm
    # The bar runs along carton-local Y. End faces meet the separately checked anchors.
    for axis, side in ((0, -1), (0, 1), (2, -1), (2, 1)):
        tangent = [i for i in range(3) if i != axis]
        if (side * direction[axis] < FACE_MIN_DIRECTION_COS
                or abs(local[axis] - side * half[axis]) > FACE_MARGIN_M + max(0, -gap)
                or np.any(np.abs(local[tangent]) > half[tangent] - FACE_MARGIN_M)):
            continue
        return {"axis": "XYZ"[axis], "side": side, "gap_m": gap,
                "witness_on_bar_m_in_carton": point.tolist(),
                "normal_to_pad_in_carton": direction.tolist(),
                "normal_alignment": float(side * direction[axis])}
    return None


def _opposing_contacts(pads):
    return next(([a, b] for a in pads for b in pads if a["group"] == "fingers"
                 and b["group"] == "thumb_or_palm" and a["axis"] == b["axis"]
                 and a["side"] == -b["side"]), None)


def _part_zone(shape):
    return shape.name.split("_hand_", 1)[1].split("_link", 1)[0]


class GraspCheck:
    """Evaluate posed hand hulls in carton coordinates, and optionally confirm source triangles."""

    def __init__(self, geometry):
        self.geometry = geometry
        self.carton = [shape.pose(np.eye(3), np.asarray(center)) for shape, center in geometry.package]
        self.hand_parts = {(role, side): [(prim, scale, shape) for prim, scale, shape in geometry.parts[role]
                                          if shape.hand == (role, side)]
                           for role in ROLES for side in SIDES}

    def hand(self, parts, role, side, *, contact, hold, hand_error_m, withdrawn=False):
        name = f"Carton/{role}_{side}_handle"
        bar = next(part for part in self.carton if part.shape.name == name)
        forbidden, contacts, bar_distances, bad_pad = [], [], [], []
        fallbacks = Counter()
        for part in parts:
            forbidden.extend((part, box) for box in self.carton if box is not bar)
            zone = _part_zone(part.shape)
            group = OPPOSING_GROUP.get(zone)
            distance = _distance(part, bar, fallbacks)
            bar_distances.append({"part": part.shape.name, "gap_m": distance})
            face = _bar_face(part, bar, distance) if group and contact else None
            if face is not None:
                contacts.append({**face, "part": part.shape.name, "group": group})
            elif group and contact and distance < -PAD_EMBED_M:
                bad_pad.append({"part": part.shape.name, "gap_m": distance})
                forbidden.append((part, bar))
            else:
                forbidden.append((part, bar))
        opposing = _opposing_contacts(contacts)
        other = _minimum(forbidden, CONTACT_TOLERANCE, fallbacks)
        errors = []
        if other["collision"]:
            errors.append("unexpected_package_intersection")
        if bad_pad:
            errors.append("designated_pad_too_deep")
        if hold and opposing is None:
            errors.append("missing_opposed_bar_contacts")
        if hold and not hand_error_m <= GRIP_ERROR_M:
            errors.append("grasp_point_error")
        if withdrawn and other["distance_m"] <= 0:
            errors.append("not_clear_after_release")
        return dict(passed=not errors, errors=errors, contact_allowed=contact,
                    hold_required=hold, separation_required=withdrawn, grasp_point_error_m=float(hand_error_m),
                    unexpected=other, bar_distances=bar_distances, pad_contacts=contacts,
                    opposing_contacts=opposing, excessive_pad_depths=bad_pad)

    def check(self, time_s, time_code, carton_xyz_m, carton_yaw_deg, *, contact, hold, hand_error_m):
        root = np.asarray(carton_xyz_m)
        inverse = axis_matrix(2, np.deg2rad(-carton_yaw_deg))[:3, :3]
        cache = UsdGeom.XformCache(time_code)
        rows = {}
        for (role, side), entries in self.hand_parts.items():
            poses = []
            for prim, scale, shape in entries:
                matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
                poses.append(shape.pose(inverse @ (matrix[:3, :3].T / scale),
                                        inverse @ (matrix[3, :3] - root)))
            rows[f"{role}_{side}"] = self.hand(
                poses, role, side, contact=bool(contact[role]) and time_s < RELEASE_END, hold=bool(hold[role]),
                hand_error_m=hand_error_m[role][side], withdrawn=bool(time_s >= RELEASE_END))
        return {"passed": all(row["passed"] for row in rows.values()), "hands": rows}


def _check_pose(experiment, course, checker, time_s, finger_closure=None, angles_by_role=None, *,
                confirm_triangles=True):
    pose, error = {}, {}
    for role, robot in experiment.robots.items():
        target = course.sample(time_s, role)
        pose[role] = robot.apply(target, experiment.time_code) if angles_by_role is None else target
        if angles_by_role is not None or finger_closure is not None:
            angles = dict(pose[role].joints if angles_by_role is None else angles_by_role[role])
            if finger_closure is not None:
                for side, chains in robot.fingers.items():
                    for chain, _, full in chains:
                        values = np.clip(-SIDES[side] * finger_closure(time_s, role) * np.asarray(full),
                                         *np.asarray([joint.limits for joint in chain]).T)
                        angles.update((joint.name, float(value)) for joint, value in zip(chain, values))
            apply_robot_pose(robot, target.robot_root, target.robot_yaw, angles, experiment.time_code)
        root_rotation = axis_matrix(2, np.deg2rad(target.robot_yaw))[:3, :3]
        error[role] = {}
        for side, chain in robot.arms.items():
            wrist = np.asarray(robot.body_motion[chain[-1].child].Get(experiment.time_code)).T
            palm = root_rotation @ (wrist[:3, 3] + wrist[:3, :3] @ PALM_CONTACT) + target.robot_root
            error[role][side] = np.linalg.norm(palm - target.grips[side])
    carton = pose["Lead"]
    result = checker.check(time_s, experiment.time_code, carton.box_center, carton.box_yaw,
                           contact={role: course.handle_contact(time_s, role) for role in ROLES},
                           hold={role: course.grasp_active(time_s, role) for role in ROLES},
                           hand_error_m=error)
    for row in result["hands"].values() if confirm_triangles else ():
        pair = row["unexpected"]["collision_pair"]
        row["triangle_intersection_for_worst_forbidden_pair"] = (
            checker.geometry.surface_intersection(pair, experiment.time_code, box=carton)
            if pair is not None else None)
    return {"time_s": time_s, "phase": course.phase(time_s), **result}


def delayed_closure(time_s, role):
    """Decouple finger motion from wrist translation while keeping the old final angles."""
    contact = 1.55 if role == "Lead" else 1.65
    hold = 1.76 if role == "Lead" else 1.86
    return ease(time_s, contact, hold) * (1 - ease(time_s, RELEASE_START, RELEASE_START + 0.25))


def _calibration(experiment, course, checker):
    role, side = "Lead", "right"
    robot = experiment.robots[role]
    target = course.sample(1.86, role)
    robot.apply(target, experiment.time_code)
    cache = UsdGeom.XformCache(experiment.time_code)
    bar = next(p for p in checker.carton if p.shape.name == "Carton/Lead_right_handle")
    center = (bar.lower + bar.upper) / 2

    def test_pads(separation):
        parts = []
        for (zone, index, boundary, normal) in (("middle_1", np.argmin, bar.upper[2], 1),
                                               ("thumb_2", np.argmax, bar.lower[2], -1)):
            prim, scale, shape = next((p, s, a) for p, s, a in checker.hand_parts[role, side]
                                          if _part_zone(a) == zone)
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
            rotation = matrix[:3, :3].T / scale
            if zone == "thumb_2":
                rotation = axis_matrix(2, np.pi)[:3, :3] @ rotation
            posed = shape.pose(rotation, np.zeros(3))
            point = posed.points[index(posed.points[:, 2])]
            destination = np.asarray([center[0], center[1], boundary + normal * separation])
            parts.append(shape.pose(rotation, destination - point))
        return checker.hand(parts, role, side, contact=True, hold=True, hand_error_m=0)

    positive = test_pads(0.0006)
    open_air = test_pads(0.008)
    return {"note": "Independently repositioned stock terminal link shapes, geometry detector calibration only",
            "opposed_faces": positive, "open_air": open_air}


def _compare_windows(path, experiment, course, checker):
    with np.load(path, allow_pickle=False) as archive:
        names = archive["joint_name"].tolist()
        roles = archive["role"].tolist()
        result = {}
        for label, chosen_times in (("grasp", (1.30, 1.325, 1 + 8 / 24, 1.45, 1.55, 1.76, 1.86)),
                                    ("release", (37.90, 38.05, 38.30, 38.5625, 38.65))):
            result[label] = {}
            for variant in ("warm", "regularized", "control_grounded_archive", "control_grounded_native"):
                key = f"{label}_{variant}_joint_angle_rad"
                if key not in archive:
                    continue
                grid = "control_" if variant.endswith("_native") else ""
                times = archive[f"{label}_{grid}time_s"]
                angles = archive[key]

                def check(time, row, triangles):
                    return _check_pose(experiment, course, checker, float(time), angles_by_role={
                        role: dict(zip(names, role_angles)) for role, role_angles in zip(roles, row)},
                        confirm_triangles=triangles)

                native = [check(time, row, False) for time, row in zip(times, angles)]
                first_failure = next((row["time_s"] for row in native if not row["passed"]), None)
                first = times[0] if first_failure is None else first_failure
                inspect = sorted({first, *(time for time in chosen_times if times[0] <= time <= times[-1])})
                flat = angles.reshape(len(times), -1).T
                selected = [check(time, np.asarray([np.interp(time, times, column) for column in flat])
                                  .reshape(angles.shape[1:]), True) for time in inspect]
                result[label][variant] = {
                    "start_s": float(times[0]), "end_s": float(times[-1]), "sample_count": len(native),
                    "sample_pass_count": sum(row["passed"] for row in native), "first_failure_s": first_failure,
                    "hands_with_valid_opposing_contacts_during_hold": sorted({hand for row in native
                        for hand, measurement in row["hands"].items()
                        if measurement["hold_required"] and measurement["opposing_contacts"] is not None}),
                    "inspected": selected,
                }
    return {"source": path.name, "joint_readback": "Read named angles on each stored grid. Linear interpolation for selected intermediate times.",
            "pose_sources": "Unchanged Attempt 03 carton and robot roots, as used by both Attempt 04 window solvers.",
            "windows": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--windows", type=Path,
                        help="Check the 04-B window NPZ instead of the fixed and delayed closure comparison.")
    args = parser.parse_args()
    experiment = Experiment()
    course = Course(experiment.floor.box_size)
    checker = GraspCheck(experiment.geometry)
    if args.windows:
        result = _compare_windows(args.windows, experiment, course, checker)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Saved {args.output}.", flush=True)
        return
    times = (0.0, 1.30, 1.325, 1 + 8 / 24, 1.35, 1.45, 1.55, 1.625, 1.65,
             1.76, 1.86, 2.95, 30.3125, 37.90, 38.05, 38.30, 38.5625, 38.65, 42.0)
    baseline = [_check_pose(experiment, course, checker, time) for time in times]
    delayed = [_check_pose(experiment, course, checker, time, delayed_closure) for time in times]
    tests = _calibration(experiment, course, checker)
    release = baseline[-2]
    if not tests["opposed_faces"]["passed"] or tests["open_air"]["passed"] or not release["passed"]:
        release_errors = {hand: row["errors"] for hand, row in release["hands"].items() if row["errors"]}
        raise RuntimeError(f"Grasp detector calibration: {tests}; release errors: {release_errors}.")
    if not any(row["hands"]["Lead_right"]["unexpected"]["collision"] for row in baseline if row["time_s"] < 1.45):
        raise RuntimeError("Grasp detector did not recover the first right hand and strap overlap.")
    result = {"geometry": "Original visual convex hulls. Exact original triangle overlap for selected failing pairs.",
              "pad_model": "Terminal-link convex surfaces and palm hull are contact proxies. Bar end faces and all anchors are excluded.",
              "tolerance_source": "The 0.1 mm forbidden intersection and 2 mm grasp-point limits are inherited. "
                                  "Pad proximity, embedding, face margin, and alignment are experiment assumptions "
                                  "checked using stock terminal-link fixtures around the 11 mm bar.",
              "tolerances": {"pad_gap_m": PAD_GAP_M, "pad_embed_m": PAD_EMBED_M,
                             "forbidden_embed_m": CONTACT_TOLERANCE, "grasp_point_error_m": GRIP_ERROR_M,
                             "face_margin_m": FACE_MARGIN_M, "min_normal_alignment_cos": FACE_MIN_DIRECTION_COS},
              "bar_dimensions_m_XYZ": [0.011, 0.124, 0.019],
              "opening": {"between_anchors_m": 0.105, "strap_to_inner_bar_face_m": 0.028,
                          "note": "Computed from unchanged Attempt 03 modeled carton and bar clearances."},
              "calibration": tests, "fixed": baseline, "delayed_closure_only": delayed}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.output}. Fixed: {sum(row['passed'] for row in baseline)}/{len(times)}. "
          f"Delayed finger closure: {sum(row['passed'] for row in delayed)}/{len(times)}.", flush=True)


if __name__ == "__main__":
    main()
