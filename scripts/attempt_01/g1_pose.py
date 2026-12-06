"""Solve and bake Unitree G1 link poses from the stock USD joint frames."""

from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from math import cos, radians, sin

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from shapely.geometry import MultiPoint

from motion import SIDES

ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
WAIST = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
FINGERS = {"index": (0.56, 0.92), "middle": (0.56, 0.92), "thumb": (-0.20, -0.38, -0.58)}
PALM_CONTACT = np.array((0.117, 0.0, 0.0))


def axis_matrix(axis, angle):
    c, s = cos(angle), sin(angle)
    matrix = np.eye(4)
    p, q = (axis + 1) % 3, (axis + 2) % 3
    matrix[p, p], matrix[q, q] = c, c
    matrix[p, q], matrix[q, p] = -s, s
    return matrix


def frame(position, rotation):
    matrix = Gf.Matrix4d(1).SetRotate(Gf.Quatd(rotation))
    matrix.SetTranslateOnly(Gf.Vec3d(position))
    return np.asarray(matrix).T.copy()


def to_usd(matrix):
    return Gf.Matrix4d(*matrix.T.ravel())


def chain_poses(start, chain, angles):
    poses = []
    for joint, angle in zip(chain, angles):
        start = start @ joint.before @ axis_matrix(joint.axis, angle) @ joint.after
        poses.append(start)
    return poses


@dataclass(frozen=True)
class Joint:
    name: str
    parent: str
    child: str
    axis: int
    before: np.ndarray
    after: np.ndarray
    limits: tuple

    @classmethod
    def from_prim(cls, prim):
        joint = UsdPhysics.RevoluteJoint(prim)
        body0, body1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if len(body0) != 1 or len(body1) != 1:
            raise ValueError(f"Unexpected G1 joint connection at {prim.GetPath()}")
        f0 = frame(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
        f1 = frame(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
        return cls(prim.GetName(), str(body0[0]), str(body1[0]), "XYZ".index(joint.GetAxisAttr().Get()),
                   f0, np.linalg.inv(f1), (radians(joint.GetLowerLimitAttr().Get()), radians(joint.GetUpperLimitAttr().Get())))


class G1Pose:
    def __init__(self, stage, asset_path, prim_path="/World/G1"):
        """Create an articulated appearance with USD samples readable without PhysX."""
        self.stage = stage
        self.root = UsdGeom.Xform.Define(stage, prim_path)
        self.root_motion = self.root.MakeMatrixXform()
        self.asset_path = self.root.GetPath().AppendChild("Asset")
        asset = UsdGeom.Xform.Define(stage, self.asset_path).GetPrim()
        if not asset.GetReferences().AddReference(str(asset_path).replace("\\", "/")):
            raise ValueError(f"Could not reference Unitree G1 asset {asset_path}")
        if asset.GetVariantSet("Sensor").GetVariantNames():
            asset.GetVariantSet("Sensor").SetVariantSelection("None")
        items = tuple(Usd.PrimRange(asset))
        joints = {p.GetName(): Joint.from_prim(p) for p in items if p.IsA(UsdPhysics.RevoluteJoint)}
        try:
            self.waist = [joints[name] for name in WAIST]
            self.arms = {s: [joints[f"{s}_{name}_joint"] for name in ARM] for s in SIDES}
            self.legs = {s: [joints[f"{s}_{name}_joint"] for name in LEG] for s in SIDES}
        except KeyError as exc:
            raise RuntimeError(f"Missing stock G1 joint {exc} in {asset_path}; check USD asset dependencies.") from exc
        cache = UsdGeom.XformCache()
        asset_inverse = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(asset)).T)

        def rest(prim):
            return asset_inverse @ np.asarray(cache.GetLocalToWorldTransform(prim)).T

        self.hands = {}
        self.fingers = {}
        for side, arm in self.arms.items():
            hand = stage.GetPrimAtPath(asset.GetPath().AppendChild(f"{side}_hand"))
            if hand and hand.IsActive():
                wrist = stage.GetPrimAtPath(arm[-1].child)
                hand_offset = np.linalg.inv(rest(wrist)) @ rest(hand)
                self.hands[side] = (UsdGeom.Xformable(hand).MakeMatrixXform(), hand_offset)
                self.fingers[side] = []
                for finger, grip_angles in FINGERS.items():
                    chain = [joints.get(f"{side}_hand_{finger}_{i}_joint") for i in range(len(grip_angles))]
                    if not all(chain):
                        continue
                    ops = [UsdGeom.Xformable(stage.GetPrimAtPath(j.child)).MakeMatrixXform() for j in chain]
                    self.fingers[side].append((chain, ops, grip_angles))

        body_joints = self.waist + sum(self.arms.values(), []) + sum(self.legs.values(), [])
        self.body_motion = {j.child: UsdGeom.Xformable(stage.GetPrimAtPath(j.child)).MakeMatrixXform() for j in body_joints}

        # Disable dynamics so that both Kit and standalone USD use the baked samples.
        for prim in items:
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False).Set(False)
            if prim.IsA(UsdPhysics.Joint):
                UsdPhysics.Joint(prim).CreateJointEnabledAttr(False).Set(False)

    @cached_property
    def _visual_hulls(self):
        asset = self.stage.GetPrimAtPath(self.asset_path)
        hulls = []
        for prim in Usd.PrimRange(asset, Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh) or "/visuals/" not in str(prim.GetPath()):
                continue
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            hull = ConvexHull(points)
            faces = hull.simplices
            edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
            edges = np.unique(np.sort(edges, axis=1), axis=0)
            vertices, indices = np.unique(edges, return_inverse=True)
            hulls.append((prim, points[vertices], indices.reshape(edges.shape)))
        if not hulls:
            raise RuntimeError("No G1 visual meshes found for wall collision checks.")
        return hulls

    def wall_footprints(self, time_code, wall_height):
        """Project each posed mesh hull below the top of the half-height walls."""
        cache = UsdGeom.XformCache(time_code)
        for prim, vertices, edges in self._visual_hulls:
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
            points = vertices @ matrix[:3, :3] + matrix[3, :3]
            below = points[:, 2] <= wall_height
            if not np.any(below):
                continue
            a, b = points[edges[below[edges[:, 0]] != below[edges[:, 1]]]].transpose(1, 0, 2)
            ratio = (wall_height - a[:, 2]) / (b[:, 2] - a[:, 2])
            rim = a[:, :2] + ratio[:, None] * (b[:, :2] - a[:, :2])
            yield MultiPoint(np.vstack((points[below, :2], rim))).convex_hull

    @lru_cache(maxsize=1024)
    def _arm_angles(self, side, palm_target, contact_weight, waist_pitch):
        target = np.asarray(palm_target)
        chain = self.arms[side]
        torso = chain_poses(np.eye(4), self.waist, (0, 0, waist_pitch))[-1]
        sign = SIDES[side]
        seed = np.array((-0.38, sign * 0.12, 0.0, 0.47, -sign * 0.08, -0.16, 0.0))
        lower, upper = np.array([joint.limits for joint in chain]).T
        # An almost horizontal palm, with the two hands approaching opposite handles symmetrically.
        palm_x = np.array((1.0, 0, 0))
        palm_z = np.array((0.0, -sign * 0.86, 0.51))

        def residual(angles):
            poses = chain_poses(torso, chain, angles)
            wrist = poses[-1]
            actual = wrist[:3, 3] + wrist[:3, :3] @ PALM_CONTACT
            elbow_out = max(0.0, sign * poses[3][1, 3] - 0.226)
            return np.concatenate((
                actual - target,
                (0.025 + 0.075 * contact_weight) * (wrist[:3, 0] - palm_x),
                0.04 * contact_weight * (wrist[:3, 2] - palm_z),
                (0.25 * elbow_out,),
                0.003 * (angles - seed),
            ))

        return least_squares(residual, seed, bounds=(lower, upper), ftol=2e-5, max_nfev=40).x

    @lru_cache(maxsize=2048)
    def _leg_angles(self, side, foot_target):
        target = np.asarray(foot_target)
        chain = self.legs[side]
        seed = np.array((-0.24, 0.01 * SIDES[side], 0, 0.42, -0.18, 0.0))
        lower, upper = np.array([joint.limits for joint in chain]).T
        lower[3] = 0.0

        def residual(angles):
            foot = chain_poses(np.eye(4), chain, angles)[-1]
            return np.concatenate((foot[:3, 3] - target,
                                   0.12 * (foot[:3, 2] - (0, 0, 1)),
                                   0.07 * (foot[:3, 0] - (1, 0, 0)),
                                   0.001 * (angles - seed)))

        return least_squares(residual, seed, bounds=(lower, upper), ftol=2e-5, max_nfev=24).x

    def apply(self, sample, time_code):
        """Write one pose and return sample enriched with solved joints and collider points."""
        root = axis_matrix(2, radians(sample.robot_yaw))
        root[:3, 3] = sample.robot_root
        self.root_motion.Set(to_usd(root), time_code)
        rotation = root[:3, :3]
        origin = root[:3, 3]
        waist_angles = (0, 0, sample.waist_pitch)
        waist_poses = chain_poses(np.eye(4), self.waist, waist_angles)
        joints, forearms, wrist_errors, foot_errors = {}, {}, {}, {}

        def store(chain, angles, poses):
            for joint, angle, pose in zip(chain, angles, poses):
                joints[joint.name] = float(angle)
                self.body_motion[joint.child].Set(to_usd(pose), time_code)

        store(self.waist, waist_angles, waist_poses)
        for side, sign in SIDES.items():
            arm = self.arms[side]
            grip = rotation.T @ (sample.grips[side] - origin)
            relaxed = np.array((0.14, sign * 0.19, -0.046))
            weight = sample.grip_weight
            target = (1 - weight) * relaxed + weight * grip
            angles = self._arm_angles(side, tuple(np.round(target, 6)), round(weight, 6), round(sample.waist_pitch, 6))
            poses = chain_poses(waist_poses[-1], arm, angles)
            store(arm, angles, poses)
            wrist = poses[-1]
            palm = wrist[:3, 3] + wrist[:3, :3] @ PALM_CONTACT
            forearms[side] = tuple(tuple(rotation @ p[:3, 3] + origin) for p in (poses[3], wrist))
            wrist_errors[side] = float(np.linalg.norm(palm - target))
            if side in self.hands:
                op, hand_offset = self.hands[side]
                op.Set(to_usd(wrist @ hand_offset), time_code)
                for chain, ops, grip_angles in self.fingers[side]:
                    angles = np.clip(-sign * weight * np.array(grip_angles), *np.array([joint.limits for joint in chain]).T)
                    for joint, angle, finger_op, pose in zip(chain, angles, ops, chain_poses(np.eye(4), chain, angles)):
                        finger_op.Set(to_usd(pose), time_code)
                        joints[joint.name] = float(angle)

            leg = self.legs[side]
            target = rotation.T @ (sample.feet[side] - origin)
            angles = self._leg_angles(side, tuple(np.round(target, 5)))
            poses = chain_poses(np.eye(4), leg, angles)
            store(leg, angles, poses)
            foot_errors[side] = float(np.linalg.norm(poses[-1][:3, 3] - target))

        return replace(sample, joints=joints, forearms=forearms, wrist_errors=wrist_errors, foot_errors=foot_errors)
