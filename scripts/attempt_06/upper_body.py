"""Box-relative dual-wrist IK and contact feedback for the experiment-six G1."""

import math
import sys
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def transform(pose):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    result[:3, 3] = pose[:3]
    return result


def inverse(matrix):
    result = np.eye(4)
    result[:3, :3] = matrix[:3, :3].T
    result[:3, 3] = -(result[:3, :3] @ matrix[:3, 3])
    return result


class ReleaseClearance:
    """Predict the hand-to-fixture gap from the authored collision shapes."""

    def __init__(self, parts, sides):
        scripts = Path(__file__).resolve().parents[1]
        legacy = [str(scripts / f"attempt_{i:02}") for i in (5, 4, 3, 1)]
        spec = spec_from_file_location("attempt05_grasp_for_release", scripts / "attempt_05/grasp.py")
        grasp = module_from_spec(spec)
        sys.path[:0] = legacy
        try:
            spec.loader.exec_module(grasp)
        finally:
            del sys.path[:len(legacy)]
        self.robot, physical, _ = grasp.make_robot()
        self.hands = [grasp.Hand(self.robot, side, physical) for side in sides]
        fixed = [part for part in parts if not part["name"].endswith("_bar")]
        self.fixture = grasp.PosedParts([grasp.Shape.box(part["name"], part["size_xyz_m"]).pose(
            np.eye(3), part["center_xyz_m"]) for part in fixed])
        self.pairs = [grasp.PairIndices([(i, j) for i in range(len(hand.parts)) for j in range(len(fixed))])
                      for hand in self.hands]
        self.posed_parts = grasp.PosedParts

    def retreat(self, side, angles, wrist, margin, minimum):
        best = (float("-inf"), minimum)
        for offset in np.arange(minimum, 0.046, 0.002):
            center = wrist[:3, 3] - [offset, 0.0, 0.0]
            hand = self.hands[side].posed(angles, wrist[:3, :3], center)
            distance = self.pairs[side].summary(self.posed_parts(list(hand.values())), self.fixture, Counter())["distance_m"]
            if distance >= margin:
                return float(offset)
            if distance > best[0]:
                best = (distance, float(offset))
        return best[1]


class ArmIK:
    def __init__(self, chain):
        from g1_pose import axis_matrix

        self.chain = chain
        self.lower, self.upper = np.array([joint.limits for joint in chain]).T
        self.axis_matrix = axis_matrix

    def fk(self, angles):
        frame = np.eye(4)
        pivots, axes = [], []
        for joint, angle in zip(self.chain, angles, strict=True):
            frame = frame @ joint.before
            pivots.append(frame[:3, 3])
            axes.append(frame[:3, joint.axis])
            frame = frame @ self.axis_matrix(joint.axis, angle) @ joint.after
        jacobian = np.vstack((np.cross(axes, frame[:3, 3] - pivots).T, np.array(axes).T))
        return frame, jacobian

    def solve(self, target, previous, neutral, period):
        angles = previous.copy()
        for _ in range(6):
            frame, jacobian = self.fk(angles)
            rotation_error = Rotation.from_matrix(target[:3, :3] @ frame[:3, :3].T).as_rotvec()
            error = np.r_[target[:3, 3] - frame[:3, 3], 0.12 * rotation_error]
            if np.linalg.norm(error) < 0.00015:
                break
            jacobian[3:] *= 0.12
            null_step = (neutral - angles) * 0.035
            correction = np.linalg.solve(jacobian @ jacobian.T + 1.5e-5 * np.eye(6),
                                         error - jacobian @ null_step)
            delta = jacobian.T @ correction + null_step
            angles = np.clip(angles + np.clip(delta, -0.12, 0.12), self.lower, self.upper)
        angles = np.clip(angles, previous - 4.5 * period, previous + 4.5 * period)
        frame, _ = self.fk(angles)
        return angles, np.linalg.norm(frame[:3, 3] - target[:3, 3]), math.degrees(
            Rotation.from_matrix(target[:3, :3] @ frame[:3, :3].T).magnitude())


class BoxGrip:
    """Close the loop around the dynamic box with the existing encircling grip."""

    def __init__(self, solvers, arm_indices, fingers, previous, torso, box, base, bottom, slip, period):
        self.solvers = solvers
        self.arm_indices = arm_indices
        self.fingers = fingers
        self.period = period
        self.reference = previous.copy()
        self.box_at_hold = transform(box)
        self.slip_at_hold = slip.copy()
        self.bottom_at_hold = bottom
        self.base_at_hold = base[:2].copy()
        self.base_xy = self.base_at_hold.copy()
        box_inverse = inverse(self.box_at_hold)
        self.box_to_wrist = [box_inverse @ transform(torso) @ solver.fk(previous[indices])[0]
                             for solver, indices in zip(solvers, arm_indices, strict=True)]
        self.support = np.full(2, 2.45)
        self.trim = np.zeros(2)
        self.height_trim = 0.0
        self.translation_trim = np.zeros((2, 3))
        self.rotation_trim = np.zeros((2, 3))

    def update(self, previous, torso, box, base, bottom, slip, support, requested_height,
               *, travel, lowering, blend, level=True, hand_feedback=True):
        result = previous.copy()
        actual_box = transform(box)
        self.base_xy += (1 - math.exp(-self.period / 0.07)) * (base[:2] - self.base_xy)
        box_target = self.box_at_hold.copy()
        box_target[:2, 3] += self.base_xy - self.base_at_hold
        box_target[:2, 3] = 0.75 * box_target[:2, 3] + 0.25 * box[:2]
        # Increase the commanded height for a low measured box. Bound the
        # correction so an unsupported specimen cannot drag the robot down.
        vertical_error = requested_height - bottom
        self.height_trim = np.clip(self.height_trim + 0.60 * self.period * vertical_error, -0.012, 0.012)
        box_target[2, 3] = (self.box_at_hold[2, 3] + requested_height - self.bottom_at_hold
                            + np.clip(0.23 * vertical_error, -0.006, 0.006) + self.height_trim)
        if level:
            yaw = Rotation.from_matrix(self.box_at_hold[:3, :3]).as_euler("xyz")[2]
            roll, pitch, _ = Rotation.from_quat(box[3:]).as_euler("xyz")
            level_rotation = Rotation.from_euler("xyz", (
                np.clip(-0.18 * roll, -0.03, 0.03), np.clip(-0.18 * pitch, -0.03, 0.03), yaw,
            ))
            hold_rotation = Rotation.from_matrix(self.box_at_hold[:3, :3])
            box_target[:3, :3] = (hold_rotation * Rotation.from_rotvec(
                blend * (hold_rotation.inv() * level_rotation).as_rotvec())).as_matrix()
        self.support += (1 - math.exp(-self.period / 0.14)) * (support - self.support)
        world_to_torso = inverse(transform(torso))
        diagnostics = []
        wrist_targets = []
        for i, solver in enumerate(self.solvers):
            wrist_goal = box_target @ self.box_to_wrist[i]
            if hand_feedback:
                imbalance = self.support[1 - i] - self.support[i]
                force_offset = np.clip(0.00030 * imbalance, -0.0010, 0.0010)
                slip_offset = np.clip(-0.19 * (slip[i] - self.slip_at_hold[i]), -0.0015, 0.0015)
                wrist_goal[2, 3] += force_offset
                wrist_goal[:3, 3] += slip_offset * actual_box[:3, 1]
                target_trim = np.clip((1.05 - self.support[i]) * 0.006, 0.0, 0.015)
                self.trim[i] += (1 - math.exp(-self.period / 0.20)) * (target_trim - self.trim[i])
                finger_indices = self.fingers[i]
                result[finger_indices] = self.reference[finger_indices] * (1 + self.trim[i])
            local_target = world_to_torso @ wrist_goal
            indices = self.arm_indices[i]
            neutral = solver.fk(self.reference[indices])[0]
            if lowering:
                neutral[:3, 3] += world_to_torso[:3, 2] * (requested_height - self.bottom_at_hold)
            # A rigid world wrist target fights the floating base through both
            # handles. Limit and filter the correction around the proven grasp.
            bounds = np.array([0.010, 0.007, 0.018]) if travel else np.array([0.0018, 0.0018, 0.005])
            gain = 0.65 if travel else 0.32
            translation = np.clip(gain * (local_target[:3, 3] - neutral[:3, 3]), -bounds, bounds)
            rotvec = Rotation.from_matrix(local_target[:3, :3] @ neutral[:3, :3].T).as_rotvec()
            rotation = np.clip(gain * rotvec, -0.045 if travel else -0.016, 0.045 if travel else 0.016)
            filter_gain = 1 - math.exp(-self.period / 0.16)
            self.translation_trim[i] += filter_gain * (translation - self.translation_trim[i])
            self.rotation_trim[i] += filter_gain * (rotation - self.rotation_trim[i])
            local_target = neutral.copy()
            local_target[:3, 3] += self.translation_trim[i]
            local_target[:3, :3] = Rotation.from_rotvec(self.rotation_trim[i]).as_matrix() @ neutral[:3, :3]
            result[indices], pos, angle = solver.solve(local_target, previous[indices], self.reference[indices],
                                                       self.period)
            diagnostics.append((pos, angle))
            wrist_targets.append(torso[:3] + Rotation.from_quat(torso[3:]).apply(local_target[:3, 3]))
        return result, np.array(diagnostics), np.array(wrist_targets)
