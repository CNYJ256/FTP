"""Frozen Unitree G1 and NVIDIA Decoupled WBC policy adapters at 50 Hz."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
POLICY_DATA = ROOT / "data/attempt_06/policies"
WEIGHTS_DIR = POLICY_DATA / "weights"
UNITREE_REF = "276801e46c5d433564f24658bac64f254b7d2d4b"
WBC_REF = "1e1ec4f5f27e6c3e03048f693bd7c60cce04afda"
UNITREE_RAW = f"https://raw.githubusercontent.com/unitreerobotics/unitree_rl_gym/{UNITREE_REF}"
WBC_RAW = f"https://raw.githubusercontent.com/NVlabs/GR00T-WholeBodyControl/{WBC_REF}"
WBC_LFS = f"https://media.githubusercontent.com/media/NVlabs/GR00T-WholeBodyControl/{WBC_REF}"
WBC_G1 = "decoupled_wbc/sim2mujoco/resources/robots/g1"
WEIGHTS = {
    "motion.pt": (
        f"{UNITREE_RAW}/deploy/pre_train/g1/motion.pt",
        "cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d",
    ),
    "GR00T-WholeBodyControl-Balance.onnx": (
        f"{WBC_LFS}/{WBC_G1}/policy/GR00T-WholeBodyControl-Balance.onnx",
        "f645da599d4ca3d29ed273c8f4712620bb680d34977469ca3aeabe5bb9631c18",
    ),
    "GR00T-WholeBodyControl-Walk.onnx": (
        f"{WBC_LFS}/{WBC_G1}/policy/GR00T-WholeBodyControl-Walk.onnx",
        "7c82255b6905ffcc4468fa7f8ddcf7b70db168cf1042107ccab887cb6a8e5407",
    ),
}

LEGS = tuple(
    f"{side}_{name}_joint"
    for side in ("left", "right")
    for name in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
)
WAIST = tuple(f"waist_{axis}_joint" for axis in ("yaw", "roll", "pitch"))
ARMS = tuple(
    f"{side}_{name}_joint"
    for side in ("left", "right")
    for name in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
)
LEG_DEFAULTS = (-0.1, 0.0, 0.0, 0.3, -0.2, 0.0) * 2
LEG_KD = (2, 2, 2, 4, 2, 2) * 2
LEG_EFFORT = (88, 139, 88, 139, 50, 50) * 2
ARM_EFFORT = (25, 25, 25, 25, 25, 5, 5) * 2
LEFT_LEG_LIMITS = ((-2.5307, 2.8798), (-0.5236, 2.9671), (-2.7576, 2.7576),
                   (-0.087267, 2.8798), (-0.87267, 0.5236), (-0.2618, 0.2618))
RIGHT_LEG_LIMITS = (LEFT_LEG_LIMITS[0], (-2.9671, 0.5236), *LEFT_LEG_LIMITS[2:])
LEFT_ARM_LIMITS = ((-3.0892, 2.6704), (-1.5882, 2.2515), (-2.618, 2.618), (-1.0472, 2.0944),
                   (-1.97222, 1.97222), (-1.61443, 1.61443), (-1.61443, 1.61443))
RIGHT_ARM_LIMITS = (LEFT_ARM_LIMITS[0], (-2.2515, 1.5882), *LEFT_ARM_LIMITS[2:])
AXIS = {"pitch": (0, 1, 0), "roll": (1, 0, 0), "yaw": (0, 0, 1),
        "knee": (0, 1, 0), "elbow": (0, 1, 0)}


def checked_weight(name, weights_dir):
    path = Path(weights_dir) / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run policies.py --fetch-weights.")
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != WEIGHTS[name][1]:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual}")
    return path


def fetch_weights(weights_dir):
    weights_dir = Path(weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in WEIGHTS.items():
        path = weights_dir / name
        if not path.is_file():
            with urlopen(url, timeout=60) as response:
                blob = response.read()
            if sha256(blob).hexdigest() != digest:
                raise ValueError(f"Download hash mismatch for {url}")
            path.write_bytes(blob)
        print(checked_weight(name, weights_dir))


@dataclass(frozen=True)
class PolicyFrame:
    observation: np.ndarray
    raw_action: np.ndarray
    target: np.ndarray
    mode: str


@dataclass(frozen=True)
class PolicySpec:
    joint_names: tuple[str, ...]
    action_count: int
    default_q: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    effort_limit: np.ndarray
    joint_limit: np.ndarray

    @property
    def action_names(self):
        return self.joint_names[:self.action_count]

    @property
    def joint_axis(self):
        return np.asarray([AXIS[joint.rsplit("_", 2)[-2]] for joint in self.joint_names])


def policy_spec(name):
    if name == "unitree":
        return PolicySpec(LEGS, 12, np.asarray(LEG_DEFAULTS, dtype=np.float32),
                          np.asarray((100, 100, 100, 150, 40, 40) * 2, dtype=np.float32),
                          np.asarray(LEG_KD, dtype=np.float32), np.asarray(LEG_EFFORT),
                          np.asarray(LEFT_LEG_LIMITS + RIGHT_LEG_LIMITS))
    if name == "wbc":
        return PolicySpec(LEGS + WAIST + ARMS, 15, np.asarray(LEG_DEFAULTS + (0,) * 17, dtype=np.float32),
                          np.asarray((150, 150, 150, 200, 40, 40) * 2 + (250,) * 3 + (100,) * 14,
                                     dtype=np.float32),
                          np.asarray(LEG_KD + (5,) * 3 + (0.5,) * 14, dtype=np.float32),
                          np.asarray(LEG_EFFORT + (88, 50, 50) + ARM_EFFORT),
                          np.asarray(LEFT_LEG_LIMITS + RIGHT_LEG_LIMITS + ((-2.618, 2.618), (-0.52, 0.52),
                                     (-0.52, 0.52)) + LEFT_ARM_LIMITS + RIGHT_ARM_LIMITS))
    raise ValueError(f"Unknown frozen G1 policy: {name!r}")


def projected_gravity(quat_xyzw, unitree):
    x, y, z, w = quat_xyzw
    gz = 1 - 2 * (w * w + z * z) if unitree else -(w * w - x * x - y * y + z * z)
    return np.asarray((2 * (w * y - x * z), -2 * (y * z + w * x), gz))


class FrozenPolicy:
    def __init__(self, name, weights_dir):
        self.name = name
        spec = policy_spec(name)
        self.spec = spec
        self.joint_names = spec.joint_names
        self.action_names = spec.action_names
        self.default_q = spec.default_q
        self.kp = spec.kp
        self.kd = spec.kd
        self.effort_limit = spec.effort_limit
        self.joint_limit = spec.joint_limit
        self.joint_axis = spec.joint_axis
        self.weight_paths = {}
        if name == "unitree":
            import torch

            path = checked_weight("motion.pt", weights_dir)
            self.weight_paths["unitree"] = path
            model = torch.jit.load(str(path), map_location="cpu").eval()

            def predict(observation, mode):
                with torch.inference_mode():
                    return model(torch.from_numpy(observation[None])).numpy().reshape(-1)

            def reset_memory():
                with torch.inference_mode():
                    model.reset_memory()

            self.predict = predict
            self.reset_memory = reset_memory
        else:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            sessions = {}
            for mode in ("balance", "walk"):
                path = checked_weight(f"GR00T-WholeBodyControl-{mode.title()}.onnx", weights_dir)
                self.weight_paths[mode] = path
                session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
                sessions[mode] = (session, session.get_inputs()[0].name)

            def predict(observation, mode):
                session, input_name = sessions[mode]
                return session.run(None, {input_name: observation[None]})[0].reshape(-1)

            self.predict = predict
        self.reset()

    def reset(self):
        self.previous_action = np.zeros(len(self.action_names), dtype=np.float32)
        self.history = deque([np.zeros(86, dtype=np.float32) for _ in range(6)], maxlen=6)
        if self.name == "unitree":
            self.reset_memory()

    def step(self, q, dq, quat_xyzw, omega_body, command, time_s, *, height_m=0.74, rpy=(0.0, 0.0, 0.0)):
        """Read radians, rad/s, body-frame omega and local [m/s, m/s, rad/s] every 0.02 s."""
        q = np.asarray(q)
        dq = np.asarray(dq)
        omega_body = np.asarray(omega_body)
        command = np.asarray(command, dtype=np.float32)
        if q.shape != self.default_q.shape or dq.shape != q.shape:
            raise ValueError("q and dq must follow policy.joint_names")
        q_rel = q - self.default_q
        dq_scaled = dq * 0.05
        unitree = self.name == "unitree"
        gravity = projected_gravity(quat_xyzw, unitree)
        if unitree:
            phase = 2 * np.pi * ((time_s % 0.8) / 0.8)
            obs = np.concatenate((omega_body * 0.25, gravity, command * (2, 2, 0.25),
                                  q_rel, dq_scaled, self.previous_action, (np.sin(phase), np.cos(phase))))
            obs = obs.astype(np.float32)
            mode = "unitree"
        else:
            obs = np.concatenate((command * (2, 2, 0.5), (height_m,), rpy, omega_body * 0.5, gravity,
                                  q_rel, dq_scaled, self.previous_action))
            self.history.append(obs.astype(np.float32))
            obs = np.concatenate(self.history)
            mode = "balance" if np.linalg.norm(command) <= 0.05 else "walk"
        action = self.predict(obs, mode)
        if action.shape != self.previous_action.shape or not np.isfinite(action).all():
            raise ValueError(f"Invalid {self.name}/{mode} policy output")
        self.previous_action = action.copy()
        return PolicyFrame(obs, action, self.default_q[:len(action)] + 0.25 * action, mode)


def load_policy(name, weights_dir=None):
    return FrozenPolicy(name, WEIGHTS_DIR if weights_dir is None else weights_dir)


def write_manifest(weights_dir):
    result = {
        "policy_hz": 50,
        "weight_fetch_command": "conda run -n torch python scripts/attempt_06/policies.py --fetch-weights",
        "weights": {name: {"url": url, "sha256": digest} for name, (url, digest) in WEIGHTS.items()},
        "controllers": {},
    }
    for name in ("unitree", "wbc"):
        policy = load_policy(name, weights_dir)
        result["controllers"][name] = {
            "ref": UNITREE_REF if name == "unitree" else WBC_REF,
            "action_names": policy.action_names,
            "observation_joint_order": policy.joint_names,
            "network_state_on_reset": ("zero LSTM hidden and cell states, zero previous action" if name == "unitree"
                                       else "five zero frames precede the first live frame, zero previous action"),
            "observation_layout": (["base_omega * 0.25", "base_projected_gravity", "command * [2, 2, 0.25]",
                                    "relative_joint_radians", "joint_rad_s * 0.05", "previous_raw_action",
                                    "sin_phase", "cos_phase"] if name == "unitree" else
                                   ["command * [2, 2, 0.5]", "height_m", "rpy_rad", "base_omega * 0.5",
                                    "base_projected_gravity", "relative_joint_radians", "joint_rad_s * 0.05",
                                    "previous_raw_action"]),
            "action_scale_rad": 0.25,
            "parameters_by_joint": {
                joint: {"axis_in_joint_frame": policy.joint_axis[i].tolist(),
                        "limits_rad": policy.joint_limit[i].tolist(), "default_rad": float(policy.default_q[i]),
                        "kp_nm_per_rad": float(policy.kp[i]), "kd_nm_per_rad_s": float(policy.kd[i]),
                        "effort_limit_nm": int(policy.effort_limit[i])}
                for i, joint in enumerate(policy.joint_names)
            },
        }
    POLICY_DATA.mkdir(parents=True, exist_ok=True)
    (POLICY_DATA / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-dir", type=Path, default=WEIGHTS_DIR)
    parser.add_argument("--fetch-weights", action="store_true")
    args = parser.parse_args()
    if args.fetch_weights:
        fetch_weights(args.weights_dir)
    write_manifest(args.weights_dir)
