"""Read observed control transitions from an experiment-six loaded episode.

The frozen baseline has no stochastic action input. These transitions expose its
reference and applied commands separately for a later residual controller.
"""

import json
from pathlib import Path

import numpy as np


def control_transitions(directory):
    """Return transitions observed at each upper-body control boundary.

    Time is in seconds, world position in metres, joint angles in radians.
    Policy-frame observations retain the frozen WBC's separate 50 Hz cadence.
    A controller tick maps its before-state to the next control boundary.
    """
    directory = Path(directory)
    metadata = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    physics_dt = metadata["time_step_s"]
    control_dt = metadata["control_time_step_s"]
    stride = round(control_dt / physics_dt)
    if stride < 1 or not np.isclose(stride * physics_dt, control_dt, atol=1e-9, rtol=0):
        raise ValueError("Control period must align with the physics samples")
    with np.load(directory / "trace.npz", allow_pickle=False) as trace:
        if len(trace["step"]) != metadata["samples"] or not np.array_equal(trace["step"], np.arange(metadata["samples"])):
            raise ValueError("Trace rows do not match the experiment sample grid")
        ticks = np.arange(stride, metadata["samples"], stride)
        end = np.minimum(ticks + stride - 1, metadata["samples"] - 1)
        before = ticks - 1
        placement = trace["placement_hold_blend"][ticks] if "placement_hold_blend" in trace else np.zeros(len(ticks))
        fields = ("base_xyz_m", "base_quaternion_xyzw", "base_velocity_xyz_m_s", "base_angular_velocity_xyz_rad_s",
                  "joint_angle_rad", "joint_velocity_rad_s", "box_pose_xyzw", "box_velocity_xyz_m_s",
                  "box_angular_velocity_xyz_rad_s", "wrist_xyz_m", "wrist_quaternion_xyzw", "hand_bar_local_y_m",
                  "ground_normal_force_xyz_n", "filtered_support_n", "hand_bar_contact")
        return {
            "joint_name": trace["joint_name"],
            "command_time_s": trace["time_s"][before],
            "duration_s": trace["time_s"][end] - trace["time_s"][before],
            "phase": trace["phase"][ticks],
            "wbc_authority": trace["blend"][ticks] * (1 - placement),
            "state": {field: trace[field][before] for field in fields},
            "next_state": {field: trace[field][end] for field in fields},
            "baseline_requested_rad": trace["joint_requested_target_rad"][ticks],
            "applied_target_rad": trace["joint_drive_target_rad"][ticks],
            "observed_joint_torque_nm": trace["joint_projected_torque_nm"][end],
            "termination_reason": metadata["termination_reason"],
            "policy_trace": directory / "policy_trace.npz",
        }
