"""Apply right-foot landing attitude compensation to a G1 step reference."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator


# Local time in the narrow-step diagnostic. Other step profiles map these
# times between their stand, swing, recenter, standing, and end boundaries.
NARROW_BOUNDARIES_S = (0.0, 3.15, 3.65, 5.05, 5.70)
RIGHT_ANKLE_CORRECTION_DEG = {
    "roll": ((0.00, 0.00), (3.45, 0.00), (3.60, 2.05), (3.83, 2.15), (4.15, 3.45),
             (4.44, 3.65), (4.76, 1.85), (5.16, 0.65), (5.70, 0.65)),
    "pitch": ((0.00, 0.00), (3.46, 0.00), (3.60, -0.23), (3.78, -0.23),
              (4.12, -0.25), (4.42, -0.25), (4.85, 0.00), (5.70, 0.00)),
}
LAND_LOAD_GAIN_RAD = 0.038
LAND_MAX_KNEE_TRIM_RAD = 0.022


def apply_landing_attitude(target, *, balance_load=False):
    """Adjust ankle targets while preserving the support timing and footholds."""
    if "step_landing_attitude" in target:
        raise ValueError("Landing attitude compensation is already present")
    frames = target["keyframes"]
    phase_times = {}
    for frame in frames:
        phase_times.setdefault(frame["phase"], frame["time_s"])
    carried = "carry_step_stand" in phase_times
    prefix = "carry_step_" if carried else ""
    end_phase = "lower" if carried else "end"
    boundaries = [phase_times[prefix + phase] for phase in ("stand", "swing", "recenter", "standing")]
    boundaries.append(phase_times[end_phase])
    if np.any(np.diff(boundaries) <= 0):
        raise ValueError("Expected one ordered stand, swing, recenter, and recovery sequence")
    active = [frame for frame in frames if frame["time_s"] >= boundaries[0]]
    times = np.interp([frame["time_s"] for frame in active], boundaries, NARROW_BOUNDARIES_S)
    for axis, knots in RIGHT_ANKLE_CORRECTION_DEG.items():
        knot_times, degrees = zip(*knots)
        correction_rad = np.deg2rad(PchipInterpolator(knot_times, degrees)(times))
        joint = f"right_ankle_{axis}_joint"
        for frame, angle in zip(active, correction_rad):
            frame["joint_angle_rad"][joint] += float(angle)
    target["step_landing_attitude"] = {
        "method": "Right ankle roll and pitch feedforward fitted to the unloaded narrow diagnostic",
        "boundaries_s": boundaries,
        "nominal_boundaries_s": NARROW_BOUNDARIES_S,
        "right_ankle_correction_knots_deg": RIGHT_ANKLE_CORRECTION_DEG,
    }
    if balance_load:
        target["step_balance"].update(
            land_load_gain_rad=LAND_LOAD_GAIN_RAD,
            land_max_knee_trim_rad=LAND_MAX_KNEE_TRIM_RAD,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--balance-load", action="store_true",
                        help="enable the verified differential landing-load correction")
    args = parser.parse_args()
    target = json.loads(args.source.read_text(encoding="utf-8"))
    if args.balance_load and "step_balance" not in target:
        parser.error("--balance-load requires a source step with balance settings")
    apply_landing_attitude(target, balance_load=args.balance_load)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(target, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
