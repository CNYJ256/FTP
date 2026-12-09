"""Replay the experiment 05 carry baselines on the experiment 06 physics clock."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attempt_05"))
from carry import main


if __name__ == "__main__":
    main(physics_substep_choices=(1, 2, 5), control_hz_choices=(100, 120, 200))
