"""Render the accepted two-G1 reference at 6× playback speed."""

from pathlib import Path
import sys


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scripts/attempt_03"))
    from replay import main

    main(
        reference_path=root / "data/attempt_04/accepted/reference_motion.npz",
        scene_path=root / "usd/attempt_04/dual_move.usdc",
        video_path=root / "render/attempt_04/dual_move.mp4",
        namespace="attempt04",
        size=(1280, 720),
        playback_speed=6.0,
        require_pass=True,
    )
