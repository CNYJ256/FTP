"""Build and render the Isaac Sim furniture-move sequence."""

import argparse
from pathlib import Path

from isaac_capture import Capture, g1_asset, running_sim
from move_scene import FPS, FRAME_COUNT, MOVE_CAMERA, PACKAGE_CAMERA, PACKAGE_SCENE, SCENE, bake
from project_paths import RENDER_DIR
from shots import CAMERA_CUT_FRAMES, bedroom_preview_start_frame


def render(app, args, scene, first, count, directory):
    import carb.settings
    import omni.timeline
    import omni.usd

    context = omni.usd.get_context()
    if not context.open_stage(str(scene)):
        raise RuntimeError(f"Could not open {scene}")
    app.reset_render_settings()
    timeline = omni.timeline.get_timeline_interface()
    timeline.pause()
    camera = PACKAGE_CAMERA if args.package_only else MOVE_CAMERA
    if args.package_only:
        from pxr import Usd, UsdGeom

        stage = context.get_stage()
        robot = stage.GetPrimAtPath("/World/G1")
        if robot:
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                UsdGeom.Imageable(robot).MakeInvisible()

    settings = carb.settings.get_settings()
    directory.mkdir(parents=True, exist_ok=True)
    with Capture(camera, args.width, args.height, args.subframes) as capture:
        for index in range(count):
            frame = first + index
            timeline.set_current_time(frame / FPS)
            cut = not args.package_only and frame in CAMERA_CUT_FRAMES
            if cut:
                settings.set("/rtx-transient/post/dlss/forceParamReset", True)
            capture.frame(directory / f"frame_{index:05d}.png", warmup=index == 0 or cut)
            if index % (FPS * 5) == 0 or index == count - 1:
                print(f"Captured {index + 1}/{count} (scene frame {frame})", flush=True)
    print(f"Saved {count} frames in {directory}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--g1-usd", help="Path or URL to the official Unitree G1 asset")
    parser.add_argument("--reuse-scene", action="store_true", help="Use an already baked scene")
    parser.add_argument("--build-only", action="store_true", help="Export the scene without capturing frames")
    parser.add_argument("--preview", action="store_true", help="Capture a three-second clip centered on d02")
    parser.add_argument("--package-only", action="store_true", help="Use the overhead route camera and hide G1")
    parser.add_argument("--start-frame", type=int)
    parser.add_argument("--count", type=int)
    parser.add_argument("--frames-dir", type=Path)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--subframes", type=int, default=1)
    parser.add_argument("--renderer", default="RealTimePathTracing")
    args = parser.parse_args()
    if min(args.width, args.height, args.subframes) < 1:
        parser.error("resolution and subframes must be positive")
    if args.width * 9 != args.height * 16:
        parser.error("the baked camera uses a 16:9 aspect ratio")
    if args.build_only and args.reuse_scene:
        parser.error("--build-only requires a new scene")

    first = args.start_frame
    if first is None:
        first = bedroom_preview_start_frame() if args.preview else 0
    count = args.count if args.count is not None else 3 * FPS if args.preview else FRAME_COUNT - first
    if first < 0 or count < 1 or first + count > FRAME_COUNT:
        parser.error(f"requested capture must lie within frames 0–{FRAME_COUNT - 1}")
    mode = "preview_frames" if args.preview else "package_frames" if args.package_only else "frames"
    directory = args.frames_dir or RENDER_DIR / mode

    with running_sim(args.width, args.height, args.renderer) as app:
        default_scene = PACKAGE_SCENE if args.package_only else SCENE
        scene = (args.scene or default_scene).resolve()
        if not args.reuse_scene:
            bake(scene, None if args.package_only else g1_asset(args.g1_usd), include_robot=not args.package_only)
        if not args.build_only:
            render(app, args, scene, first, count, directory)


if __name__ == "__main__":
    main()
