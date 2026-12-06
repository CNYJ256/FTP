"""Bake, check and render the two-G1 entry preview in Isaac Sim."""

import argparse
from pathlib import Path
import sys

from shapely.geometry import LineString
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attempt_01"))

from dual_motion import FRAME_COUNT, FPS, HANDLE_DEPTH, ROLES, SHOT_CUT, DualMotion
from encode_move import _encode
from isaac_capture import Capture, g1_asset, running_sim, set_camera
from motion import GRIP_HALF_SPAN, GRIP_HEIGHT, WALL_HEIGHT, Timeline, footprint, offset, rotate as rotate_xy
from move_scene import APARTMENT, cube, lighting, relative_asset
from project_paths import REPO_ROOT


SCENE = REPO_ROOT / "usd/attempt_02/dual_entry.usdc"
RENDER_DIR = REPO_ROOT / "render/attempt_02"
CAMERA = "/World/Cameras/Move"
OVERHEAD = "/World/Cameras/Overhead"
SIZE = (960, 540)


def carton_model(stage, dimensions):
    from pxr import UsdGeom

    path = "/World/Package"
    model = UsdGeom.Xform.Define(stage, path)
    length, width, height = dimensions
    cube(stage, f"{path}/Carton", dimensions, (0, 0, 0), (0.46, 0.28, 0.14))
    cube(stage, f"{path}/Tape", (length, 0.075, 0.004), (0, 0, height / 2), (0.60, 0.43, 0.25))
    strap = (0.045, 0.069, 0.086)
    for lane, y in (("Left", -GRIP_HALF_SPAN), ("Right", GRIP_HALF_SPAN)):
        cube(stage, f"{path}/{lane}Top", (length + 0.006, 0.043, 0.005), (0, y, height / 2), strap)
        for role, sign in ROLES.items():
            face = sign * length / 2
            name = f"{path}/{role}{lane}"
            z = GRIP_HEIGHT - height / 2
            cube(stage, f"{name}Strap", (0.005, 0.043, height), (face, y, 0), strap)
            cube(stage, f"{name}Handle", (0.011, 0.124, 0.019), (face + sign * HANDLE_DEPTH, y, z), strap)
            for end, dy in (("A", -0.059), ("B", 0.059)):
                cube(stage, f"{name}Anchor{end}", (HANDLE_DEPTH, 0.013, 0.019),
                     (face + sign * HANDLE_DEPTH / 2, y + dy, z), strap)
    label_x, label_z = 0.25, 0.48
    cube(stage, f"{path}/ShippingLabel", (0.20, 0.002, 0.125),
         (label_x, -width / 2, label_z), (0.76, 0.72, 0.62))
    ink = (0.14, 0.16, 0.16)
    ink_y = -width / 2 - 0.0012
    for row, (dx, line_width) in enumerate(((-0.025, 0.121), (-0.042, 0.087))):
        cube(stage, f"{path}/LabelLine{row}", (line_width, 0.001, 0.005),
             (label_x + dx, ink_y, label_z + 0.042 - row * 0.016), ink)
    bar_widths = (0.005, 0.003, 0.006, 0.003, 0.005, 0.008, 0.003, 0.005, 0.004, 0.007, 0.003)
    for index, bar_width in enumerate(bar_widths):
        cube(stage, f"{path}/Barcode{index}", (bar_width, 0.001, 0.035),
             (label_x - 0.077 + 0.015 * index, ink_y, label_z - 0.025), ink)
    return model.AddTranslateOp(), model.AddRotateZOp()


def bake():
    from pxr import Gf, Usd, UsdGeom
    from g1_pose import G1Pose

    SCENE.parent.mkdir(parents=True, exist_ok=True)
    working = SCENE.with_suffix(".pending.usdc")
    stage = Usd.Stage.CreateNew(str(working))
    stage.GetRootLayer().subLayerPaths = [relative_asset(SCENE, APARTMENT)]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(FRAME_COUNT - 1)
    stage.SetTimeCodesPerSecond(FPS)
    stage.SetFramesPerSecond(FPS)
    stage.GetRootLayer().customLayerData = {"cameraSettings": {"boundCamera": CAMERA}}
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/Apartment/Route")).MakeInvisible()

    asset = relative_asset(SCENE, g1_asset())
    robots = {role: G1Pose(stage, asset, f"/World/G1_{role}") for role in ROLES}
    floor = Timeline()
    walls = unary_union(floor.wall_tree.geometries)
    door = next(door for door in floor.floor["doors"] if door["id"] == "d01")
    opening = LineString([(x, -y) for x, y in (door["clear_start"], door["clear_end"])])
    motion = DualMotion(floor.box_size)
    translate, rotate = carton_model(stage, motion.box_size)
    lighting(stage)
    camera = UsdGeom.Camera.Define(stage, CAMERA)
    camera_motion = camera.AddTransformOp()
    overhead = UsdGeom.Camera.Define(stage, OVERHEAD)
    set_camera(overhead, overhead.AddTransformOp(), (7.30, -9.58, 7.7), (7.30, -9.58, 0),
               (0, 1, 0), 43, Usd.TimeCode.Default())

    clearances = {name: (float("inf"), 0) for name in ("Carton", *ROLES)}
    contacts = {name: [] for name in clearances}
    crossings = {}
    previous = {}
    grip_error = foot_error = 0.0
    for frame in range(FRAME_COUNT):
        seconds = frame / FPS
        time = Usd.TimeCode(frame)
        center, yaw = motion.carton(seconds)
        translate.Set(Gf.Vec3d(*center), time)
        rotate.Set(yaw, time)
        length, width = motion.box_size[:2]
        footprints = {"Carton": [footprint(center, yaw, length + 0.006, width + 0.004)]}
        for sign in ROLES.values():
            for lane in (-1, 1):
                handle = offset(center, yaw, (sign * (length / 2 + HANDLE_DEPTH / 2), lane * GRIP_HALF_SPAN, 0))
                footprints["Carton"].append(footprint(handle, yaw, HANDLE_DEPTH + 0.011, 0.132))
        positions = {"Carton": center}
        for role, robot in robots.items():
            sample = robot.apply(motion.sample(seconds, role), time)
            positions[role] = sample.robot_root
            footprints[role] = robot.wall_footprints(time, WALL_HEIGHT)
            if sample.grip_weight == 1:
                grip_error = max(grip_error, *sample.wrist_errors.values())
            foot_error = max(foot_error, *sample.foot_errors.values())
        for name, position in positions.items():
            xy = position[:2]
            if frame and name not in crossings and xy != previous[name]:
                travel = LineString((previous[name], xy))
                crossing = travel.intersection(opening)
                if not crossing.is_empty:
                    crossings[name] = (frame - 1 + travel.project(crossing) / travel.length) / FPS
            previous[name] = xy
            distance = min(shape.distance(walls) for shape in footprints[name])
            clearances[name] = min(clearances[name], (distance, frame))
            if not distance:
                contacts[name].append(frame)

        x, y = center[:2]
        if seconds < SHOT_CUT:
            target = (x, y, 0.81)
            eye = (x + 0.34, y - 4.20, 2.37)
            fov = 50
        else:
            target = (x + 0.06, y + 0.01, 0.73)
            dx, dy = rotate_xy(0.38, -4.10, yaw)
            eye = (x + dx, y + dy, 5.65)
            fov = 47
        set_camera(camera, camera_motion, eye, target, (0, 0, 1), fov, time)
        if frame % (FPS * 2) == 0:
            print(f"Baked frame {frame}/{FRAME_COUNT - 1}", flush=True)

    for name, (distance, frame) in clearances.items():
        print(f"{name}: min wall clearance {distance:.4f} m at {frame / FPS:.2f}s; "
              f"contacts {len(contacts[name])}; first {contacts[name][:6]}", flush=True)
    print(f"Door-center crossings (s): { {name: round(value, 3) for name, value in crossings.items()} }", flush=True)
    print(f"Max hand target error {grip_error:.4f} m; max foot target error {foot_error:.4f} m", flush=True)
    if any(contacts.values()) or not crossings.get("Lead", float("inf")) < crossings.get("Carton", 0) < crossings.get("Follow", 0):
        raise ValueError("Expected a contact-free crossing in lead, carton, follower order.")
    stage.GetRootLayer().Save()
    del robots, stage
    working.replace(SCENE)
    print(f"Saved {SCENE}", flush=True)


def render(app, stills):
    import carb.settings
    import omni.timeline
    import omni.usd

    if not omni.usd.get_context().open_stage(str(SCENE)):
        raise RuntimeError(f"Could not open {SCENE}")
    app.reset_render_settings()
    timeline = omni.timeline.get_timeline_interface()
    timeline.pause()
    settings = carb.settings.get_settings()
    frames = (0, 42, 71, 134, 193, 235, 292, FRAME_COUNT - 1) if stills else range(FRAME_COUNT)
    directory = RENDER_DIR / ("preview_frames" if stills else "frames")
    directory.mkdir(parents=True, exist_ok=True)
    with Capture(CAMERA, *SIZE, 1) as capture:
        for frame in frames:
            timeline.set_current_time(frame / FPS)
            cut = frame == round(SHOT_CUT * FPS)
            if cut:
                settings.set("/rtx-transient/post/dlss/forceParamReset", True)
            capture.frame(directory / f"frame_{frame:05d}.png", warmup=stills or not frame or cut)
            if stills or frame % (FPS * 2) == 0:
                print(f"Captured frame {frame}/{FRAME_COUNT - 1}", flush=True)
    if not stills:
        video = RENDER_DIR / "dual_entry.mp4"
        stream = _encode(directory, video, FRAME_COUNT, preview=True)
        print(f"Verified {video} ({stream['nb_read_frames']} decoded frames)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build-only", action="store_true", help="Bake the USD and validate geometry")
    mode.add_argument("--reuse-scene", action="store_true", help="Render the existing validated USD")
    parser.add_argument("--stills", action="store_true", help="Render selected frames for visual review")
    args = parser.parse_args()
    with running_sim(*SIZE) as app:
        if not args.reuse_scene:
            bake()
        if not args.build_only:
            render(app, args.stills)


if __name__ == "__main__":
    main()
