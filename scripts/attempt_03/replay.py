"""Bake the measured reference poses to OpenUSD and render the same timeline at 24 fps."""

import argparse
from collections import deque
from hashlib import sha256
from math import ceil, cos, floor, isfinite, radians, sin
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[2]
REFERENCE = ROOT / "data/attempt_03/reference_motion.npz"
SCENE = ROOT / "usd/attempt_03/dual_move.usdc"
VIDEO = ROOT / "render/attempt_03/dual_move.mp4"
CAMERA = "/World/Cameras/Move"
OVERHEAD = "/World/Cameras/Overhead"
FPS = 24
SIZE = (960, 540)
CAMERA_CUT = round(3.25 * FPS)


def load_reference(path, playback_speed=1.0):
    import numpy as np

    with np.load(path, allow_pickle=False) as archive:
        reference = dict(archive)
    times = reference["time_s"]
    if (times.ndim != 1 or len(times) < 2 or times[0] != 0
            or not np.isfinite(times).all() or not np.all(np.diff(times) > 0)):
        raise ValueError("Reference timestamps must increase strictly from zero")

    count = ceil(round(float(times[-1]) / playback_speed * FPS, 10)) + 1
    source_times = np.arange(count) / FPS * playback_speed
    source_times = np.minimum(source_times, times[-1])
    for key in ("root_xyz_m", "root_yaw_deg", "joint_angle_rad", "carton_xyz_m", "carton_yaw_deg"):
        values = reference[key]
        if values.shape[0] != len(times) or not np.isfinite(values).all():
            raise ValueError(f"Invalid sample data in {key}")
        if key.endswith("_yaw_deg"):
            values = np.rad2deg(np.unwrap(np.deg2rad(values), axis=0))
        if (key == "joint_angle_rad"
                and str(reference.get("joint_interpolation", "")).startswith("PCHIP")):
            from scipy.interpolate import PchipInterpolator

            reference[key] = PchipInterpolator(times, values, axis=0)(source_times)
            continue
        columns = values.reshape(len(times), -1).T
        reference[key] = np.stack([np.interp(source_times, times, column) for column in columns], axis=1)
        reference[key] = reference[key].reshape(count, *values.shape[1:])

    indices = np.searchsorted(times, source_times + 1e-9, side="right") - 1
    reference["phase"] = reference["phase"][indices]
    return reference, count


def apply_robot_pose(robot, xyz, yaw, angle_by_name, time):
    from g1_pose import axis_matrix, chain_poses, to_usd

    def solve(start, chain):
        return chain_poses(start, chain, [angle_by_name[joint.name] for joint in chain])

    def write_chain(start, chain):
        poses = solve(start, chain)
        for joint, pose in zip(chain, poses):
            robot.body_motion[joint.child].Set(to_usd(pose), time)
        return poses[-1]

    root = axis_matrix(2, radians(float(yaw)))
    root[:3, 3] = xyz
    robot.root_motion.Set(to_usd(root), time)
    identity = axis_matrix(2, 0)
    torso = write_chain(identity, robot.waist)
    for side, arm in robot.arms.items():
        wrist = write_chain(torso, arm)
        write_chain(identity, robot.legs[side])
        if side in robot.hands:
            hand_op, hand_offset = robot.hands[side]
            hand_op.Set(to_usd(wrist @ hand_offset), time)
            for chain, ops, _ in robot.fingers[side]:
                for op, pose in zip(ops, solve(identity, chain)):
                    op.Set(to_usd(pose), time)


def bake(output, reference_path, reference, count, *, namespace, playback_speed, camera_cut):
    from pxr import Gf, Sdf, Usd, UsdGeom

    from g1_pose import G1Pose
    from isaac_capture import g1_asset, set_camera
    from motion import Timeline
    from move_scene import APARTMENT, lighting, relative_asset
    from preview import carton_model
    from geometry import add_collision_layer

    output.parent.mkdir(parents=True, exist_ok=True)
    working = output.with_name(f"{output.stem}.pending{output.suffix}")
    stage = Usd.Stage.CreateNew(str(working))
    stage.GetRootLayer().subLayerPaths = [relative_asset(output, APARTMENT)]
    world = stage.GetPrimAtPath("/World")
    stage.SetDefaultPrim(world)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(count - 1)
    stage.SetTimeCodesPerSecond(FPS)
    stage.SetFramesPerSecond(FPS)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.GetRootLayer().customLayerData = {
        "cameraSettings": {"boundCamera": CAMERA},
        "referenceSHA256": sha256(reference_path.read_bytes()).hexdigest(),
        "referenceSecondsPerPlaybackSecond": playback_speed,
    }
    failure = float(reference["first_failure_time_s"])
    validated_start, validated_end = reference["validated_time_range_s"]
    if isfinite(failure):
        world.CreateAttribute(f"{namespace}:firstFailureTimeSeconds", Sdf.ValueTypeNames.Double).Set(failure)
    world.CreateAttribute(f"{namespace}:validatedTimeRangeSeconds", Sdf.ValueTypeNames.Double2).Set(
        Gf.Vec2d(float(validated_start), float(validated_end)))
    phase = world.CreateAttribute(f"{namespace}:phase", Sdf.ValueTypeNames.String)
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/Apartment/Route")).MakeInvisible()

    asset = relative_asset(output, g1_asset())
    robots = [G1Pose(stage, asset, f"/World/G1_{role}") for role in reference["role"]]
    move, turn = carton_model(stage, tuple(reference["carton_size_m"].tolist()))
    add_collision_layer(stage, Timeline().floor)
    lighting(stage)
    camera = UsdGeom.Camera.Define(stage, CAMERA)
    tracking = camera.AddTransformOp()
    overhead = UsdGeom.Camera.Define(stage, OVERHEAD)
    overhead_tracking = overhead.AddTransformOp()

    names = reference["joint_name"].tolist()
    previous_phase = None
    for frame in range(count):
        time = Usd.TimeCode(frame)
        center = reference["carton_xyz_m"][frame]
        xyz = reference["root_xyz_m"][frame]
        move.Set(Gf.Vec3d(*center.tolist()), time)
        yaw = float(reference["carton_yaw_deg"][frame])
        turn.Set(yaw, time)
        for index, robot in enumerate(robots):
            by_name = dict(zip(names, reference["joint_angle_rad"][frame, index]))
            apply_robot_pose(robot, xyz[index], reference["root_yaw_deg"][frame, index], by_name, time)

        label = str(reference["phase"][frame])
        if label != previous_phase:
            phase.Set(label, time)
            previous_phase = label

        x, y = 0.55 * center[:2] + 0.45 * xyz[:, :2].mean(axis=0)
        if frame < camera_cut:
            set_camera(camera, tracking, (x + .34, y - 4.20, 2.37), (x, y, .81), (0, 0, 1), 50, time)
        else:
            angle = radians(yaw)
            dx = .28 * cos(angle) + 3.90 * sin(angle)
            dy = .28 * sin(angle) - 3.90 * cos(angle)
            set_camera(camera, tracking, (x + dx, y + dy, 5.55), (x, y, .65), (0, 0, 1), 50, time)
        set_camera(overhead, overhead_tracking, (x, y, 7.1), (x, y, 0), (0, 1, 0), 50, time)

    if not stage.GetRootLayer().Save():
        raise RuntimeError(f"Could not save {working}")
    del robots, stage
    working.replace(output)
    print(f"Saved {output} ({count} samples at {FPS} fps)", flush=True)


def verify_scene(output, reference_path, reference, count, playback_speed=1.0):
    import numpy as np
    from pxr import Usd, UsdGeom

    from g1_pose import axis_matrix

    stage = Usd.Stage.Open(str(output))
    if not stage or stage.GetStartTimeCode() != 0 or stage.GetEndTimeCode() != count - 1:
        raise ValueError(f"Unexpected USD time range in {output}")
    if stage.GetTimeCodesPerSecond() != FPS or stage.GetFramesPerSecond() != FPS:
        raise ValueError(f"Unexpected USD frame rate in {output}")
    if UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
        raise ValueError(f"Unexpected USD units or up axis in {output}")
    data = stage.GetRootLayer().customLayerData
    if data.get("referenceSHA256") != sha256(reference_path.read_bytes()).hexdigest():
        raise ValueError(f"{output} was baked from a different reference file")
    if data.get("referenceSecondsPerPlaybackSecond", 1.0) != playback_speed:
        raise ValueError(f"Unexpected playback speed in {output}")
    prims = {str(p.GetPath()) for p in stage.Traverse()}
    collision = "/World/ValidationGeometry"
    required = {CAMERA, OVERHEAD, "/World/Apartment/Walls", "/World/Package/Carton",
                f"{collision}/d01_lintel", f"{collision}/d02_lintel"}
    missing = sorted(required - prims)
    if missing:
        raise ValueError(f"{output} is missing expected prims: {', '.join(missing)}")
    if UsdGeom.Imageable(stage.GetPrimAtPath(collision)).ComputeVisibility() != UsdGeom.Tokens.invisible:
        raise ValueError("Expected the full-height verification geometry to be hidden for replay")
    for role in reference["role"]:
        if f"/World/G1_{role}/Asset/pelvis" not in prims:
            raise ValueError(f"{output} could not resolve the {role} G1 asset")

    for frame in (0, count // 2, count - 1):
        cache = UsdGeom.XformCache(Usd.TimeCode(frame))
        targets = [("/World/Package", reference["carton_xyz_m"][frame], reference["carton_yaw_deg"][frame])]
        targets.extend((f"/World/G1_{role}", xyz, yaw) for role, xyz, yaw in
                       zip(reference["role"], reference["root_xyz_m"][frame], reference["root_yaw_deg"][frame]))
        for path, xyz, yaw in targets:
            actual = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)))
            expected = axis_matrix(2, radians(float(yaw)))
            expected[:3, 3] = xyz
            if not np.allclose(actual, expected.T, atol=2e-7, rtol=0):
                raise ValueError(f"Baked {path} deviates from its reference at frame {frame}")
    print(f"Verified OpenUSD stage {output}", flush=True)


def render_isaac(app, scene, directory, frames, size, camera_cut):
    import carb.settings
    import omni.timeline
    import omni.usd
    from isaac_capture import Capture

    if not omni.usd.get_context().open_stage(str(scene)):
        raise RuntimeError(f"Isaac Sim could not open {scene}")
    app.reset_render_settings()
    timeline = omni.timeline.get_timeline_interface()
    timeline.pause()
    settings = carb.settings.get_settings()
    with Capture(CAMERA, *size, 1) as capture:
        for index, frame in enumerate(frames):
            timeline.set_current_time(frame / FPS)
            cut = frame == camera_cut
            if cut:
                settings.set("/rtx-transient/post/dlss/forceParamReset", True)
            capture.frame(directory / f"frame_{index:05d}.png", warmup=not index or cut)
            if index % (FPS * 10) == 0:
                print(f"Rendered frame {index + 1}/{len(frames)}", flush=True)


def render_blender(scene_path, directory, frames, size):
    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(filepath=str(scene_path), import_lights=False, import_materials=False,
                          import_guide=False, import_proxy=False, import_visible_only=True,
                          support_scene_instancing=False)
    scene = bpy.context.scene
    scene.camera = bpy.data.objects["Move"]

    materials = {}
    for obj in scene.objects:
        if obj.type != "MESH":
            continue
        ancestors = []
        node = obj
        while node:
            ancestors.append(node.name)
            node = node.parent
        region = "/".join(ancestors).lower()
        colors = obj.data.color_attributes.get("displayColor")
        if colors and len(colors.data):
            rgb = tuple(colors.data[0].color[:3])
        elif "g1_" in region and any(part in region for part in ("wrist", "hand", "pelvis", "ankle")):
            rgb = (.10, .135, .17)
        elif "g1_lead" in region:
            rgb = (.40, .54, .65)
        elif "g1_follow" in region:
            rgb = (.64, .61, .54)
        else:
            rgb = (.52, .56, .60)
        if rgb not in materials:
            material = bpy.data.materials.new(f"Display color {len(materials) + 1}")
            material.use_nodes = True
            shader = material.node_tree.nodes.get("Principled BSDF")
            shader.inputs["Base Color"].default_value = (*rgb, 1)
            shader.inputs["Roughness"].default_value = .62
            materials[rgb] = material
        obj.data.materials.clear()
        obj.data.materials.append(materials[rgb])
        if "walls/" in region or obj.name.startswith("Wall_"):
            for polygon in obj.data.polygons:
                polygon.use_smooth = False

    for name, direction, energy, angle_deg in (
        ("Key", (-.50, .38, -1), 2.0, 18), ("Fill", (.70, -.38, -1), .68, 24),
    ):
        light = bpy.data.lights.new(name, "SUN")
        light.energy = energy
        light.angle = radians(angle_deg)
        light.use_shadow = name == "Key"
        obj = bpy.data.objects.new(name, light)
        scene.collection.objects.link(obj)
        obj.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()

    scene.world = bpy.data.worlds.new("Environment")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs[0].default_value = (.21, .235, .265, 1)
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 4
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.compression = 5

    start = perf_counter()
    for index, frame in enumerate(frames):
        scene.frame_set(frame)
        scene.render.filepath = str(directory / f"frame_{index:05d}.png")
        bpy.ops.render.render(write_still=True)
        if index == 0 or (index + 1) % (FPS * 5) == 0 or index == len(frames) - 1:
            print(f"REPLAY Rendered frame {index + 1}/{len(frames)} in {perf_counter() - start:.1f}s", flush=True)


def run_blender(executable, scene, directory, frames, size):
    args = [str(executable), "--background", "--factory-startup", "--python-exit-code", "1",
            "--python", str(SCRIPT), "--", "--blender-frames", str(scene), str(directory),
            str(frames.start), str(frames.stop), *(str(dimension) for dimension in size)]
    tail = deque(maxlen=24)
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace") as process:
        for line in process.stdout:
            tail.append(line.rstrip())
            if line.startswith("REPLAY "):
                print(line.removeprefix("REPLAY ").rstrip(), flush=True)
        if process.wait():
            raise RuntimeError(f"Blender failed to render the USD\n" + "\n".join(tail))


def main(*, reference_path=REFERENCE, scene_path=SCENE, video_path=VIDEO, namespace="attempt03",
         size=SIZE, playback_speed=1.0, require_pass=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=reference_path)
    parser.add_argument("--scene", type=Path, default=scene_path)
    parser.add_argument("--video", type=Path, default=video_path)
    parser.add_argument("--playback-speed", type=float, default=playback_speed,
                        help="Reference seconds per playback second")
    parser.add_argument("--openusd-path", type=Path, help="Separate directory containing the usd-core wheel's packages")
    parser.add_argument("--blender", type=Path, help="Use this Blender executable for offline rendering")
    parser.add_argument("--excerpt", type=float, nargs=2, metavar=("START_S", "END_S"),
                        help="Render a playback interval (use a separate --video path)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build-only", action="store_true")
    mode.add_argument("--reuse-scene", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.openusd_path and not (args.blender or args.build_only or args.verify_only):
        parser.error("Use Isaac Sim's built-in OpenUSD for the Isaac Sim renderer")
    if args.excerpt and args.video.resolve() == video_path.resolve():
        parser.error("Specify a separate --video output for an excerpt")
    if not isfinite(args.playback_speed) or args.playback_speed <= 0:
        parser.error("The playback speed must be finite and positive")

    sys.path[:0] = [str(SCRIPT.parents[1] / folder) for folder in ("attempt_01", "attempt_02")]
    if args.openusd_path:
        sys.path.insert(0, str(args.openusd_path.resolve(strict=True)))
    from encode_move import _encode, verify_video

    scene, video = (path.resolve() for path in (args.scene, args.video))
    reference, count = load_reference(args.reference, args.playback_speed)
    if require_pass and not bool(reference["task_passed"]):
        parser.error("This replay requires an accepted reference")
    camera_cut = round(CAMERA_CUT * playback_speed / args.playback_speed)
    frames = range(count)
    if args.excerpt:
        start, end = args.excerpt
        if not 0 <= start < end <= count / FPS:
            parser.error("The excerpt must be within the reference timeline")
        frames = range(floor(start * FPS), min(count, ceil(end * FPS)))

    def build_and_check():
        if not args.reuse_scene:
            bake(scene, args.reference, reference, count, namespace=namespace,
                 playback_speed=args.playback_speed, camera_cut=camera_cut)
        verify_scene(scene, args.reference, reference, count, args.playback_speed)

    if args.verify_only:
        verify_scene(scene, args.reference, reference, count, args.playback_speed)
        verify_video(video, len(frames), preview=True, expected_size=size)
        print(f"Verified {video} ({len(frames)} decoded frames)", flush=True)
        return
    if args.build_only:
        build_and_check()
        return

    video.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".encode_move_", dir=video.parent) as temp:
        directory = Path(temp)
        if args.blender:
            build_and_check()
            run_blender(args.blender.resolve(strict=True), scene, directory, frames, size)
        else:
            from isaac_capture import running_sim

            with running_sim(*size) as app:
                build_and_check()
                render_isaac(app, scene, directory, frames, size, camera_cut)
        stream = _encode(directory, video, len(frames), preview=True)
    print(f"Verified {video} ({stream['nb_read_frames']} decoded frames, {stream['duration']} s)", flush=True)


if __name__ == "__main__":
    if "--blender-frames" in sys.argv:
        scene, directory, first, stop, width, height = sys.argv[sys.argv.index("--blender-frames") + 1:]
        render_blender(Path(scene), Path(directory), range(int(first), int(stop)), (int(width), int(height)))
    else:
        main()
