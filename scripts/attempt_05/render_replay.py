"""Render the seven measured, single-step G1 carry trials at real-time speed."""

import argparse
from collections import deque
from hashlib import sha256
import json
from math import ceil, radians
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[2]
RUNS = ROOT / "data/attempt_05/runs"
OUTPUT = ROOT / "render/attempt_05"
FPS = 24
SIZE = (1280, 720)
CAMERA = "/World/Move"
PHASES = {
    "settle": "就位", "approach": "接近提手", "close": "闭合握持", "lift": "抬升", "hold": "原地保持",
    "carry_step_stand": "持件站稳", "carry_step_transfer": "带载移重", "carry_step_unload": "卸载右足",
    "carry_step_swing": "右脚迈步", "carry_step_recenter": "恢复双脚支撑", "carry_step_standing": "带载停稳",
    "lower": "下降", "land": "落地", "open": "张手", "withdraw": "撤手", "released": "已释放",
}


def load_trial(directory):
    import numpy as np

    with np.load(directory / "trace.npz", allow_pickle=False) as archive:
        rows = {name: archive[name] for name in (
            "time_s", "phase", "joint_name", "joint_angle_rad", "base_xyz_m", "base_quaternion_xyzw",
            "box_xyz_m", "box_quaternion_xyzw", "wrist_xyz_m", "foot_xyz_m", "side",
        )}
    config = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    result = json.loads((directory / "verification.json").read_text(encoding="utf-8"))
    times = rows["time_s"]
    if len(times) != config["samples"] or len(times) != result["samples"] or not np.all(np.diff(times) > 0):
        raise ValueError(f"Inconsistent observation clock in {directory}")
    if len(set(rows["joint_name"])) != 43 or rows["joint_angle_rad"].shape != (len(times), 43):
        raise ValueError(f"Expected 43 named observed joints in {directory}")
    if tuple(rows["side"]) != ("left", "right") or set(rows["phase"]) - PHASES.keys():
        raise ValueError(f"Unexpected feedback sides or phases in {directory}")
    if not all(np.isfinite(value).all() for value in rows.values() if value.dtype.kind == "f"):
        raise ValueError(f"Nonfinite measured pose in {directory}")
    # Use the closest measured sample at each video time and always retain the terminal pose.
    video_times = np.arange(ceil(round(float(times[-1]) * FPS, 9)) + 1) / FPS
    right = np.searchsorted(times, video_times).clip(0, len(times) - 1)
    left = np.maximum(right - 1, 0)
    indices = np.where(abs(times[right] - video_times) < abs(times[left] - video_times), right, left)
    if indices[0] != 0 or indices[-1] != len(times) - 1 or not np.all(np.diff(indices) > 0):
        raise ValueError(f"Video sampling does not preserve the recorded time range in {directory}")
    return rows, config, result, indices


def bake(path, rows, config, indices):
    import numpy as np
    from pxr import Gf, Usd, UsdGeom
    from scipy.spatial.transform import Rotation

    from g1_pose import G1Pose, to_usd
    from isaac_capture import g1_asset, set_camera
    from move_scene import cube
    from replay import apply_robot_pose

    stage = Usd.Stage.CreateNew(str(path))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    stage.SetTimeCodesPerSecond(FPS)
    stage.SetFramesPerSecond(FPS)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(indices) - 1)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    robot = G1Pose(stage, g1_asset(), "/World/G1_Replay")
    for prim in Usd.PrimRange(stage.GetPrimAtPath(robot.asset_path)):
        if prim.GetName() == "collisions":
            UsdGeom.Imageable(prim).MakeInvisible()
    payload = UsdGeom.Xform.Define(stage, "/World/Payload")
    payload_motion = payload.MakeMatrixXform()
    for part in config["shape_parts"]:
        name = part["name"]
        if name.endswith("_bar"):
            color = (.92, .48, .08)
        elif name == "box_face":
            color = (.07, .30, .39)
        elif name == "base":
            color = (.09, .16, .21)
        else:
            color = (.15, .27, .31)
        cube(stage, f"/World/Payload/{name}", part["size_xyz_m"], part["center_xyz_m"], color)
    cube(stage, "/World/Studio/Floor", (60, 60, .10), (0, 0, -.05), (.115, .145, .18))
    for line in range(-12, 13):
        color = (.145, .177, .21) if line % 2 == 0 else (.128, .157, .192)
        offset = line * .25
        cube(stage, f"/World/Studio/Grid/X_{line + 12:02}", (.0025, 6, .0004), (offset, 0, .0002), color)
        cube(stage, f"/World/Studio/Grid/Y_{line + 12:02}", (6, .0025, .0004), (0, offset, .0002), color)
    camera = UsdGeom.Camera.Define(stage, CAMERA)
    set_camera(camera, camera.AddTransformOp(), (-.47, -3.03, 1.66), (.27, 0, .68), (0, 0, 1), 46,
               Usd.TimeCode.Default())
    names = rows["joint_name"].tolist()
    robot_rotations = Rotation.from_quat(rows["base_quaternion_xyzw"][indices]).as_matrix()
    box_rotations = Rotation.from_quat(rows["box_quaternion_xyzw"][indices]).as_matrix()
    for frame, index in enumerate(indices):
        stamp = Usd.TimeCode(frame)
        apply_robot_pose(robot, rows["base_xyz_m"][index], 0, dict(zip(names, rows["joint_angle_rad"][index])), stamp)
        root_pose = np.eye(4)
        root_pose[:3, :3], root_pose[:3, 3] = robot_rotations[frame], rows["base_xyz_m"][index]
        robot.root_motion.Set(to_usd(root_pose), stamp)
        box_pose = np.eye(4)
        box_pose[:3, :3], box_pose[:3, 3] = box_rotations[frame], rows["box_xyz_m"][index]
        payload_motion.Set(to_usd(box_pose), stamp)

    if not stage.GetRootLayer().Save():
        raise RuntimeError(f"Could not save {path}")


def verify_scene(path, rows, indices):
    import numpy as np
    from pxr import Usd, UsdGeom
    from scipy.spatial.transform import Rotation

    stage = Usd.Stage.Open(str(path))
    robot = "/World/G1_Replay"
    if stage.GetEndTimeCode() != len(indices) - 1 or stage.GetTimeCodesPerSecond() != FPS:
        raise ValueError(f"Unexpected replay time range in {path}")
    published = {
        "root": stage.GetPrimAtPath(robot),
        "fixture": stage.GetPrimAtPath("/World/Payload"),
        "wrist": [stage.GetPrimAtPath(f"{robot}/Asset/{side}_wrist_yaw_link") for side in rows["side"]],
        "foot": [stage.GetPrimAtPath(f"{robot}/Asset/{side}_ankle_roll_link") for side in rows["side"]],
    }
    rotation_keys = {"root": ("base_xyz_m", "base_quaternion_xyzw"), "fixture": ("box_xyz_m", "box_quaternion_xyzw")}
    max_marker_error = 0.0
    for frame, index in enumerate(indices):
        cache = UsdGeom.XformCache(Usd.TimeCode(frame))
        for name, (position, orientation) in rotation_keys.items():
            actual = np.asarray(cache.GetLocalToWorldTransform(published[name])).T
            np.testing.assert_allclose(actual[:3, 3], rows[position][index], rtol=0, atol=1e-9)
            expected_rotation = Rotation.from_quat(rows[orientation][index]).as_matrix()
            np.testing.assert_allclose(actual[:3, :3], expected_rotation, rtol=0, atol=1e-9)
        for marker in ("wrist", "foot"):
            actual = np.array([cache.GetLocalToWorldTransform(prim).ExtractTranslation() for prim in published[marker]])
            error = np.linalg.norm(actual - rows[f"{marker}_xyz_m"][index], axis=1).max()
            max_marker_error = max(max_marker_error, float(error))
    if max_marker_error > 5e-6:
        raise ValueError(f"Feedback marker error {max_marker_error:.7f} m exceeds tolerance in {path}")
    return max_marker_error


def render_blender(stage_path, directory, first, stop, size=SIZE):
    import bpy
    from mathutils import Vector

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(filepath=str(stage_path), import_lights=False, import_materials=False,
                          import_guide=False, import_proxy=False, import_visible_only=True,
                          support_scene_instancing=False)
    scene = bpy.context.scene
    scene.camera = bpy.data.objects["Move"]
    materials = {}
    for obj in scene.objects:
        if obj.type != "MESH":
            continue
        ancestors = []
        parent = obj.parent
        while parent is not None:
            ancestors.append(parent.name.lower())
            parent = parent.parent
        colors = obj.data.color_attributes.get("displayColor")
        if any(name.startswith("g1_replay") for name in ancestors):
            details = " / ".join([obj.name.lower(), *ancestors])
            if any(part in details for part in ("hand_", "wrist_", "ankle_", "elbow_link")):
                rgb = (.085, .13, .17)
            else:
                rgb = (.57, .64, .70)
        elif colors and len(colors.data):
            rgb = tuple(colors.data[0].color[:3])
        else:
            rgb = (.35, .42, .47)
        if rgb not in materials:
            material = bpy.data.materials.new(f"Replay material {len(materials) + 1}")
            material.use_nodes = True
            shader = material.node_tree.nodes.get("Principled BSDF")
            shader.inputs["Base Color"].default_value = (*rgb, 1)
            shader.inputs["Roughness"].default_value = .58
            materials[rgb] = material
        obj.data.materials.clear()
        obj.data.materials.append(materials[rgb])

    for name, direction, energy, angle, color in (
        ("Key", (.48, .63, -1), 2.30, 18, (1, .91, .81)),
        ("Fill", (-.56, -.24, -1), .80, 30, (.75, .87, 1)),
    ):
        light = bpy.data.lights.new(name, "SUN")
        light.energy, light.angle, light.color = energy, radians(angle), color
        light.use_shadow = name == "Key"
        obj = bpy.data.objects.new(name, light)
        scene.collection.objects.link(obj)
        obj.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs[0].default_value = (.19, .23, .29, 1)
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 8
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 8
    scene.render.filepath = str(directory / "frame_#####")
    scene.frame_start, scene.frame_end = first, stop - 1

    def progress(scene, _depsgraph=None):
        count = scene.frame_current - first + 1
        if count == 1 or count % (FPS * 5) == 0 or count == stop - first:
            print(f"REPLAY Rendered {count}/{stop - first} frames", flush=True)

    bpy.app.handlers.render_write.append(progress)
    bpy.ops.render.render(animation=True)


def run_blender(executable, stage, directory, frames):
    cmd = [str(executable), "--background", "--factory-startup", "--python-exit-code", "1",
           "--python", str(SCRIPT), "--", "--blender-frames", str(stage), str(directory),
           str(frames.start), str(frames.stop)]
    tail = deque(maxlen=22)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace") as process:
        for line in process.stdout:
            tail.append(line.rstrip())
            if line.startswith("REPLAY "):
                print(line.removeprefix("REPLAY ").rstrip(), flush=True)
        if process.wait():
            raise RuntimeError("Blender failed to render the scene\n" + "\n".join(tail))


def ass_time(seconds):
    ticks = max(0, round(seconds * 100))
    minutes, ticks = divmod(ticks, 6000)
    seconds, sub = divmod(ticks, 100)
    return f"{minutes // 60}:{minutes % 60:02}:{seconds:02}.{sub:02}"


def write_overlay(path, version, rows, config, result, indices, terminal):
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Title,Microsoft YaHei,30,&H00F9FCFF,&H00FFFFFF,&H28211A14,&H00171613,-1,0,0,0,100,100,1,0,3,9,0,7,29,29,23,1
Style: Phase,Microsoft YaHei,22,&H00F9FCFF,&H00FFFFFF,&H28211A14,&H00171613,0,0,0,0,100,100,0,0,3,8,0,1,29,29,28,1
Style: Meta,Microsoft YaHei,20,&H00F9FCFF,&H00FFFFFF,&H28211A14,&H00171613,0,0,0,0,100,100,0,0,3,8,0,9,29,29,28,1
Style: Result,Microsoft YaHei,20,&H00BAEED9,&H00FFFFFF,&H28211A14,&H00171613,-1,0,0,0,100,100,0,0,3,8,0,3,29,29,28,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]

    def event(style, start, end, label):
        lines.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},{style},,0,0,0,,{label}\n")

    length = len(indices) / FPS
    event("Title", 0, length, f"带载一步 / 第 {version:02} 版")
    weight = config["mass_kg"]
    rate = round(1 / config["time_step_s"])
    event("Meta", 0, length, f"PhysX 实测回放  ·  {weight:g} kg  ·  {rate} Hz")
    outcome = "验收通过" if result["passed"] else "未通过 · 跌倒终止" if config["termination_reason"] == "fell" else "未通过 · 回合结束"
    color = "" if result["passed"] else r"{\c&H8FDBFF&}"
    event("Result", 0, length, color + outcome)
    for frame, index in enumerate(indices):
        label = PHASES[rows["phase"][index]]
        if terminal and frame == len(indices) - 1:
            label = "实测终止" if config["termination_reason"] == "fell" else "实测结束"
        event("Phase", (frame - .5) / FPS, (frame + .5) / FPS, f"{rows['time_s'][index]:06.2f} s  /  {label}")
    path.write_text("".join(lines), encoding="utf-8")


def render_version(version, output, blender, excerpt):
    from encode_move import verify_video

    directory = RUNS / f"loaded_step_v{version}"
    rows, config, result, indices = load_trial(directory)
    first, stop = 0, len(indices)
    if excerpt:
        start, end = excerpt
        if not 0 <= start < end <= len(indices) / FPS:
            raise ValueError(f"Excerpt lies outside the measured V{version} replay")
        first, stop = int(start * FPS), min(stop, ceil(end * FPS))
    video = output / f"{directory.name}{'_preview' if excerpt else ''}.mp4"
    print(f"V{version}: {len(indices)} source frames, render frames {first}–{stop - 1}", flush=True)
    with TemporaryDirectory(prefix=".encode_move_", dir=output) as temp:
        temp = Path(temp)
        stage = temp / "measured.usdc"
        bake(stage, rows, config, indices)
        marker_error = verify_scene(stage, rows, indices)
        run_blender(blender, stage, temp, range(first, stop))
        write_overlay(temp / "display.ass", version, rows, config, result, indices[first:stop], stop == len(indices))
        temporary_video = temp / "encoded.mp4"
        subprocess.run([
            "ffmpeg", "-v", "error", "-nostdin", "-xerror", "-framerate", str(FPS), "-start_number", str(first),
            "-i", "frame_%05d.png", "-vf", "ass=display.ass", "-frames:v", str(stop - first),
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(temporary_video),
        ], cwd=temp, check=True)
        stream = verify_video(temporary_video, stop - first, expected_size=SIZE)
        temporary_video.replace(video)
    print(f"Verified {video.name}: {stream['nb_read_frames']} frames, {stream['duration']} s", flush=True)
    return dict(version=version, video=video.name, observed_samples=config["samples"],
                first_observation_time_s=float(rows["time_s"][indices[first]]),
                last_observation_time_s=float(rows["time_s"][indices[stop - 1]]),
                termination=config["termination_reason"], passed=result["passed"], video_stream=stream,
                source_trace_sha256=sha256((directory / "trace.npz").read_bytes()).hexdigest(),
                max_usd_wrist_or_ankle_marker_error_m=marker_error,
                video_sha256=sha256(video.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--openusd-path", type=Path, help="Path to the standalone usd-core packages")
    parser.add_argument("--versions", nargs="+", type=int, choices=range(1, 8), default=list(range(1, 8)))
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--excerpt", type=float, nargs=2, metavar=("START_S", "END_S"))
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.openusd_path:
        sys.path.insert(0, str(args.openusd_path.resolve(strict=True)))
    sys.path.extend(str(SCRIPT.parents[1] / f"attempt_0{attempt}") for attempt in (1, 3))
    blender = args.blender.resolve(strict=True)
    manifest = output / "validation.json"
    records = {}
    if not args.excerpt:
        previous = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
        records = {record["version"]: record for record in previous.get("runs", [])}
    for version in dict.fromkeys(args.versions):
        record = render_version(version, output, blender, args.excerpt)
        if not args.excerpt:
            records[version] = record
            manifest.write_text(json.dumps({"fps": FPS, "size": SIZE, "runs": [records[v] for v in sorted(records)]},
                                           indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if "--blender-frames" in sys.argv:
        scene, directory, first, stop = sys.argv[sys.argv.index("--blender-frames") + 1:]
        render_blender(Path(scene), Path(directory), int(first), int(stop))
    else:
        main()
