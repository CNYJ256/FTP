"""Render synchronized comparisons from measured Experiment 06 PhysX trajectories."""

import argparse
from collections import deque
from dataclasses import dataclass, replace
from hashlib import file_digest
import json
from math import ceil
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[2]
RUNS = ROOT / "data/attempt_06/runs"
OUTPUT = ROOT / "render/attempt_06"
SIZE = (1280, 720)
PANEL = (640, 720)
FPS = 24
CAMERA = "/World/Move"
SIDES = ("left", "right")
ROBOT = "/World/G1_Replay"
SCRIPTS = SCRIPT.parent.parent
sys.path.extend(str(SCRIPTS / name) for name in ("attempt_01", "attempt_03", "attempt_05"))
from render_replay import PHASES, ass_time


@dataclass(frozen=True)
class Comparison:
    title: str
    cases: tuple[str, str]
    labels: tuple[str, str]
    metric: str
    camera: tuple
    speed: int = 1
    secondary_camera: tuple | None = None


SCREEN = "screen_200hz"
WBC600 = "wbc_carry_screen_600hz"
SUITE = "wbc_suite_200hz"
TURNS = "wbc_suite_grid_200hz"
COMPARISONS = {
    "short_forward": Comparison(
        "0.30 m 短前行 · 持件臂姿 · 无试件",
        (f"{SCREEN}/wbc_carry_forward", f"{SCREEN}/unitree_carry_forward"),
        ("NVIDIA WBC · 200 Hz", "宇树 G1 · 200 Hz"), "forward", ((1.12, -4.4, 1.85), (1.12, 0, .73), 43)),
    "long_forward": Comparison(
        "5 m 前行 · 轨迹跟踪 · 无试件",
        (f"{SUITE}/wbc_natural_forward", f"{SUITE}/wbc_carry_forward"),
        ("WBC 自然臂姿 · 200 Hz", "WBC 持件臂姿 · 200 Hz"),
        "forward", ((2.45, -4.7, 4.6), (2.45, -.25, .48), 55), speed=2),
    "turns": Comparison(
        "原地转 90° · 持件臂姿 · 相同初态扰动",
        (f"{TURNS}/wbc_carry_turn_left/heading_-2_shoulder_-2",
         f"{TURNS}/wbc_carry_turn_right/heading_-2_shoulder_-2"),
        ("WBC 左转 · 200 Hz", "WBC 右转 · 200 Hz"), "turn", ((-.34, -2.80, 1.85), (0, 0, .72), 39)),
    "standing_clock": Comparison(
        "30 s 零速站立 · 持件臂姿 · 无试件",
        (f"{SCREEN}/wbc_carry_stand", f"{WBC600}/wbc_carry_stand"),
        ("WBC · 200 Hz", "WBC · 600 Hz"), "stand", ((-.25, -2.90, 1.73), (0, 0, .69), 40), speed=2),
    "loaded_lift_clock": Comparison(
        "0.5 kg 原地抬放 · 120 Hz 腕指控制",
        ("baseline_static_120hz", "baseline_static_600hz"),
        ("原地基线 · 120 Hz 物理", "原地基线 · 600 Hz 物理"),
        "loaded", ((-.44, -2.77, 1.70), (.22, 0, .72), 40)),
    "loaded_step_clock": Comparison(
        "0.5 kg 带载一步 · V7 · 120 Hz 腕指控制",
        ("baseline_v7_120hz", "baseline_v7_600hz"),
        ("V7 · 120 Hz 物理", "V7 · 600 Hz 物理"),
        "loaded", ((-.42, -2.87, 1.76), (.22, .05, .73), 41)),
}
BASELINE_COMPARISONS = tuple(COMPARISONS)
COMPARISONS.update({
    "navigation_feedback": Comparison(
        "前进 5 m · 持件臂姿 · 开环与闭环",
        (f"{SUITE}/wbc_carry_forward", "../navigation/tuning_suite/wbc_carry_forward"),
        ("预设速度与时长", "实时位置与航向反馈"), "forward", ((2.45, -4.7, 4.6), (2.45, -.25, .48), 55), speed=3),
    "physical_clock_stand": Comparison(
        "30 s 持件臂姿站立 · 物理时钟对照",
        ("../clock_sweep/A/wbc_carry_stand", "../clock_sweep/B/wbc_carry_stand"),
        ("A · 600 Hz 物理", "B · 200 Hz 物理"), "stand", ((-.25, -2.90, 1.73), (0, 0, .69), 40), speed=2),
    "physical_clock_lift": Comparison(
        "0.5 kg 原地抬放 · 配对时钟对照",
        ("../clock_sweep/A/lift", "../clock_sweep/B/lift"),
        ("A · 600 / 120 Hz", "B · 200 / 100 Hz"), "loaded", ((-.44, -2.77, 1.70), (.22, 0, .72), 40)),
    "upper_feedback": Comparison(
        "0.5 kg 原地抬放 · 固定持件姿态与双腕反馈",
        ("../upper_body/withdrawal_r04/fixed", "../upper_body/withdrawal_r04/dynamic"),
        ("固定持件姿态", "双腕 IK 和承托反馈"), "loaded", ((-.44, -2.77, 1.70), (.22, 0, .72), 40)),
    "loaded_handover": Comparison(
        "0.5 kg · 直接与渐变接管 · 相同持件目标",
        ("../handover/paired_r03/e2_direct", "../handover/paired_r03/e3_balance_3s"),
        ("直接接管", "0.30 s 渐变接管"), "loaded",
        ((-.44, -2.77, 1.70), (.22, 0, .72), 40), speed=2),
    "loaded_step_vs_wbc": Comparison(
        "0.5 kg 试件 · 带载单步与 WBC 连续换脚",
        ("baseline_v7_120hz", "../handover/fast_r02/nominal_1m"),
        ("实验五 V7 · 带载单步", "实验六 WBC · 连续步态"), "loaded",
        ((.18, -3.25, 1.80), (.60, 0, .68), 43), speed=2),
    "loaded_transport_full": Comparison(
        "0.5 kg · 1 m 自主搬运实测全程",
        ("../handover/fast_r02/nominal_1m", "../handover/fast_r02/nominal_1m"),
        ("侧面 · 观察行走和停稳", "斜前方 · 观察抓放和碰撞"), "loaded",
        ((.18, -3.25, 1.80), (.60, 0, .68), 43), speed=2,
        secondary_camera=((2.62, -2.30, 1.58), (.63, -.01, .68), 46)),
})
FOLLOW_UP_PHASES = {"handover": "接管", "balance": "步态平衡", "walk": "带载行走", "stop": "停稳",
                    "place_settle": "持件消摆", "complete": "完成"}
FAILURE_LABELS = {
    "hold_height_and_ground_separation": "保持高度或时长", "hold_height": "保持高度", "hold_pitch": "保持俯仰",
    "no_fall": "跌倒", "fell": "跌倒", "no_unexpected_box_contact": "箱体意外碰撞",
    "no_unexpected_robot_ground_contact": "机器人触地", "hand_slip": "手沿杆滑移", "endpoint_error": "终点误差",
    "lateral_error": "横向偏差", "cross_track": "横向偏差", "yaw_error": "偏航误差",
    "stop_support": "停止支撑", "stop_speed": "停止速度",
    "hand_bar_slip_m": "手沿杆滑移", "unexpected_box_contact": "箱体意外接触", "robot_fell": "跌倒",
    "hold_peak_abs_pitch_deg": "保持俯仰", "increased_standing_shoulder_overlap": "肩部重叠增大",
}


def trial_path(case):
    return (RUNS / case).resolve()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_trial(case):
    import numpy as np

    path = trial_path(case)
    config = read_json(path / "run.json")
    legacy_path = path / "verification.json"
    acceptance_path = path / "acceptance.json"
    if (path / "acceptance_loaded.json").is_file():
        acceptance_path = path / "acceptance_loaded.json"
    verdict = read_json(legacy_path if legacy_path.exists() else acceptance_path)
    if acceptance_path.exists():
        verdict["tiers"] = read_json(acceptance_path)
    verdict.setdefault("samples", config["samples"])
    if "passed" not in verdict:
        verdict["passed"] = verdict["safety_passed"] and verdict["task_passed"]
    with np.load(path / "trace.npz", allow_pickle=False) as trace:
        fields = ["time_s"]
        if "joint_angle_rad" in trace:
            names = trace["joint_name"].tolist()
            if config.get("shape_parts"):
                fields += ["phase", "box_xyz_m", "box_quaternion_xyzw", "box_bottom_height_m", "wrist_xyz_m"]
                if "blend" in trace:
                    fields.append("blend")
            mapping = dict(qpos_rad="joint_angle_rad", root_pos_m="base_xyz_m",
                           root_quat_xyzw="base_quaternion_xyzw", foot_pos_m="foot_xyz_m")
        else:
            names = config["joint_names"]
            fields += ["root_lin_vel_mps", "foot_normal_n"]
            if "wrist_pos_torso_m" in trace:
                fields.append("wrist_pos_torso_m")
            mapping = {key: key for key in ("qpos_rad", "root_pos_m", "root_quat_xyzw", "foot_pos_m")}
        rows = {key: trace[key] for key in fields}
        rows.update({key: trace[source] for key, source in mapping.items()})
    if len(set(names)) != 43 or rows["qpos_rad"].shape != (config["samples"], 43):
        raise ValueError(f"Expected 43 observed joints in {path}")
    time = rows["time_s"]
    if len(time) != config["samples"] or len(time) != verdict["samples"] or np.any(np.diff(time) <= 0):
        raise ValueError(f"Inconsistent feedback timestamps in {path}")
    if any(not np.isfinite(values).all() for values in rows.values() if values.dtype.kind == "f"):
        raise ValueError(f"Nonfinite feedback in {path}")
    return rows, names, config, verdict


def nearest_observation(time, replay_time):
    import numpy as np

    right = np.searchsorted(time, replay_time).clip(0, len(time) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(abs(time[right] - replay_time) < abs(time[left] - replay_time), right, left)


def add_studio(stage, comparison, rows, config, verdict):
    from move_scene import cube

    cube(stage, "/World/Studio/Floor", (36, 18, .10), (0, 0, -.05), (.115, .145, .18))
    for line in range(-20, 21):
        offset = line * .5
        color = (.147, .177, .21) if line % 2 == 0 else (.132, .160, .195)
        cube(stage, f"/World/Studio/Grid/X_{line + 20:02}", (.003, 12, .0004), (offset, 0, .0002), color)
        if abs(offset) <= 6:
            cube(stage, f"/World/Studio/Grid/Y_{line + 20:02}", (21, .003, .0004), (0, offset, .0002), color)
    if comparison.metric != "forward":
        return
    x, y, _ = map(float, rows["root_pos_m"][verdict["metrics"]["movement_reference"]["step"]])
    distance = config["distance_m"]
    for mark, at_x in (("Start", x), ("Goal", x + distance)):
        cube(stage, f"/World/Studio/Course/{mark}", (.013, .30, .0005),
             (at_x, y, .0005), (.27, .56, .58))
    cube(stage, "/World/Studio/Course/Center", (distance, .007, .0005),
         (x + distance / 2, y, .0005), (.26, .50, .52))


def bake(path, comparison, rows, names, config, verdict, indices):
    import numpy as np
    from pxr import Usd, UsdGeom
    from scipy.ndimage import uniform_filter1d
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
    robot = G1Pose(stage, g1_asset(), ROBOT)
    for prim in Usd.PrimRange(stage.GetPrimAtPath(robot.asset_path)):
        if prim.GetName() == "collisions":
            UsdGeom.Imageable(prim).MakeInvisible()
    add_studio(stage, comparison, rows, config, verdict)
    payload_motion = None
    if "box_xyz_m" in rows:
        payload_motion = UsdGeom.Xform.Define(stage, "/World/Payload").MakeMatrixXform()
        for part in config["shape_parts"]:
            name = part["name"]
            color = (.92, .48, .08) if name.endswith("_bar") else (.09, .31, .41)
            cube(stage, f"/World/Payload/{name}", part["size_xyz_m"], part["center_xyz_m"], color)

    camera = UsdGeom.Camera.Define(stage, CAMERA)
    camera_motion = camera.AddTransformOp()
    eye, target, fov = comparison.camera
    aspect = PANEL[0] / PANEL[1]
    set_camera(camera, camera_motion, eye, target, (0, 0, 1), fov, Usd.TimeCode.Default(), aspect=aspect)
    if comparison.metric == "stand":
        # Keep both standing trials visible even when the 600 Hz robot drifts across the floor.
        center = uniform_filter1d(rows["root_pos_m"][:, :2].astype(float),
                                  size=round(.5 / config["time_step_s"]), axis=0, mode="nearest")
        for frame, index in enumerate(indices):
            offset = np.r_[center[index], 0]
            set_camera(camera, camera_motion, (np.asarray(eye) + offset).tolist(),
                       (np.asarray(target) + offset).tolist(), (0, 0, 1),
                       fov, Usd.TimeCode(frame), aspect=aspect)

    rotation = Rotation.from_quat(rows["root_quat_xyzw"][indices]).as_matrix()
    if payload_motion:
        box_rotation = Rotation.from_quat(rows["box_quaternion_xyzw"][indices]).as_matrix()
    pose = np.eye(4)
    for frame, index in enumerate(indices):
        stamp = Usd.TimeCode(frame)
        apply_robot_pose(robot, rows["root_pos_m"][index], 0, dict(zip(names, rows["qpos_rad"][index])), stamp)
        pose[:3, :3], pose[:3, 3] = rotation[frame], rows["root_pos_m"][index]
        robot.root_motion.Set(to_usd(pose), stamp)
        if payload_motion:
            pose[:3, :3], pose[:3, 3] = box_rotation[frame], rows["box_xyz_m"][index]
            payload_motion.Set(to_usd(pose), stamp)
    if not stage.GetRootLayer().Save():
        raise RuntimeError(f"Could not save {path}")


def verify_scene(path, rows, indices):
    import numpy as np
    from pxr import Usd, UsdGeom
    from scipy.spatial.transform import Rotation

    stage = Usd.Stage.Open(str(path))
    if stage.GetEndTimeCode() != len(indices) - 1 or stage.GetTimeCodesPerSecond() != FPS:
        raise ValueError(f"Unexpected replay clock in {path}")
    root = stage.GetPrimAtPath(ROBOT)
    asset = f"{ROBOT}/Asset"
    torso = stage.GetPrimAtPath(f"{asset}/torso_link")
    feet = [stage.GetPrimAtPath(f"{asset}/{side}_ankle_roll_link") for side in SIDES]
    wrists = [stage.GetPrimAtPath(f"{asset}/{side}_wrist_yaw_link") for side in SIDES]
    rigid = [(root, "root_pos_m", "root_quat_xyzw")]
    if "box_xyz_m" in rows:
        rigid.append((stage.GetPrimAtPath("/World/Payload"), "box_xyz_m", "box_quaternion_xyzw"))
    rotations = {key: Rotation.from_quat(rows[key][indices]).as_matrix() for _, _, key in rigid}
    max_marker_error = 0.0
    for frame, index in enumerate(indices):
        cache = UsdGeom.XformCache(Usd.TimeCode(frame))
        for prim, xyz, quat in rigid:
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim)).T
            np.testing.assert_allclose(matrix[:3, 3], rows[xyz][index], atol=1e-9, rtol=0)
            np.testing.assert_allclose(matrix[:3, :3], rotations[quat][frame], atol=1e-9, rtol=0)
        markers = {"foot_pos_m": np.array([cache.GetLocalToWorldTransform(foot).ExtractTranslation() for foot in feet])}
        if "wrist_xyz_m" in rows or "wrist_pos_torso_m" in rows:
            wrist_points = [cache.GetLocalToWorldTransform(wrist).ExtractTranslation() for wrist in wrists]
            if "wrist_xyz_m" in rows:
                markers["wrist_xyz_m"] = np.array(wrist_points)
            else:
                inverse_torso = cache.GetLocalToWorldTransform(torso).GetInverse()
                markers["wrist_pos_torso_m"] = np.array([inverse_torso.Transform(point) for point in wrist_points])
        for key, points in markers.items():
            max_marker_error = max(max_marker_error, float(np.linalg.norm(points - rows[key][index], axis=1).max()))
    if max_marker_error > 5e-6:
        raise ValueError(f"Visual replay marker error {max_marker_error:g} m exceeds 5 µm")
    return max_marker_error


def draw_panel(blender, path, directory, count):
    command = [str(blender), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(SCRIPT),
               "--", "--blender-panel", str(path), str(directory), str(count)]
    tail = deque(maxlen=28)
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8",
                          errors="replace") as process:
        for line in process.stdout:
            tail.append(line.rstrip())
            if line.startswith("REPLAY "):
                print(line.removeprefix("REPLAY ").rstrip(), flush=True)
        if process.wait():
            raise RuntimeError("Blender render failed\n" + "\n".join(tail))


def hud_metric(comparison, rows, verdict):
    import numpy as np
    from scipy.spatial.transform import Rotation

    if comparison.metric == "loaded":
        phases = {**PHASES, **FOLLOW_UP_PHASES}
        distance = rows["box_xyz_m"][:, 0] - rows["box_xyz_m"][0, 0]
        text = []
        for i, (phase, height, x) in enumerate(zip(rows["phase"], rows["box_bottom_height_m"], distance)):
            motion = f"WBC {100 * rows['blend'][i]:.0f}%" if "blend" in rows and phase == "handover" else f"{x:.2f} m"
            text.append(f"{phases.get(phase, phase)}  /  箱底 {height * 1000:.1f} mm  /  {motion}")
        return text
    if comparison.metric == "stand":
        speed = np.linalg.norm(rows["root_lin_vel_mps"], axis=1)
        x = rows["root_pos_m"][:, 0]
        return [f"前后位移 {distance - x[0]:+.2f} m   /   速度 {value:.2f} m/s" for distance, value in zip(x, speed)]
    origin = verdict["metrics"]["movement_reference"]["step"]
    if comparison.metric == "turn":
        yaw = np.unwrap(Rotation.from_quat(rows["root_quat_xyzw"]).as_euler("xyz")[:, 2])
        return [f"偏航 {value:+.1f}°" for value in np.rad2deg(yaw - yaw[origin])]
    displacement = rows["root_pos_m"] - rows["root_pos_m"][origin]
    return [f"前向 {x:+.2f} m   /   横偏 {abs(y):.2f} m" for x, y in displacement[:, :2]]


def write_overlay(path, comparison, replay_time, panels):
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Title,Microsoft YaHei,31,&H00FFFFFF,&H00FFFFFF,&H181B1B16,&H941C201C,-1,0,0,0,100,100,0,0,3,8,0,8,0,0,0,1
Style: Panel,Microsoft YaHei,23,&H00FAFCFF,&H00FFFFFF,&H5023231A,&H802C231B,-1,0,0,0,100,100,0,0,3,6,0,8,0,0,0,1
Style: Detail,Microsoft YaHei,22,&H00FAFCFF,&H00FFFFFF,&H4027231B,&H802C231B,0,0,0,0,100,100,0,0,3,6,0,2,0,0,0,1
Style: Time,Microsoft YaHei,18,&H00EEF4F8,&H00FFFFFF,&H5A211B14,&H841C201C,0,0,0,0,100,100,0,0,3,5,0,8,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]

    def event(style, start, end, x, y, label):
        lines.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},{style},,0,0,0,,{{\\pos({x},{y})}}{label}\n")

    length = len(replay_time) / FPS
    event("Title", 0, length, 640, 22, comparison.title)
    for x, label, (rows, config, result, indices) in zip((320, 960), comparison.labels, panels):
        event("Panel", 0, length, x, 103, label)
        first = result.get("first_failure")
        tiers = result.get("tiers")
        if tiers:
            tier_label = "  ·  ".join(f"{label} {'✓' if tiers[key] else '×'}" for key, label in (
                ("safety_passed", "安全"), ("task_passed", "任务"), ("precision_passed", "精度")))
            event("Detail", 0, length, x, 603, tier_label)
        if result["passed"] and not first:
            precision = (tiers or {}).get("precision_failures") or []
            if precision:
                check = precision[0]["metric"]
                outcome = f"{{\\c&HABECCC&}}基础任务通过   /   精度 {FAILURE_LABELS.get(check, check)}超限"
            else:
                outcome = "{\\c&HABECCC&}本回合通过"
        elif config["termination_reason"] == "fell":
            outcome = f"{{\\c&HADD9FF&}}未通过   /   {rows['time_s'][-1]:.2f} s 跌倒"
        elif first:
            check = first.get("check", first.get("metric", first.get("reason", "")))
            label = FAILURE_LABELS.get(check, check or "判定失败")
            outcome = f"{{\\c&HADD9FF&}}{first.get('time_s', rows['time_s'][-1]):.2f} s  {label}"
        else:
            outcome = f"{{\\c&HADD9FF&}}未通过   /   {config['termination_reason']}"
        event("Detail", 0, length, x, 638, outcome)
        metrics = hud_metric(comparison, rows, result)
        for frame, (requested, index) in enumerate(zip(replay_time, indices)):
            detail = metrics[index]
            if requested > rows["time_s"][-1] + comparison.speed / FPS:
                detail = "实测已结束   /   保留末帧"
            event("Detail", frame / FPS, (frame + 1) / FPS, x, 681, detail)
    for frame, time in enumerate(replay_time):
        event("Time", frame / FPS, (frame + 1) / FPS, 640, 70,
              f"PhysX 实测回放   /   {time:05.2f} s   /   {comparison.speed}×")
    path.write_text("".join(lines), encoding="utf-8")


def render_comparison(name, comparison, output, blender, excerpt):
    import numpy as np
    from encode_move import verify_video

    trials = [load_trial(case) for case in comparison.cases]
    end = max(rows["time_s"][-1] for rows, *_ in trials)
    if excerpt and not 0 <= excerpt[0] < excerpt[1] <= end:
        raise ValueError(f"Excerpt outside the measured time range for {name}: {excerpt}")
    start, limit = excerpt or (0, end)
    count = ceil(round((limit - start) * FPS / comparison.speed, 9)) + 1
    replay_time = np.minimum(start + np.arange(count) * comparison.speed / FPS, limit)
    video = output / f"{name}{'_preview' if excerpt else ''}.mp4"
    print(f"{name}: {count} frames, {start:.2f}–{limit:.2f} simulation seconds", flush=True)
    with TemporaryDirectory(prefix=".encode_move_", dir=output) as work:
        work = Path(work)
        panels, sources = [], []
        for i, (case, (rows, names, config, verdict)) in enumerate(zip(comparison.cases, trials)):
            indices = nearest_observation(rows["time_s"], replay_time)
            if not excerpt and (indices[0] != 0 or indices[-1] != len(rows["time_s"]) - 1):
                raise ValueError(f"Replay is missing a terminal source pose for {case}")
            directory = work / f"panel{i}"
            directory.mkdir()
            stage_path = directory / "measured.usdc"
            framing = replace(comparison, camera=comparison.secondary_camera) if i == 1 and comparison.secondary_camera else comparison
            bake(stage_path, framing, rows, names, config, verdict, indices)
            marker_error = verify_scene(stage_path, rows, indices)
            draw_panel(blender, stage_path, directory, count)
            panels.append((rows, config, verdict, indices))
            sources.append({"trial": trial_path(case).relative_to(ROOT).as_posix(), "passed": verdict["passed"],
                            "first_source_time_s": float(rows["time_s"][indices[0]]),
                            "last_source_time_s": float(rows["time_s"][indices[-1]]),
                            "termination": config["termination_reason"], "source_trace_sha256": sha256(trial_path(case) / "trace.npz"),
                            "max_usd_ankle_or_wrist_error_m": marker_error})
        write_overlay(work / "display.ass", comparison, replay_time, panels)
        pending = work / "encoded.mp4"
        frames = [flag for i in range(2) for flag in (
            "-framerate", str(FPS), "-start_number", "0", "-i", f"panel{i}/frame_%05d.png")]
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-xerror", *frames,
                        "-filter_complex", "[0:v][1:v]hstack,drawbox=x=638:y=0:w=4:h=720:color=0x111820:t=fill,ass=display.ass",
                        "-frames:v", str(count), "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(pending)], check=True, cwd=work)
        stream = verify_video(pending, count, expected_size=SIZE)
        pending.replace(video)
    print(f"Verified {video.name}: {count} frames, {stream['duration']} s", flush=True)
    return dict(video=video.name, playback_speed=comparison.speed, sources=sources, video_stream=stream,
                video_sha256=sha256(video))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--openusd-path", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=COMPARISONS, default=BASELINE_COMPARISONS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--excerpt", type=float, nargs=2, metavar=("START_S", "END_S"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.openusd_path.resolve(strict=True)))
    blender = args.blender.resolve(strict=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "validation.json"
    records = read_json(manifest)["comparisons"] if manifest.exists() else {}
    for name in dict.fromkeys(args.cases):
        record = render_comparison(name, COMPARISONS[name], output, blender, args.excerpt)
        if not args.excerpt:
            records[name] = record
            manifest.write_text(json.dumps({"fps": FPS, "size": SIZE, "comparisons": records}, indent=2) + "\n",
                                encoding="utf-8")


if __name__ == "__main__":
    if "--blender-panel" in sys.argv:
        from render_replay import render_blender

        stage, directory, count = sys.argv[sys.argv.index("--blender-panel") + 1:]
        render_blender(Path(stage), Path(directory), 0, int(count), size=PANEL)
    else:
        main()
