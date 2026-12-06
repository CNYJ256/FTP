"""Bake the furniture move into a replayable OpenUSD scene at 24 fps."""

from collections import Counter
from os.path import relpath
from pathlib import Path

from isaac_capture import set_camera
from project_paths import USD_DIR
from shots import FRAME_COUNT, FRAME_RATE as FPS, camera_at

MOVE_CAMERA = "/World/Cameras/Move"
PACKAGE_CAMERA = "/World/Cameras/Package"
SCENE = USD_DIR / "furniture_move.usdc"
APARTMENT = USD_DIR / "apartment.usda"
PACKAGE_SCENE = USD_DIR / "package_preview.usdc"


def relative_asset(owner, target):
    if "://" in str(target):
        return str(target)
    target = Path(target).resolve(strict=True)
    try:
        path = Path(relpath(target, owner.parent)).as_posix()
    except ValueError:  # Different Windows drives.
        return target.as_posix()
    return path if path.startswith("../") else f"./{path}"


def cube(stage, path, dimensions, center, color):
    from pxr import Gf, UsdGeom

    prim = UsdGeom.Cube.Define(stage, path)
    prim.CreateSizeAttr(1.0)
    prim.AddTranslateOp().Set(Gf.Vec3d(*center))
    prim.AddScaleOp().Set(Gf.Vec3f(*dimensions))
    prim.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return prim


def package(stage, dimensions):
    from pxr import UsdGeom

    from motion import GRIP_HEIGHT, GRIP_HALF_SPAN

    path = "/World/Package"
    model = UsdGeom.Xform.Define(stage, path)
    movement = model.AddTranslateOp(), model.AddRotateZOp()
    length, width, height = dimensions
    cube(stage, f"{path}/Carton", dimensions, (0, 0, 0), (0.46, 0.28, 0.14))
    tape = (0.56, 0.39, 0.21)
    cube(stage, f"{path}/TopTape", (length - 0.001, 0.072, 0.004), (0, 0, height / 2), tape)
    for face, sign in (("Near", 1), ("Far", -1)):
        cube(stage, f"{path}/{face}Tape", (0.004, 0.072, 0.20), (sign * length / 2, 0, height / 2 - 0.099), tape)
    for side, sign in (("Left", -1), ("Right", 1)):
        cube(stage, f"{path}/{side}Grip", (0.003, 0.080, 0.045),
             (length / 2, sign * GRIP_HALF_SPAN, GRIP_HEIGHT - height / 2), (0.19, 0.12, 0.075))
    return movement


def lighting(stage):
    from pxr import Gf, UsdGeom, UsdLux

    ambient = UsdLux.DomeLight.Define(stage, "/World/Lights/Environment")
    ambient.CreateIntensityAttr(410.0)
    ambient.CreateColorAttr(Gf.Vec3f(0.92, 0.97, 1.0))
    key = UsdLux.DistantLight.Define(stage, "/World/Lights/Key")
    key.CreateIntensityAttr(1250.0)
    key.CreateAngleAttr(12.0)
    key.CreateColorAttr(Gf.Vec3f(1.0, 0.93, 0.83))
    UsdGeom.Xformable(key.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(32, -22, 0))


def wall_colors(stage):
    from pxr import UsdGeom

    walls = stage.GetPrimAtPath("/World/Apartment/Walls")
    if not walls or not walls.GetChildren():
        raise RuntimeError(f"Apartment walls are missing from {APARTMENT}")
    return {
        int(wall.GetName().split("_")[-1]): UsdGeom.Mesh(wall).GetDisplayColorAttr()
        for wall in walls.GetChildren()
    }


def bake(output, g1, *, include_robot=True):
    from pxr import Gf, Usd, UsdGeom
    from shapely.ops import unary_union

    from motion import WALL_HEIGHT, Timeline, footprint

    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    working = output.with_name(f"{output.stem}.pending{output.suffix}")
    stage = Usd.Stage.CreateNew(str(working))
    stage.GetRootLayer().subLayerPaths = [relative_asset(output, APARTMENT)]
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(FRAME_COUNT - 1)
    stage.SetTimeCodesPerSecond(FPS)
    stage.SetFramesPerSecond(FPS)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    timeline = Timeline()
    walls = unary_union(timeline.wall_tree.geometries)
    robot = None
    if include_robot:
        from g1_pose import G1Pose

        robot = G1Pose(stage, relative_asset(output, g1))
    translate, rotate = package(stage, timeline.box_size)
    lighting(stage)
    camera = UsdGeom.Camera.Define(stage, MOVE_CAMERA)
    lens_transform = camera.AddTransformOp()
    overhead = UsdGeom.Camera.Define(stage, PACKAGE_CAMERA)
    first = timeline.sample(0, collisions=False)
    opening = camera_at(0, first.box_center, first.box_yaw, first.robot_root)
    set_camera(overhead, overhead.AddTransformOp(), opening.eye, opening.target, opening.up,
               opening.horizontal_fov, Usd.TimeCode.Default())
    stage.GetRootLayer().customLayerData = {"cameraSettings": {"boundCamera": MOVE_CAMERA}}

    colors = wall_colors(stage)
    normal = {index: color.Get() for index, color in colors.items()}
    highlight = [Gf.Vec3f(1.0, 0.15, 0.045)]
    previous_hits = set()
    totals = Counter()
    max_grip_error = 0.0
    max_foot_error = 0.0
    min_box_clearance = float("inf")
    min_robot_clearance = float("inf")

    for frame in range(FRAME_COUNT):
        time_code = Usd.TimeCode(frame)
        sample = first if frame == 0 else timeline.sample(frame / FPS, collisions=False)
        translate.Set(Gf.Vec3d(*sample.box_center), time_code)
        rotate.Set(sample.box_yaw, time_code)
        box_shape = footprint(sample.box_center, sample.box_yaw, *timeline.box_size[:2])
        min_box_clearance = min(min_box_clearance, box_shape.distance(walls))
        colliders = [box_shape]
        if robot:
            sample = robot.apply(sample, time_code)
            for shape in robot.wall_footprints(time_code, WALL_HEIGHT):
                min_robot_clearance = min(min_robot_clearance, shape.distance(walls))
                colliders.append(shape)
            if sample.grip_weight >= 0.999:
                max_grip_error = max(max_grip_error, *sample.wrist_errors.values())
            max_foot_error = max(max_foot_error, *sample.foot_errors.values())
        shot = camera_at(frame / FPS, sample.box_center, sample.box_yaw, sample.robot_root)
        set_camera(camera, lens_transform, shot.eye, shot.target, shot.up, shot.horizontal_fov, time_code)

        hits = timeline.wall_contacts(colliders)
        totals.update(hits)
        for index in colors if frame == 0 else previous_hits ^ hits:
            color = colors[index]
            if frame:
                color.Set(highlight if index in previous_hits else normal[index], Usd.TimeCode(frame - 1))
            color.Set(highlight if index in hits else normal[index], time_code)
        previous_hits = hits
        if frame % (FPS * 10) == 0:
            print(f"Baked frame {frame:04d}/{FRAME_COUNT - 1}", flush=True)

    if not stage.GetRootLayer().Save():
        raise RuntimeError(f"Could not save {working}")
    del stage
    working.replace(output)
    print(f"Saved {output}", flush=True)
    print(f"Wall contact frames per wall: {dict(sorted(totals.items())) or 'none'}", flush=True)
    print(f"Minimum carton clearance: {min_box_clearance:.4f} m", flush=True)
    if robot:
        print(f"Minimum G1 clearance: {min_robot_clearance:.4f} m", flush=True)
        print(f"Largest planted grip error: {max_grip_error:.4f} m; foot IK error: {max_foot_error:.4f} m", flush=True)
    return output
