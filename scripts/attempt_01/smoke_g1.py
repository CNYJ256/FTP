"""Render the official Unitree G1 on a lit floor with Isaac Sim."""

import argparse
from pathlib import Path

from isaac_capture import Capture, g1_asset, running_sim, set_camera
from project_paths import RENDER_DIR


def render(args):
    import omni.usd
    from pxr import Gf, Usd, UsdGeom, UsdLux

    stage = omni.usd.get_context().get_stage()
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)

    floor = UsdGeom.Cube.Define(stage, "/World/Ground")
    floor.CreateSizeAttr(1.0)
    floor.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.06))
    floor.AddScaleOp().Set(Gf.Vec3f(8, 8, 0.12))
    floor.CreateDisplayColorAttr([Gf.Vec3f(0.24, 0.29, 0.34)])

    root = UsdGeom.Xform.Define(stage, "/World/G1")
    asset = UsdGeom.Xform.Define(stage, "/World/G1/Asset")
    url = g1_asset(args.g1_usd)
    asset.GetPrim().GetReferences().AddReference(url)
    sensors = asset.GetPrim().GetVariantSet("Sensor")
    if "None" in sensors.GetVariantNames():
        sensors.SetVariantSelection("None")
    if not any(p.IsA(UsdGeom.Mesh) for p in Usd.PrimRange(asset.GetPrim(), Usd.TraverseInstanceProxies())):
        raise RuntimeError(f"G1 did not load meshes from {url}")
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(asset.GetPrim())
    root.AddTranslateOp().Set(Gf.Vec3d(0, 0, -bounds.ComputeAlignedRange().GetMin()[2]))

    light = UsdLux.DomeLight.Define(stage, "/World/Environment")
    light.CreateIntensityAttr(700.0)

    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    set_camera(camera, camera.AddTransformOp(), (2.7, -2.35, 1.85), (0, 0, 0.74), (0, 0, 1),
               49, Usd.TimeCode.Default(), args.width / args.height)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with Capture(str(camera.GetPath()), args.width, args.height, 8) as capture:
        capture.frame(args.output, warmup=True)
    print(f"Saved {args.output} using {url}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g1-usd", help="Override the official asset with the same asset in a local pack or mirror")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--renderer", default="RealTimePathTracing")
    parser.add_argument("--output", type=Path, default=RENDER_DIR / "smoke_g1.png")
    args = parser.parse_args()
    if min(args.width, args.height) < 1:
        parser.error("resolution must be positive")
    with running_sim(args.width, args.height, args.renderer):
        render(args)


if __name__ == "__main__":
    main()
