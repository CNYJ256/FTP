"""Shared Isaac Sim startup, USD camera and Replicator RGB capture."""

from concurrent.futures import ThreadPoolExecutor
from collections import deque
from contextlib import contextmanager
from math import radians, tan
from pathlib import Path
from traceback import print_exc

from project_paths import DATA_DIR, SCRIPT_DIR

EXPERIENCE = SCRIPT_DIR / "furniture_render.kit"
G1_ASSET = "Isaac/Robots/Unitree/G1/g1.usd"
G1_CACHE = DATA_DIR / "isaac_6_2" / G1_ASSET


@contextmanager
def running_sim(width, height, renderer="RealTimePathTracing"):
    from isaacsim import SimulationApp

    app = SimulationApp({
        "headless": True,
        "width": width,
        "height": height,
        "multi_gpu": False,
        "disable_viewport_updates": True,
        "enable_crashreporter": False,
        "window_width": 640,
        "window_height": 360,
        "renderer": renderer,
        "minimal_shading_mode": 1,
    }, experience=str(EXPERIENCE))
    try:
        yield app
    except BaseException:
        print_exc()
        app.close(wait_for_replicator=False, exit_code=1)
        raise
    else:
        app.close(wait_for_replicator=False)


def g1_asset(override=None):
    if override:
        return override if "://" in override else Path(override).resolve(strict=True).as_posix()
    if G1_CACHE.is_file():
        return G1_CACHE.as_posix()

    from isaacsim.storage.native import get_assets_root_path

    root = get_assets_root_path()
    if not root:
        raise RuntimeError("Isaac Sim could not resolve its asset root. Set ISAACSIM_ASSET_ROOT or use --g1-usd.")
    return f"{root.rstrip('/')}/{G1_ASSET}"


def set_camera(camera, transform, eye, target, up, horizontal_fov, time, aspect=16 / 9):
    from pxr import Gf

    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*up))
    transform.Set(view.GetInverse(), time)
    camera.CreateHorizontalApertureAttr(36.0)
    camera.CreateVerticalApertureAttr(36.0 / aspect)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 150.0))
    camera.CreateFocalLengthAttr().Set(18.0 / tan(radians(horizontal_fov) / 2.0), time)


def write_png(rgb, path):
    from PIL import Image

    pending = path.with_suffix(".png.tmp")
    Image.fromarray(rgb).save(pending, format="PNG", compress_level=1)
    pending.replace(path)


class Capture:
    def __init__(self, camera_path, width, height, subframes):
        import carb.settings
        import omni.replicator.core as rep

        self.rep = rep
        self.width = width
        self.height = height
        self.subframes = subframes
        rep.orchestrator.set_capture_on_play(False)
        carb.settings.get_settings().set("/rtx/post/dlss/execMode", 2)
        self.product = rep.create.render_product(camera_path, (width, height))
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annotator.attach([self.product])
        self.writers = ThreadPoolExecutor(max_workers=3, thread_name_prefix="png")
        self.pending = deque()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            self.writers.shutdown(wait=True)
            for write in self.pending:
                write.result()
        finally:
            self.annotator.detach([self.product])
            self.product.destroy()

    def frame(self, path, *, warmup=False):
        import numpy as np
        import omni.kit.app

        subframes = max(8, self.subframes) if warmup else self.subframes
        if warmup:
            app = omni.kit.app.get_app()
            for _ in range(3):
                app.update()
        self.rep.orchestrator.step(rt_subframes=subframes, pause_timeline=True, delta_time=0.0)
        data = np.asarray(self.annotator.get_data())
        if data.shape[:2] != (self.height, self.width) or data.ndim != 3 or data.shape[2] < 3:
            raise RuntimeError(f"Unexpected Replicator RGB shape: {data.shape}")
        rgb = data[:, :, :3]
        if not np.any(rgb):
            raise RuntimeError(f"Replicator returned a black frame for {path}")

        if len(self.pending) >= 6:
            self.pending.popleft().result()
        self.pending.append(self.writers.submit(write_png, rgb.copy(), path))
