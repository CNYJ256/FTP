"""Stage the pinned upstream MuJoCo models and deployment scripts."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
import xml.etree.ElementTree as ET
from urllib.request import urlopen

from policies import UNITREE_RAW, WBC_G1, WBC_LFS, WBC_RAW


UNITREE_SCENE = "resources/robots/g1_description/scene.xml"
UNITREE_ROBOT = "resources/robots/g1_description/g1_12dof.xml"
UNITREE_SCRIPT = "deploy/deploy_mujoco/deploy_mujoco.py"
UNITREE_CONFIG = "deploy/deploy_mujoco/configs/g1.yaml"
WBC_ROBOT = f"{WBC_G1}/g1_gear_wbc.xml"
WBC_CONFIG = f"{WBC_G1}/g1_gear_wbc.yaml"
WBC_SCRIPT = "decoupled_wbc/sim2mujoco/scripts/run_mujoco_gear_wbc.py"


def fetch_bytes(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as response:
                return response.read()
        except (OSError, HTTPException):
            if attempt == 2:
                raise


def fetch_file(raw, rel, checkout):
    path = checkout / rel
    cached = path.is_file()
    url = f"{raw}/{rel}"
    blob = path.read_bytes() if cached else fetch_bytes(url)
    if blob.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
        lfs_url = f"{WBC_LFS}/{rel}"
        digest = blob.decode("ascii").split("oid sha256:", 1)[1].splitlines()[0]
        blob = fetch_bytes(lfs_url)
        if sha256(blob).hexdigest() != digest:
            raise ValueError(f"LFS hash mismatch for {lfs_url}")
    elif cached:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return path


def stage_upstream(name, checkout):
    if name == "unitree":
        raw = UNITREE_RAW
        robot = UNITREE_ROBOT
        files = (UNITREE_ROBOT, UNITREE_SCENE, UNITREE_SCRIPT, UNITREE_CONFIG)
    else:
        raw = WBC_RAW
        robot = WBC_ROBOT
        files = (WBC_ROBOT, WBC_SCRIPT, WBC_CONFIG)
    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = list(pool.map(lambda rel: fetch_file(raw, rel, checkout), files))
        model = ET.parse(checkout / robot).getroot()
        meshdir = model.find("compiler").get("meshdir")
        mesh_paths = sorted({(Path(robot).parent / meshdir / element.get("file")).as_posix()
                             for element in model.findall("asset/mesh")})
        paths.extend(pool.map(lambda rel: fetch_file(raw, rel, checkout), mesh_paths))
    return {path.relative_to(checkout).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in paths}
