"""Camera cues and preview timing for the recorded apartment route."""

from dataclasses import dataclass
from functools import cache
import math

from floorplan import load_floor
from project_paths import DATA_DIR

FRAME_RATE = 24
DURATION_SECONDS = 50
FRAME_COUNT = FRAME_RATE * DURATION_SECONDS
PREVIEW_FRAME_COUNT = 3 * FRAME_RATE
PICKUP_START_SECONDS = 3
CARRY_START_SECONDS = 8
CARRY_END_SECONDS = 43
FINAL_OVERVIEW_SECONDS = 48.25
CAMERA_CUT_FRAMES = tuple(round(seconds * FRAME_RATE) for seconds in (
    PICKUP_START_SECONDS, CARRY_START_SECONDS, CARRY_END_SECONDS, FINAL_OVERVIEW_SECONDS,
))

@dataclass(frozen=True)
class CameraShot:
    eye: tuple[float, float, float]
    target: tuple[float, float, float]
    horizontal_fov: float
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)


@cache
def _door_openings():
    floor = load_floor(DATA_DIR / "floorplan.json")
    return {
        door["id"]: (door["clear_start"], door["clear_end"])
        for door in floor["doors"] if door["id"] in {"d01", "d02"}
    }


@cache
def door_crossing_time(door_id):
    """Return when the moving package center reaches the clear opening."""
    from motion import Timeline

    return Timeline().door_seconds[door_id]


def _robot_crossing_time(timeline, door_id, start):
    from shapely.geometry import LineString

    opening = LineString([(x, -y) for x, y in _door_openings()[door_id]])
    previous_time = start
    previous = timeline.sample(start, collisions=False).robot_root[:2]
    for frame in range(math.floor(start * FRAME_RATE) + 1, CARRY_END_SECONDS * FRAME_RATE + 1):
        seconds = frame / FRAME_RATE
        current = timeline.sample(seconds, collisions=False).robot_root[:2]
        travel = LineString((previous, current))
        crossing = travel.intersection(opening)
        if crossing.geom_type == "Point" and not crossing.is_empty:
            fraction = travel.project(crossing) / travel.length
            return previous_time + fraction * (seconds - previous_time)
        previous_time, previous = seconds, current

    raise ValueError(f"G1 does not cross opening {door_id} during the carry")


def bedroom_preview_start_frame():
    """Center the three-second preview between the carton and G1 crossing d02."""
    from motion import Timeline

    timeline = Timeline()
    carton_time = timeline.door_seconds["d02"]
    robot_time = _robot_crossing_time(timeline, "d02", carton_time)
    first = round(((carton_time + robot_time) * FRAME_RATE - (PREVIEW_FRAME_COUNT - 1)) / 2)
    last = first + PREVIEW_FRAME_COUNT - 1
    if not first / FRAME_RATE <= carton_time <= robot_time <= last / FRAME_RATE:
        raise ValueError("The carton and G1 crossings do not both fit in the bedroom preview")
    return first


def _angled(target, offset, horizontal_fov):
    return CameraShot(tuple(a + b for a, b in zip(target, offset)), target, horizontal_fov)


def _overhead(x, y, height):
    return CameraShot((x, y, height), (x, y, 0.0), 55.0, (0.0, 1.0, 0.0))


def _door_influence(x, y, opening, radius=1.8):
    (ax, ay), (bx, by) = opening
    cx, cy = (ax + bx) / 2, -(ay + by) / 2
    distance = math.hypot(cx - x, cy - y)
    influence = max(0.0, 1.0 - distance / radius)
    return cx, cy, influence * influence * (3.0 - 2.0 * influence)


def camera_at(seconds, box_center, box_yaw, robot_position=None):
    """Return a fixed-time camera cue from world-space positions and USD yaw in degrees."""
    if seconds < PICKUP_START_SECONDS:
        return _overhead(6.5, -5.45, 24.0)
    if seconds >= FINAL_OVERVIEW_SECONDS:
        return _overhead(3.75, -2.0, 9.0)

    x, y = box_center[:2]
    angle = math.radians(box_yaw)
    side_x, side_y = math.cos(angle), math.sin(angle)
    if robot_position is None:
        robot_x, robot_y = x + 0.9 * side_x, y + 0.9 * side_y
    else:
        robot_x, robot_y = robot_position[:2]

    if seconds < CARRY_START_SECONDS:
        target = (x + 0.48 * (robot_x - x), y + 0.48 * (robot_y - y), 0.84)
        return _angled(target, (1.38, -4.08, 2.10), 53.0)
    if seconds >= CARRY_END_SECONDS:
        target = (x + 0.72 * side_x, y + 0.72 * side_y, 0.84)
        return _angled(target, (3.95, -0.70, 2.62), 54.0)

    target_x = x + 0.46 * (robot_x - x)
    target_y = y + 0.46 * (robot_y - y)
    eye_lift = 0.40 + 0.85 * abs(side_y)
    for opening in _door_openings().values():
        cx, cy, influence = _door_influence(x, y, opening)
        target_x += 0.35 * influence * (cx - target_x)
        target_y += 0.35 * influence * (cy - target_y)
        eye_lift += 0.75 * influence

    return _angled((target_x, target_y, 0.60), (1.65, -3.20, 4.35 + eye_lift), 55.0)
