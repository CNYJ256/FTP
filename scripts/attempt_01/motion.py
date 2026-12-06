"""Deterministic package and G1 blocking in the source floor plan's coordinates."""

from bisect import bisect_right
from dataclasses import dataclass, field, replace
from math import ceil, cos, dist, pi, radians, sin
from shapely.geometry import LineString, Polygon
from shapely.strtree import STRtree

from floorplan import UNIT_TO_METRES, load_floor, point, read, wall_shapes
from project_paths import DATA_DIR

DEFAULT_ROUTE = DATA_DIR / "g1_carry_route.json"

CARRY_START = 8.0
CARRY_END = 43.0
WALL_HEIGHT = 0.8
LIFT_HEIGHT = 0.10
GRIP_HEIGHT = 0.86
GRIP_HALF_SPAN = 0.172
SIDES = {"left": 1, "right": -1}


def blend(start, end, amount):
    return start + amount * (end - start)


def progress(t, start, end):
    return min(1.0, max(0.0, (t - start) / (end - start)))


def ease(t, start, end):
    u = progress(t, start, end)
    return u * u * (3 - 2 * u)


def rotate(x, y, yaw):
    c, s = cos(radians(yaw)), sin(radians(yaw))
    return c * x - s * y, s * x + c * y


def offset(origin, yaw, local):
    x, y = rotate(*local[:2], yaw)
    return origin[0] + x, origin[1] + y, origin[2] + local[2]


def footprint(center, yaw, width, depth):
    return Polygon([
        offset(center, yaw, (u * width / 2, v * depth / 2, 0))[:2]
        for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ])


def read_route(path):
    """Read the original pose list or timed poses in floor-plan coordinates."""
    source = read(path)
    times, smooth_turns = (), ()
    if isinstance(source, dict):
        timed_poses = [point(row, 4) for row in source["waypoints"]]
        times = tuple(row[0] for row in timed_poses)
        poses = [row[1:] for row in timed_poses]
        smooth_turns = tuple(source["smooth_turn_starts_s"])
        if not times or (times[0], times[-1]) != (CARRY_START, CARRY_END) or any(
            a >= b for a, b in zip(times, times[1:])
        ) or any(start not in times[:-1] for start in smooth_turns):
            raise ValueError("Timed route needs increasing timestamps from carry start to carry end.")
    else:
        poses = [point(row, 3) for row in source]
    return [(x, -y, -yaw) for x, y, yaw in poses], times, smooth_turns


@dataclass(frozen=True)
class Sample:
    seconds: float
    box_center: tuple
    box_yaw: float
    robot_root: tuple
    robot_yaw: float
    grips: dict
    grip_weight: float
    waist_pitch: float
    feet: dict
    wall_hits: tuple = ()
    joints: dict = field(default_factory=dict)
    forearms: dict = field(default_factory=dict)
    wrist_errors: dict = field(default_factory=dict)
    foot_errors: dict = field(default_factory=dict)


class Timeline:
    def __init__(self, floor=DATA_DIR / "floorplan.json", sofa=DATA_DIR / "sofa.json",
                 waypoints=DEFAULT_ROUTE):
        furniture = read(sofa)
        box = next(item for item in furniture["items"] if str(item["sku"]) == "31252")
        scale = UNIT_TO_METRES[furniture["dimension_unit"]]
        dims = box["package_dimensions"]
        self.box_size = tuple(dims[axis] * scale for axis in ("width", "height", "length"))
        self.waypoints, times, self.smooth_turns = read_route(waypoints)
        self.distances = [0.0]
        for a, b in zip(self.waypoints, self.waypoints[1:]):
            self.distances.append(self.distances[-1] + dist(a[:2], b[:2]))
        if self.distances[-1] <= 0 or any(a == b for a, b in zip(self.distances, self.distances[1:])):
            raise ValueError("Expected a route with translation in every segment.")
        self.route_length = self.distances[-1]
        self.route_seconds = times or tuple(blend(CARRY_START, CARRY_END, d / self.route_length)
                                            for d in self.distances)
        self.floor = load_floor(floor)
        if self.floor["coordinate_system"]["unit"] != "m":
            raise ValueError("The 3D playback expects a floor plan in metres.")
        walls = [[(x, -y) for x, y in points] for points in wall_shapes(self.floor)]
        self.wall_tree = STRtree([Polygon(w) if len(w) > 2 else LineString(w) for w in walls])
        self.door_seconds = self._door_crossings()
        self._steps = {side: [] for side in SIDES}
        for start, end, count in ((3.05, 5.25, 4), (CARRY_START, CARRY_END, None), (44.9, 46.65, 4)):
            boundaries = self._step_boundaries(start, end, count)
            count = len(boundaries) - 1
            for index in range(count):
                side = "left" if index % 2 == 0 else "right"
                swing_start = boundaries[index]
                swing_end = blend(swing_start, boundaries[index + 1], 0.93)
                next_contact = end if index + 2 >= count else blend(boundaries[index + 1], boundaries[index + 2], 0.48)
                target = self._foot_at(next_contact, side)
                self._steps[side].append((swing_start, swing_end, target))

    def _step_boundaries(self, start, end, count):
        # In the final turn the G1's pelvis moves more quickly than the box's
        # center. Space steps using root travel, including rotation of the stance.
        resolution = ceil((end - start) * 60)
        times = [blend(start, end, i / resolution) for i in range(resolution + 1)]
        blocking = [self._blocking(t) for t in times]
        travel = [0.0]
        for a, b in zip(blocking, blocking[1:]):
            travel.append(travel[-1] + dist(a[2][:2], b[2][:2]) + 0.14 * abs(radians(a[1] - b[1])))
        if count is None:
            count = max(2, ceil(travel[-1] / 0.193))
            if self.smooth_turns:
                count = round(count * 1.6)
        boundaries = [start]
        for i in range(1, count):
            target = travel[-1] * i / count
            j = bisect_right(travel, target) - 1
            ratio = progress(target, travel[j], travel[j + 1])
            boundaries.append(blend(times[j], times[j + 1], ratio))
        return [*boundaries, end]

    def _door_crossings(self):
        times = {}
        for door in self.floor["doors"]:
            if door["id"] not in ("d01", "d02"):
                continue
            opening = LineString([(x, -y) for x, y in (door["clear_start"], door["clear_end"])])
            for i, (a, b) in enumerate(zip(self.waypoints, self.waypoints[1:])):
                segment = LineString([a[:2], b[:2]])
                cross = segment.intersection(opening)
                if cross.geom_type == "Point" and not cross.is_empty:
                    ratio = segment.project(cross) / segment.length
                    if self.route_seconds[i] in self.smooth_turns:
                        from scipy.optimize import brentq

                        ratio = brentq(lambda u: ease(u, 0.0, 1.0) - ratio, 0.0, 1.0)
                    times[door["id"]] = blend(*self.route_seconds[i:i + 2], ratio)
                    break
        return times

    def _route(self, t):
        if t <= CARRY_START:
            return self.waypoints[0]
        index = min(bisect_right(self.route_seconds, t) - 1, len(self.waypoints) - 2)
        start, end = self.route_seconds[index:index + 2]
        interpolation = ease if start in self.smooth_turns else progress
        amount = interpolation(t, start, end)
        return tuple(blend(a, b, amount) for a, b in zip(*self.waypoints[index:index + 2]))

    def _blocking(self, t):
        x, y, box_yaw = self._route(t)
        lift = LIFT_HEIGHT * (ease(t, 6.9, 7.9) - ease(t, CARRY_END, 44.1))
        crouch = ease(t, 5.05, 6.9) - ease(t, 6.9, 7.9) + ease(t, CARRY_END, 44.1) - ease(t, 44.7, 46.5)
        near_face = self.box_size[0] / 2
        stand_off = near_face + 0.35 + 0.51 * (1 - ease(t, 3.05, 5.25)) + 0.48 * ease(t, 44.9, 46.65)
        if self.smooth_turns:
            # Pull the G1 closer to the carton through the entry and both turns.
            stand_off -= 0.06 * (ease(t, 10.5, 13.0) - ease(t, 34.0, 35.0))
        robot_root = offset((x, y, 0.756), box_yaw, (stand_off, 0, -0.062 * crouch))
        return (x, y, self.box_size[2] / 2 + lift), box_yaw, robot_root, crouch

    def _foot_at(self, t, side):
        _, yaw, root, _ = self._blocking(t)
        return offset((root[0], root[1], 0.039), yaw + 180, (-0.015, SIDES[side] * 0.122, 0))

    def _feet_at(self, t):
        feet = {}
        for side, steps in self._steps.items():
            support = self._foot_at(0, side)
            for start, end, next_support in steps:
                if t < start:
                    break
                if t <= end:
                    u = progress(t, start, end)
                    x, y, z = (blend(a, b, u * u * (3 - 2 * u)) for a, b in zip(support, next_support))
                    support = x, y, z + 0.042 * sin(u * pi) ** 2
                    break
                support = next_support
            feet[side] = support
        return feet

    def sample(self, seconds, *, collisions=True):
        t = min(50.0, max(0.0, float(seconds)))
        box, yaw, root, crouch = self._blocking(t)
        grip_height = box[2] - self.box_size[2] / 2 + GRIP_HEIGHT
        grips = {
            side: offset((box[0], box[1], grip_height), yaw, (self.box_size[0] / 2, -sign * GRIP_HALF_SPAN, 0))
            for side, sign in SIDES.items()
        }
        sample = Sample(t, box, yaw, root, yaw + 180, grips,
                        ease(t, 5.0, 6.9) - ease(t, 44.1, 44.95), 0.15 * crouch, self._feet_at(t))
        return self.with_collision(sample) if collisions else sample

    def with_collision(self, sample):
        box = footprint(sample.box_center, sample.box_yaw, *self.box_size[:2])
        forearms = sample.forearms or {
            side: (offset(sample.robot_root, sample.robot_yaw, (0.12, sign * 0.22, 0.075)), sample.grips[side])
            for side, sign in SIDES.items()
        }
        colliders = [box]
        # Pelvis reaches 0.152 m below its joint. The torso begins 0.035 m above
        # that joint, plus a small allowance for the pitch of its lower front edge.
        if sample.robot_root[2] - 0.152 <= WALL_HEIGHT:
            colliders.append(footprint(sample.robot_root, sample.robot_yaw, 0.12, 0.14))
        if sample.robot_root[2] + 0.035 - 0.08 * sin(sample.waist_pitch) <= WALL_HEIGHT:
            colliders.append(footprint(sample.robot_root, sample.robot_yaw, 0.16, 0.22))
        radius = 0.045
        for elbow, wrist in forearms.values():
            floor_cutoff = WALL_HEIGHT + radius
            low, high = sorted((elbow, wrist), key=lambda point: point[2])
            if low[2] > floor_cutoff:
                continue
            if high[2] > floor_cutoff:
                fraction = (floor_cutoff - low[2]) / (high[2] - low[2])
                high = tuple(blend(a, b, fraction) for a, b in zip(low, high))
            colliders.append(LineString([low[:2], high[:2]]).buffer(radius))
        return replace(sample, wall_hits=tuple(sorted(self.wall_contacts(colliders))))

    def wall_contacts(self, footprints):
        return {int(index) for item in footprints
                for index in self.wall_tree.query(item, predicate="intersects")}
