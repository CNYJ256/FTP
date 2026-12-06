"""Read project inputs and construct the 2D wall and jamb footprints."""

import json
import math
from pathlib import Path


UNIT_TO_METRES = {"mm": .001, "cm": .01, "m": 1}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def point(value, size=2):
    if not isinstance(value, (list, tuple)) or len(value) != size or any(
        type(number) not in (int, float) or not math.isfinite(number) for number in value
    ):
        raise ValueError(f"Expected {size} finite coordinates, got {value!r}")
    return tuple(map(float, value))


def load_floor(path):
    floor = read(path)
    if floor["coordinate_system"]["unit"] not in ("m", "px", "unknown"):
        raise ValueError("Floor plan unit must be m, px or unknown.")
    if not floor["walls"]:
        raise ValueError("Floor plan has no walls.")
    for group in ("walls", "doors", "areas", "obstacles"):
        seen = set()
        for item in floor.get(group, []):
            if not item["id"] or item["id"] in seen:
                raise ValueError(f"Missing or duplicate {group} ID: {item['id']}")
            seen.add(item["id"])
    for wall in floor["walls"]:
        if point(wall["start"]) == point(wall["end"]):
            raise ValueError(f"Zero-length wall: {wall['id']}")
    metric = floor["coordinate_system"]["unit"] == "m"
    for door in floor["doors"]:
        a, b = point(door["opening_start"]), point(door["opening_end"])
        width = door["clear_width_m"]
        if a == b or (width is not None and not positive(width)):
            raise ValueError(f"Invalid opening or clear width: {door['id']}")
        if len(door["connects"]) != 2 or len(set(door["connects"])) != 2:
            raise ValueError(f"Door must connect two distinct areas: {door['id']}")
        if metric and width is not None:
            door["clear_start"], door["clear_end"] = clear_opening(door)
    for area in floor.get("areas", []):
        point(area["point"])
    for obstacle in floor.get("obstacles", []):
        if len({point(vertex) for vertex in obstacle["polygon"]}) < 3:
            raise ValueError(f"Obstacle needs at least three vertices: {obstacle['id']}")
    return floor


def clear_opening(door):
    start, end = door["opening_start"], door["opening_end"]
    length = math.dist(start, end)
    width = door["clear_width_m"]
    if width > length + .00001:
        raise ValueError(f"Clear width exceeds opening span: {door['id']}")
    direction = tuple((b - a) / length for a, b in zip(start, end))

    def along(distance):
        return [a + distance * delta for a, delta in zip(start, direction)]

    if "clear_start" in door or "clear_end" in door:
        offsets = []
        for value in (door.get("clear_start"), door.get("clear_end")):
            location = point(value)
            offset = sum((v - a) * delta for v, a, delta in zip(location, start, direction))
            if offset < -.00001 or offset > length + .00001 or math.dist(along(offset), location) > .00001:
                raise ValueError(f"Clear opening endpoint is off the door segment: {door['id']}")
            offsets.append(offset)
        offsets.sort()
        if not math.isclose(offsets[1] - offsets[0], width, abs_tol=.00001):
            raise ValueError(f"Clear opening endpoints disagree with clear width: {door['id']}")
        return tuple(along(offset) for offset in offsets)
    padding = max(0, (length - width) / 2)
    return along(padding), along(length - padding)


def footprint(a, b, thickness):
    if not thickness:
        return [a, b]
    scale = thickness / (2 * math.dist(a, b))
    nx, ny = (a[1] - b[1]) * scale, (b[0] - a[0]) * scale
    return [(a[0] + nx, a[1] + ny), (b[0] + nx, b[1] + ny),
            (b[0] - nx, b[1] - ny), (a[0] - nx, a[1] - ny)]


def wall_shapes(floor):
    metric = floor["coordinate_system"]["unit"] == "m"
    for wall in floor["walls"]:
        yield footprint(wall["start"], wall["end"], wall.get("thickness_m") if metric else None)
    for door in floor["doors"]:
        if metric and door["clear_width_m"] is not None:
            for a, b in ((door["opening_start"], door["clear_start"]),
                         (door["clear_end"], door["opening_end"])):
                if math.dist(a, b) > 1e-8:
                    yield footprint(a, b, door.get("wall_thickness_m"))
