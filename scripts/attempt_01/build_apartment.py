"""Build a metre-scale, Z-up apartment USDA from the verified 2D route case."""

import argparse
import json
import math
from pathlib import Path
from textwrap import indent

from floorplan import load_floor, wall_shapes
from motion import DEFAULT_ROUTE, WALL_HEIGHT, read_route
from project_paths import DATA_DIR, USD_DIR


FLOOR_COLOR = (0.78, 0.82, 0.83)
WALL_COLOR = (0.32, 0.41, 0.48)
ROUTE_COLOR = (0.92, 0.43, 0.10)
DOOR_COLOR = (0.12, 0.56, 0.55)


def world_xy(plan_point):
    x, y = plan_point
    return (x, -y)


def vector(values):
    return "(" + ", ".join(f"{value:.9g}" for value in values) + ")"


def array(values):
    return "[" + ", ".join(values) + "]"


def mesh(name, vertices, faces, color, *, collision=False, properties=()):
    header = f'def Mesh "{name}"'
    if collision:
        header += '\n(\n    prepend apiSchemas = ["PhysicsCollisionAPI"]\n)'
    axes = list(zip(*vertices))
    lines = [
        f"float3[] extent = {array((vector(map(min, axes)), vector(map(max, axes))))}",
        f"point3f[] points = {array(map(vector, vertices))}",
        f"int[] faceVertexCounts = {array(str(len(face)) for face in faces)}",
        f"int[] faceVertexIndices = {array(str(index) for face in faces for index in face)}",
        'uniform token subdivisionScheme = "none"',
        f"color3f[] primvars:displayColor = [{vector(color)}]",
        *properties,
    ]
    return header + "\n{\n" + indent("\n".join(lines), "    ") + "\n}"


def prism(name, polygon, bottom, top, color, *, properties=()):
    indices = list(range(len(polygon)))
    edges = list(zip(indices, indices[1:] + indices[:1]))
    twice_area = sum(polygon[i][0] * polygon[j][1] - polygon[j][0] * polygon[i][1] for i, j in edges)
    if twice_area < 0:
        polygon = list(reversed(polygon))
    count = len(polygon)
    vertices = [(x, y, z) for z in (bottom, top) for x, y in polygon]
    faces = [tuple(reversed(indices)), tuple(i + count for i in indices)]
    faces.extend((i, j, j + count, i + count) for i, j in edges)
    return mesh(name, vertices, faces, color, collision=True, properties=properties)


def group(schema, name, children):
    body = indent("\n\n".join(children), "    ")
    return f'def {schema} "{name}"\n{{\n{body}\n}}'


def walls_with_ids(floor):
    for group_name in ("walls", "doors"):
        for source in floor[group_name]:
            section = {"coordinate_system": floor["coordinate_system"], "walls": [], "doors": []}
            section[group_name] = [source]
            for outline in wall_shapes(section):
                if len(outline) < 3:
                    raise ValueError(f"Missing wall thickness for {source['id']}")
                yield source["id"], tuple(map(world_xy, outline))


def strip(start, end, half_width):
    dx, dy = end[0] - start[0], end[1] - start[1]
    scale = half_width / math.hypot(dx, dy)
    nx, ny = -dy * scale, dx * scale
    ax, ay = start
    bx, by = end
    return [(ax - nx, ay - ny), (bx - nx, by - ny), (bx + nx, by + ny), (ax + nx, ay + ny)]


def disk(center, radius):
    x, y = center
    angles = [math.tau * i / 24 for i in range(24)]
    return [(x + radius * math.cos(angle), y + radius * math.sin(angle)) for angle in angles]


def flat_mesh(name, polygons, z, color, *, properties=()):
    vertices = []
    faces = []
    for polygon in polygons:
        offset = len(vertices)
        vertices.extend((x, y, z) for x, y in polygon)
        faces.append(tuple(range(offset, len(vertices))))
    return mesh(name, vertices, faces, color, properties=properties)


def route_geometry(route, doors):
    strips = [strip(a, b, 0.045) for a, b in zip(route, route[1:]) if a != b]
    strips.extend(disk(location, 0.045) for location in route[1:-1])
    children = [
        flat_mesh("Centerline", strips, 0.012, ROUTE_COLOR),
        flat_mesh("Start", [disk(route[0], 0.18)], 0.016, ROUTE_COLOR),
        flat_mesh("Goal", [disk(route[-1], 0.18)], 0.016, (0.09, 0.51, 0.38)),
    ]
    for door in (door for door in doors if door["id"] in {"d01", "d02"}):
        start, end = (world_xy(door[key]) for key in ("clear_start", "clear_end"))
        width = door["clear_width_m"]
        children.append(flat_mesh(
            door["id"], [strip(start, end, 0.08)], 0.006, DOOR_COLOR,
            properties=(f"custom float floorplan:clearWidth = {width}",),
        ))
    return group("Xform", "Route", children)


def build(floor_path, waypoints_path, output_path):
    floor = load_floor(floor_path)
    if floor["coordinate_system"]["unit"] != "m":
        raise ValueError("The floor plan must use metre coordinates.")
    poses, _, _ = read_route(waypoints_path)
    route = [pose[:2] for pose in poses]
    if len(set(route)) < 2:
        raise ValueError("The route must have at least two distinct locations.")

    outlines = list(walls_with_ids(floor))
    coordinates = route + [vertex for _, polygon in outlines for vertex in polygon]
    xs, ys = zip(*coordinates)
    left, right = min(xs) - 1, max(xs) + 1
    lower, upper = min(ys) - 1, max(ys) + 1
    floor_prim = prism(
        "Floor", [(left, lower), (right, lower), (right, upper), (left, upper)],
        -0.12, 0, FLOOR_COLOR,
    )
    wall_prims = [
        prism(
            f"Wall_{index:03d}", outline, 0, WALL_HEIGHT, WALL_COLOR,
            properties=(f"custom string floorplan:sourceId = {json.dumps(source_id)}",),
        )
        for index, (source_id, outline) in enumerate(outlines)
    ]
    apartment = group("Xform", "Apartment", [
        floor_prim, group("Scope", "Walls", wall_prims), route_geometry(route, floor["doors"]),
    ])
    header = '#usda 1.0\n(\n    defaultPrim = "World"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n\n'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(header + group("Xform", "World", [apartment]) + "\n", encoding="utf-8")
    print(f"Wrote {output_path} ({len(outlines)} wall and jamb meshes, {len(route)} route positions)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--floor", type=Path, default=DATA_DIR / "floorplan.json")
    parser.add_argument("--waypoints", type=Path, default=DEFAULT_ROUTE)
    parser.add_argument("--output", type=Path, default=USD_DIR / "apartment.usda")
    args = parser.parse_args()
    build(args.floor, args.waypoints, args.output)


if __name__ == "__main__":
    main()
