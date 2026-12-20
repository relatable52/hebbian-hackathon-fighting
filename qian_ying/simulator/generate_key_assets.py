"""Generate a grasping-model key from the photographed silhouette.

The generated MJCF assets use metres. Shapely is only required to regenerate
them; the simulator loads the generated assets directly.
"""
from pathlib import Path
from collections import Counter
from xml.etree import ElementTree as ET

from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import triangulate


HERE = Path(__file__).resolve().parent

# Approximate dimensions agreed for the practice key: 90 x 37 x 4 mm.
# The bow is on the negative X side; the blade points along positive X.
OUTLINE_MM = [
    (-45, -8), (-43, -14), (-39, -17.3), (-36, -18.5), (-26, -18.5),
    (-22, -17.5), (-20, -14), (-16, -7), (-13, -5.5), (40, -5.5),
    (45, -1), (40, 3), (39, 3), (39, 5), (34, 10.1), (32.5, 10.6),
    (27, 5), (27, 3), (25, 3), (25, 5), (19.5, 11.3), (18, 11.8),
    (12, 5), (12, 3), (10, 3), (10, 5), (4, 12.5), (2.5, 13),
    (1, 12.5), (-5, 5), (-5, 3), (-11, 3), (-12, 5.4), (-16, 5.4),
    (-20, 14.5), (-23, 17.7), (-27, 18.5), (-36, 18.5), (-39.5, 17.3),
    (-43, 13.5), (-45, 7),
]
HALF_THICKNESS_MM = 2.0
HOLE_CENTER_MM = (-37, 0)
HOLE_RADIUS_MM = 4.2


def polygon(*, collision=False):
    outer = Polygon(OUTLINE_MM)
    if collision:
        outer = outer.simplify(0.5)
    hole = Point(*HOLE_CENTER_MM).buffer(HOLE_RADIUS_MM, resolution=3 if collision else 8)
    return orient(Polygon(outer.exterior.coords, [hole.exterior.coords]), sign=1)


def convex_parts(shape):
    """Intersect a Delaunay tiling with the outline, preserving the hole."""
    parts = []
    for triangle in triangulate(shape):
        clipped = triangle.intersection(shape)
        if clipped.geom_type == "Polygon":
            parts.append(orient(clipped, sign=1))
        elif hasattr(clipped, "geoms"):
            parts.extend(orient(p, sign=1) for p in clipped.geoms if p.geom_type == "Polygon")
    if abs(sum(part.area for part in parts) - shape.area) > 1e-5:
        raise RuntimeError("Key decomposition did not cover the full outline")
    if any(part.interiors or abs(part.convex_hull.area - part.area) > 1e-5 for part in parts):
        raise RuntimeError("Key decomposition contains a nonconvex part")
    return parts


def merge_convex(parts):
    """Reduce the number of collision shapes by merging adjacent convex tiles."""
    while True:
        pair = None
        for i, first in enumerate(parts):
            for j in range(i + 1, len(parts)):
                union = first.union(parts[j])
                if (union.geom_type == "Polygon" and not union.interiors
                        and abs(union.convex_hull.area - union.area) < 1e-6):
                    pair = (i, j, orient(union, sign=1))
                    break
            if pair:
                break
        if pair is None:
            return parts
        i, j, merged = pair
        parts[i] = merged
        del parts[j]


def extrude(parts):
    """Make a closed, triangulated extrusion with shared top/bottom vertices."""
    vertices, faces = [], []
    index = {}
    edges = Counter()
    edge_directions = {}

    def vid(point, upper):
        x, y = point
        vertex = (round(x, 7), round(y, 7), HALF_THICKNESS_MM if upper else -HALF_THICKNESS_MM)
        if vertex not in index:
            index[vertex] = len(vertices)
            vertices.append(tuple(value * 0.001 for value in vertex))
        return index[vertex]

    for part in parts:
        # Convex polygons can be triangulated as a fan from an interior point.
        points = list(part.exterior.coords)[:-1]
        centre = tuple(part.centroid.coords[0])
        for a, b in zip(points, points[1:] + points[:1]):
            at, bt = vid(a, True), vid(b, True)
            ab, bb = vid(a, False), vid(b, False)
            if at == bt:
                continue
            faces.append((vid(centre, True), at, bt))
            faces.append((vid(centre, False), bb, ab))
            edge = tuple(sorted((at, bt)))
            edges[edge] += 1
            edge_directions[edge] = (ab, bb, bt, at)

    for edge, count in edges.items():
        if count == 1:
            ab, bb, bt, at = edge_directions[edge]
            faces.extend(((ab, bb, bt), (ab, bt, at)))
        elif count != 2:
            raise RuntimeError("Unexpected mesh edge incidence")

    mesh_edges = Counter(tuple(sorted((a, b))) for face in faces
                         for a, b in zip(face, face[1:] + face[:1]))
    if set(mesh_edges.values()) != {2}:
        raise RuntimeError("Key extrusion is not watertight")
    return vertices, faces


def add_mesh(assets, name, parts):
    vertices, faces = extrude(parts)
    ET.SubElement(assets, "mesh", name=name,
                  vertex=" ".join(f"{v:.9g}" for point in vertices for v in point),
                  face=" ".join(str(v) for face in faces for v in face))


def write_xml(root, path):
    ET.indent(root, space="  ")
    path.write_text(ET.tostring(root, encoding="unicode") + "\n")


def main():
    assets = ET.Element("mujocoinclude")
    body = ET.Element("mujocoinclude")
    add_mesh(assets, "practice_key_visual", convex_parts(polygon()))
    ET.SubElement(body, "geom", name="key_visual", type="mesh", mesh="practice_key_visual",
                  material="key_silver", contype="0", conaffinity="0", mass="0")
    parts = merge_convex(convex_parts(polygon(collision=True)))
    for i, part in enumerate(parts):
        name = f"key_collision_{i:02d}"
        add_mesh(assets, name, [part])
        ET.SubElement(body, "geom", name=name, type="mesh", mesh=name, group="3",
                      rgba="0 0 0 0", density="1200", friction="0.55 0.005 0.0001",
                      condim="3", solref="0.006 1")
    write_xml(assets, HERE / "assets/key_meshes.xml")
    write_xml(body, HERE / "assets/key_geoms.xml")
    print(f"Generated key visual mesh and {len(parts)} convex collision meshes.")


if __name__ == "__main__":
    main()
