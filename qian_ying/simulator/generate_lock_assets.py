"""Regenerate the visible cylindrical lock core and rings with an open slot."""
from math import atan2, cos, inf, pi, sin
from pathlib import Path
from xml.etree import ElementTree as ET


HERE = Path(__file__).resolve().parent
# Match the approximate 22 x 6 mm collision channel in lock_fixture.xml.
HALF_WIDTH = 0.011
HALF_THICKNESS = 0.003


def add_hollow_mesh(assets, name, radius, half_height):
    # Include rays through the four slot corners so the opening is rectangular.
    angles = sorted({
        *(2 * pi * i / 24 for i in range(24)),
        *(atan2(y, x) % (2 * pi)
          for x in (-HALF_WIDTH, HALF_WIDTH)
          for y in (-HALF_THICKNESS, HALF_THICKNESS)),
    })
    outer, inner = [], []
    for angle in angles:
        x, y = cos(angle), sin(angle)
        outer.append((radius * x, radius * y))
        distance = min(
            HALF_WIDTH / abs(x) if abs(x) > 1e-9 else inf,
            HALF_THICKNESS / abs(y) if abs(y) > 1e-9 else inf,
        )
        inner.append((distance * x, distance * y))

    count = len(outer)
    vertices = [
        (x, y, z)
        for z in (-half_height, half_height)
        for ring in (outer, inner)
        for x, y in ring
    ]
    faces = []
    for a in range(count):
        b = (a + 1) % count
        # Connect outer wall, inner wall and both annular end faces.
        a_inner, b_inner = a + count, b + count
        a_top, b_top = a + 2 * count, b + 2 * count
        a_inner_top, b_inner_top = a + 3 * count, b + 3 * count
        faces.extend((
            (a, b, b_top), (a, b_top, a_top),
            (a_inner, a_inner_top, b_inner_top), (a_inner, b_inner_top, b_inner),
            (a, a_inner, b_inner), (a, b_inner, b),
            (a_top, b_top, b_inner_top), (a_top, b_inner_top, a_inner_top),
        ))
    ET.SubElement(
        assets, "mesh", name=name,
        vertex=" ".join(f"{v:.8g}" for point in vertices for v in point),
        face=" ".join(str(i) for face in faces for i in face),
    )


def main():
    assets = ET.Element("mujocoinclude")
    assets.append(ET.Comment("Visual core extrusions with a rectangular opening. No collision meshes."))
    add_hollow_mesh(assets, "lock_core_mesh", 0.0125, 0.030)
    add_hollow_mesh(assets, "lock_ring_mesh", 0.014, 0.004)
    ET.indent(assets, space="  ")
    (HERE / "assets/lock_meshes.xml").write_text(
        ET.tostring(assets, encoding="unicode") + "\n"
    )


if __name__ == "__main__":
    main()
