"""Illustrate controlled geometry using synthetic poses only."""

from pathlib import Path

import numpy as np

from artic_gap.metrics.geometry import ttc
from artic_gap.vehicles.artic import FR, bodies, box, unit


def figure():
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 445" font-family="system-ui,sans-serif"><rect width="1100" height="445" rx="15" fill="#0d202f"/>'
    ]

    def label(x, y, s, size=15, color="#eeeee8"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{s}</text>')

    label(38, 40, "Where the trailer goes", 25)
    label(
        38,
        67,
        "Synthetic verification    /    top-down view    /    dimensions in metres",
        15,
        "#b3cad7",
    )
    for j, angle in enumerate((-0.70, 0.52)):
        x = 330 + j * 540
        y = 240

        def polygon(shape, fill, stroke, dash=""):
            pts = " ".join(f"{x + 17 * a:.1f},{y - 17 * b:.1f}" for a, b in shape.exterior.coords)
            parts.append(
                f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="2" stroke-dasharray="{dash or "none"}"/>'
            )

        a, b = bodies(np.zeros(2), 0.0, angle)
        r = box(np.array([FR - 8.25, 0.0]), 0.0, 16.5, 2.5)
        p = np.array([0.575, 0.0]) - 7.7 * unit(angle)
        car = box(p, 0.0, 3.0, 1.8)
        assert np.isinf(ttc(r, [0, 0], car, [0, 0]))
        assert ttc(b, [0, 0], car, [0, 0]) == 0
        for u in range(-12, 7, 2):
            xx = x + 17 * u
            parts.append(f'<path d="M{xx} 88V360" stroke="#294050"/>')
        polygon(b, "#246c74", "#62dbcb")
        polygon(a, "#e8ece8", "#fff")
        polygon(r, "none", "#f7ba61", "7 5")
        polygon(car, "#ec7059", "#ffe0d6")
        label(
            x - 290,
            390,
            f"{abs(np.degrees(angle)):.0f}° bend   /   trailer contact, rigid box clear",
            16,
        )
    label(60, 424, "Dashed amber   rigid box", 14, "#f7ba61")
    label(345, 424, "Teal   trailer", 14, "#62dbcb")
    label(610, 424, "White   tractor", 14)
    label(866, 424, "Coral   test car", 14, "#ff9986")
    return "".join(parts) + "</svg>\n"


if __name__ == "__main__":
    Path("docs/geometry.svg").write_text(figure())
