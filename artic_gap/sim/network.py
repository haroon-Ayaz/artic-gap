"""Generate a priority ring or a minor-road junction from site configuration."""

import math
import subprocess
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

import yaml

from artic_gap.scenarios.contracts import Site


@lru_cache
def configuration(site: str) -> Site:
    return Site.model_validate(yaml.safe_load(Path(f"sites/{site}/site.yaml").read_text()))


def build(site):
    configuration.cache_clear()
    cfg = configuration(site).model_dump()
    root = Path("data/net") / site
    root.mkdir(exist_ok=True, parents=True)
    n, e = ET.Element("nodes"), ET.Element("edges")

    def node(name, x, y):
        ET.SubElement(n, "node", id=name, x=str(x), y=str(y), type="priority")

    def edge(name, a, b, priority, speed, shape=None, lanes=1):
        el = ET.SubElement(
            e,
            "edge",
            id=name,
            attrib={
                "from": a,
                "to": b,
                "priority": str(priority),
                "speed": str(speed),
                "numLanes": str(lanes),
            },
        )
        if shape:
            el.set("shape", shape)

    ring = cfg["radius"] > 0
    if not ring:
        node("J", 0, 0)
    angles = cfg["angles"]
    direction = -1 if cfg["left"] else 1

    def xy(a, r):
        return (math.cos(math.radians(a)) * r, math.sin(math.radians(a)) * r)

    for i, a in enumerate(angles):
        k = f"j{i}" if ring else "J"
        node(f"n{i}", *xy(a, cfg["length"]))
        if ring:
            node(k, *xy(a, cfg["radius"]))
            j = (i + direction) % len(angles)
            da = direction * ((direction * (angles[j] - a)) % 360)
            shape = " ".join("%f,%f" % xy(a + da * idx / 10, cfg["radius"]) for idx in range(11))
            edge(f"r{i}", k, f"j{j}", 4, cfg["circle_speed"], shape, cfg["lanes"])
        priority = 1 if ring or i == 1 else 3
        edge(f"i{i}", f"n{i}", k, priority, cfg["speed"])
        edge(f"o{i}", k, f"n{i}", priority, cfg["speed"])
    if ring:
        ET.SubElement(e, "roundabout", edges=" ".join(f"r{i}" for i in range(len(angles))))
    for xml, key in [(n, "nod"), (e, "edg")]:
        ET.ElementTree(xml).write(root / f"site.{key}.xml")
    subprocess.run(
        [
            "netconvert",
            "-n",
            str(root / "site.nod.xml"),
            "-e",
            str(root / "site.edg.xml"),
            "-o",
            str(root / "site.net.xml"),
            "--no-turnarounds",
            "--offset.disable-normalization",
            "true",
        ]
        + (["--lefthand"] if cfg["left"] else []),
        check=True,
    )


def path(site, a, b):
    out = [f"i{a}"]
    cfg = configuration(site)
    size = len(cfg.angles)
    if not 0 <= a < size or not 0 <= b < size or a == b:
        raise ValueError("Invalid arm pair")
    if cfg.radius:
        step = -1 if cfg.left else 1
        while a != b:
            out.append(f"r{a}")
            a = (a + step) % size
    return " ".join(out + [f"o{b}"])


if __name__ == "__main__":
    for f in Path("sites").glob("*/site.yaml"):
        build(f.parent.name)
