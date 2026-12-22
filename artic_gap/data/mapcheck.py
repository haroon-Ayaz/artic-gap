"""Map quality and local, configurable geometric zones."""

import json
import pickle
from pathlib import Path

import numpy as np
import sumolib
import yaml
from shapely.geometry import LineString, Point, mapping

from artic_gap.data.events import CENTERS, unit
from artic_gap.sim.network import path


def check(site):
    cfg = yaml.safe_load(Path(f"sites/{site}/site.yaml").read_text())
    net = sumolib.net.readNet(f"data/net/{site}/site.net.xml", withInternal=True)
    zones = {}
    for i, a in enumerate(cfg["angles"]):
        for edge in ("i", "o", "r"):
            if edge == "r" and not cfg["radius"]:
                continue
            line = LineString(net.getEdge(edge + str(i)).getShape())
            zones[edge + str(i)] = mapping(line.buffer(1.6 * cfg["lanes"], cap_style="flat"))
        p = unit(a) * (12 if cfg["radius"] else 4)
        zones[f"gate{i}"] = mapping(LineString([p + unit(a + 90) * 6, p - unit(a + 90) * 6]))
    if cfg["radius"]:
        zones["apron"] = mapping(Point(0, 0).buffer(7.9).difference(Point(0, 0).buffer(5)))
    Path(f"data/net/{site}/zones.json").write_text(json.dumps(zones))
    tr = pickle.load(open(f"data/{site}.pkl", "rb"))
    deviations = []
    for g in tr.values():
        if g["a"] == g["b"]:
            continue
        route = path(site, g["a"], g["b"]).split()
        line = LineString([p for e in route for p in net.getEdge(e).getShape()])
        for p in g["p"][::5] - CENTERS[site]:
            if np.linalg.norm(p) < cfg["length"] - 3:
                deviations.append(line.distance(Point(p)))
    return {"n": len(deviations), "rms_m": float(np.sqrt(np.mean(np.square(deviations))))}


if __name__ == "__main__":
    Path("results/map.json").write_text(json.dumps({s: check(s) for s in CENTERS}, indent=2))
