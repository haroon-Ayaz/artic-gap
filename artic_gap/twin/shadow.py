"""ZeroMQ replay at 25 Hz with a side-by-side, non-interacting virtual artic."""

import json
import pickle
from pathlib import Path
from threading import Thread
from time import perf_counter, sleep

import numpy as np
import shapely as sh
import zmq

from artic_gap.data.events import CENTERS
from artic_gap.metrics.geometry import ttc
from artic_gap.vehicles.artic import advance, bodies, box, pursue, unit


def publish(ctx, frames, realtime):
    pub = ctx.socket(zmq.XPUB)
    pub.bind("inproc://trajectory")
    pub.recv()
    start = perf_counter()
    for k, frame in enumerate(frames):
        if realtime:
            sleep(max(0, start + k / 25 - perf_counter()))
        pub.send_json(frame)
    pub.close()


def measure(frames, realtime=False):
    try:
        import libsumo as sim
    except ImportError:
        import traci as sim
    sim.start(
        [
            "sumo",
            "-n",
            "data/net/rounD/site.net.xml",
            "--step-length",
            ".04",
            "--no-step-log",
            "--no-warnings",
            "--collision.action",
            "none",
            "--xml-validation",
            "never",
        ]
    )
    sim.route.add("approach", ["i0", "r0", "r1", "o2"])
    ctx = zmq.Context()
    th = Thread(target=publish, args=(ctx, frames, realtime), daemon=True)
    th.start()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.connect("inproc://trajectory")
    prev: set[str] = set()
    timing = []
    counts = []
    conflicts = set()
    path = np.array(
        [p for edge in ["i0", "r0", "r1", "o2"] for p in sim.lane.getShape(edge + "_0")]
    )
    x, y = path[0]
    h = b = np.arctan2(*(path[1] - path[0])[::-1])
    speed = 4.0
    steer = 0.0
    cursor = 0
    start = perf_counter()
    for k in range(len(frames)):
        from typing import cast

        frame = cast(list[list], sub.recv_json())
        a = perf_counter()
        now = {row[0] for row in frame}
        live = set(sim.vehicle.getIDList())
        for i in (prev - now) & live:
            sim.vehicle.remove(i)
        for i, p, yaw, v, length, w in frame:
            if i not in live:
                sim.vehicle.add(i, "approach")
                sim.vehicle.setLength(i, length)
                sim.vehicle.setWidth(i, w)
                sim.vehicle.setSpeedMode(i, 0)
            sim.vehicle.setSpeed(i, v)
            sim.vehicle.moveToXY(
                i, "", -1, *p, angle=90 - np.degrees(yaw), keepRoute=2, matchThreshold=200
            )
        sim.simulationStep()
        prev = now
        x, y, h, b = advance(x, y, h, b, speed, steer, 0.04)
        c = perf_counter()
        center = np.array([x, y])
        cursor += np.linalg.norm(path[cursor:] - center, axis=1).argmin()
        steer = pursue(x, y, h, speed, steer, 0.04, path[cursor:])
        d = perf_counter()
        actor = bodies(center, h, b)
        polys = [
            box(np.array(p) - length / 2 * unit(yaw), yaw, length, w)
            for i, p, yaw, v, length, w in frame
        ]
        tree = sh.STRtree(polys)
        risk = 5.0
        for j in tree.query(sh.Point(x, y).buffer(40)):
            i, p, yaw, v, length, w = frame[j]
            z = min(ttc(body, speed * unit(h), polys[j], v * unit(yaw)) for body in actor)
            if z <= 1.5:
                conflicts.add(i)
            risk = min(risk, z)
        speed = max(
            0.0, min(6.0, speed + (-0.16 if risk < 3.5 or cursor == len(path) - 1 else 0.04))
        )
        e = perf_counter()
        timing.append([c - a, d - c, e - d, e - a])
        counts.append(len(frame))
    elapsed = perf_counter() - start
    sim.close()
    th.join()
    sub.close()
    ctx.term()
    return dict(
        frames=len(frames),
        seconds=elapsed,
        rtf=len(frames) / 25 / elapsed,
        peak=max(counts),
        conflicts=len(conflicts),
        late=int(sum(t[-1] > 0.04 for t in timing)),
        ms=dict(
            zip(
                ["sync_physics", "policy", "geometry", "total"],
                np.percentile(np.array(timing) * 1000, [50, 95], axis=0).T.tolist(),
            )
        ),
    )


def replay():
    tracks = pickle.load(open("data/rounD.pkl", "rb"))
    frames: list[list[list]] = [[] for _ in range(25717)]
    for i, g in tracks.items():
        for t, p, yaw, v in zip(g["t"], g["p"], g["h"], g["v"]):
            front = p - CENTERS["rounD"] + g["L"] / 2 * unit(yaw)
            frames[round(t * 25)].append([str(i), front.tolist(), yaw, v, g["L"], g["W"]])
    j = int(np.argmax(np.convolve(list(map(len, frames)), np.ones(1500), "valid")))
    advance(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.04)
    pursue(0.0, 0.0, 0.0, 1.0, 0.0, 0.04, np.ones((2, 2)))
    measure(frames[j : j + 5])
    out = {}
    for m in (1, 2, 4, 8, 16, 32, 64):
        stress = [
            [
                [i + "-" + str(n), [p[0] + n * 0.1, p[1]], h, v, length, w]
                for n in range(m)
                for i, p, h, v, length, w in f
            ]
            for f in frames[j : j + 150]
        ]
        out[str(m)] = measure(stress)
        print(m, out[str(m)]["rtf"], flush=True)
        if out[str(m)]["rtf"] < 1:
            break
    out["live"] = measure(frames[j : j + 1500], True)
    Path("results/shadow.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    replay()
