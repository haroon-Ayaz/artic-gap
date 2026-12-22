"""Three-second one-controlled-car replay against recorded neighbours."""

import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from artic_gap.data.events import CENTERS
from artic_gap.marl.env import ACC, Approach
from artic_gap.marl.evaluate import load_policy
from artic_gap.metrics.replay import bootstrap
from artic_gap.sim.network import path
from artic_gap.vehicles.artic import unit


def experiment(job):
    import libsumo as sim

    split, mode, seed = job
    torch.set_num_threads(1)
    site = "inD" if split == "transfer" else "rounD"
    tr = pickle.load(open("data/" + site + ".pkl", "rb"))
    rows = json.load(open(f"data/{split}.json"))[0]
    model = load_policy(mode, seed)
    env = Approach(split, mode, params={} if mode == "default" else None)
    v = sim.vehicle
    ade = []
    fde = []
    failures = 0
    for e in rows:
        g = tr[e["id"]]
        k = int(np.searchsorted(g["t"], e["t"] - 2))
        if k + 75 >= len(g["t"]) or e["t"] - g["t"][k] < 1.8:
            continue
        t0 = g["t"][k]
        neighbours = [a for a in tr.values() if a["t"][-1] >= t0 and a["t"][0] <= t0 + 3]
        env.reset(seed)
        # Clear scheduled traffic by replacing the run with a route-only file.
        env.close()
        file = Path(f"data/net/replay-{os.getpid()}.rou.xml")
        attrs = " ".join(f'{key}="{val}"' for key, val in env.params.items())
        file.write_text(f'<routes><vType id="driver" {attrs}/></routes>')
        sim.start(
            [
                "sumo",
                "-n",
                f"data/net/{site}/site.net.xml",
                "-r",
                str(file),
                "--step-length",
                ".2",
                "--seed",
                str(seed),
                "--no-step-log",
                "--no-warnings",
                "--xml-validation",
                "never",
                "--collision.action",
                "warn",
            ]
        )
        env.running = True
        ego = str(g["i"])
        err = []
        for n in range(16):
            live = set(v.getIDList())
            for q in neighbours:
                i = str(q["i"])
                j = round((t0 - q["t"][0]) * 25) + n * 5
                if not 0 <= j < len(q["v"]):
                    if i in live:
                        v.remove(i)
                    continue
                if i == ego and n > 0:
                    continue
                if i not in live:
                    route = f"r{i}_{n}"
                    arms = 3 if site == "inD" else 4
                    b = q["b"] if q["b"] != q["a"] else (q["a"] + 1) % arms
                    sim.route.add(route, path(site, q["a"], b).split())
                    v.add(i, route, typeID="driver")
                    v.setLength(i, q["L"])
                    v.setWidth(i, q["W"])
                    v.setSpeedMode(i, 0)
                h = q["h"][j]
                p = q["p"][j] - CENTERS[site] + q["L"] / 2 * unit(h)
                v.setSpeed(i, float(q["v"][j]))
                v.moveToXY(i, "", -1, *p, angle=90 - np.degrees(h), keepRoute=1, matchThreshold=200)
            sim.simulationStep()
            if ego not in v.getIDList():
                break
            if n == 0:
                v.setSpeedMode(ego, 31)
                v.setSpeed(ego, -1)
            else:
                h = np.deg2rad(90 - v.getAngle(ego))
                actual = np.asarray(v.getPosition(ego)) - g["L"] / 2 * unit(h) + CENTERS[site]
                err.append(float(np.linalg.norm(actual - g["p"][k + n * 5])))
            if model is not None:
                obs = env.observe()
                if ego in obs:
                    with torch.no_grad():
                        a = int(model(torch.from_numpy(obs[ego])).argmax())
                    v.setAcceleration(ego, float(ACC[a]), 0.2)
        env.close()
        if len(err) == 15:
            ade.append(float(np.mean(err)))
            fde.append(err[-1])
        else:
            failures += 1
    return dict(
        split=split,
        mode=mode,
        seed=seed,
        ade=bootstrap(ade),
        fde=bootstrap(fde),
        incomplete=failures,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    jobs = [
        (s, m, k)
        for s in ("test", "transfer")
        for m in ("default", "calibrated", "clone", "self", "svo")
        for k in (13, 29, 71)
    ]
    with ProcessPoolExecutor(int(os.getenv("WORKERS", "14"))) as pool:
        runs = list(pool.map(experiment, jobs))
    Path("results/log_replay.json").write_text(json.dumps(runs, indent=1))
