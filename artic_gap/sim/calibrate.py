"""Parallel SUMO calibration on training demand. One simulator per process."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import optuna
from scipy.stats import wasserstein_distance as w1

from artic_gap.data.events import classify, critical, gaps
from artic_gap.sim.network import path


def input_file(split, params, seed, scale=1, extra=()):
    site = "inD" if split == "transfer" else "rounD"
    events, demand = json.load(open(f"data/{split}.json"))
    p = Path(f"data/net/run-{os.getpid()}.rou.xml")
    args = " ".join(f'{k}="{v}"' for k, v in params.items())
    with p.open("w") as f:
        print(
            f'<routes><vType id="car" {args}/><vType id="heavy" vClass="truck" length="16.5" width="2.5" maxSpeed="12" accel="1.5" {args}/>',
            file=f,
        )
        for d in sorted(demand + list(extra), key=lambda d: d["start"]):
            typ = "heavy" if classify(d["kind"]) == "HGV" else "car"
            edges = path(site, d["arm"], d["exit"])
            print(
                f'<vehicle id="{d["id"]}" type="{typ}" depart="{d["start"] / scale:.2f}" departSpeed="max"><route edges="{edges}"/></vehicle>',
                file=f,
            )
        print("</routes>", file=f)
    return (
        [
            "sumo",
            "-n",
            f"data/net/{site}/site.net.xml",
            "-r",
            str(p),
            "--step-length",
            "0.2",
            "--seed",
            str(seed),
            "--no-step-log",
            "--no-warnings",
            "--xml-validation",
            "never",
            "--collision.action",
            "warn",
        ],
        events,
        demand,
    )


def measure(pair):
    import libsumo as sim

    params, seed, split = pair
    cmd, real, demand = input_file(split, params, seed)
    sim.start(cmd)
    try:
        history: dict[str, list] = {}
        stream: dict[int, list[tuple]] = {i: [] for i in range(4)}
        cars = []
        for tick in range(int((demand[-1]["time"] + 25) * 5)):
            sim.simulationStep()
            t = (tick + 1) * 0.2
            for i in sim.vehicle.getIDList():
                edge = sim.vehicle.getRoadID(i)
                if not edge or edge.startswith(":"):
                    continue
                v = sim.vehicle.getSpeed(i)
                if i not in history:
                    history[i] = [edge, None, False]
                prev, arr, queued = history[i]
                if edge.startswith("i"):
                    if (
                        arr is None
                        and sim.lane.getLength(edge + "_0") - sim.vehicle.getLanePosition(i) < 6
                    ):
                        arr = t
                    queued |= v < 2
                elif edge != prev:
                    c = "HGV" if sim.vehicle.getTypeID(i) == "heavy" else "car"
                    if prev.startswith("i"):
                        a = int(prev[1])
                        if c == "car" and (split != "transfer" or a == 1):
                            cars.append((a, t, v, arr if arr is not None else t - 0.6, queued))
                        if split == "transfer" and a != 1:
                            stream[1].append((t, sim.vehicle.getLength(i) / 2 / max(v, 1), c, v))
                    if prev.startswith("r"):
                        stream[(int(prev[1]) + 1) % 4].append(
                            (t, sim.vehicle.getLength(i) / 2 / max(v, 1), c, v)
                        )
                history[i] = [edge, arr, queued]
    finally:
        sim.close()
    rows = []
    last: dict[int, float] = {}
    for a, t, v, arr, q in cars:
        seq = list(gaps(arr, t, stream[a]))
        if seq and seq[-1][1] and seq[-1][0] <= 20:
            gap, _, c, s, pet = seq[-1]
            rows.append(
                dict(
                    arm=a,
                    t=t,
                    entry=v,
                    gap=gap,
                    circ=s,
                    forced=float(pet < 1),
                    reject=[x[0] for x in seq[:-1]],
                    headway=t - last[a] if q and a in last and arr <= last[a] else None,
                )
            )
        last[a] = t
    if not rows:
        return 100.0, {}

    def vals(d, k):
        return [e[k] for e in d if e[k] is not None]

    errors = {k: w1(vals(rows, k), vals(real, k)) for k in ("gap", "entry", "circ", "forced")}
    errors["headway"] = (
        w1(vals(rows, "headway"), vals(real, "headway"))
        if vals(rows, "headway") and vals(real, "headway")
        else None
    )
    x, y = critical(rows)[0], critical(real)[0]
    errors["critical_gap"] = abs(x - y) if x and y else None
    return sum(v if v is not None else 2 for v in errors.values()) + 4 * errors["forced"], errors


def main():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=43, constant_liar=True))
    history: list[dict] = []
    with ProcessPoolExecutor(max_workers=int(os.getenv("WORKERS", "15"))) as pool:
        for batch in range(26):
            trials = [study.ask() for _ in range(8)]
            for t in trials:
                for k, a, b in [
                    ("jmTimegapMinor", 0.5, 4.0),
                    ("impatience", 0.0, 0.95),
                    ("jmIgnoreFoeProb", 0.0, 0.12),
                    ("jmIgnoreFoeSpeed", 1.0, 10.0),
                    ("tau", 0.7, 1.8),
                    ("speedFactor", 0.75, 1.2),
                ]:
                    t.suggest_float(k, a, b)
            results = list(
                pool.map(measure, [(t.params, s, "train") for t in trials for s in [13, 29, 71]])
            )
            for i, t in enumerate(trials):
                scores = [v[0] for v in results[3 * i : 3 * i + 3]]
                study.tell(t, np.mean(scores))
                history.append(dict(params=t.params, scores=scores))
            print(len(history), study.best_value, flush=True)
            Path("data/trials.json").write_text(json.dumps(history))
        params = study.best_params
        summary = {"params": params, "trials": len(history)}
        for split in ["train", "test", "transfer"]:
            for name, p in [("default", {}), ("calibrated", params)]:
                summary[split + "_" + name] = list(
                    pool.map(measure, [(p, s, split) for s in (13, 29, 71)])
                )
        Path("results/calibration.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
