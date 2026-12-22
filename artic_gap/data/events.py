"""Recording-level extraction. Distances in metres, time in seconds."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from numba import njit
from scipy.optimize import minimize
from scipy.special import ndtr

ROOT = Path("data")
SPLITS = yaml.safe_load(open("config/splits.yaml"))
CENTERS = {"rounD": np.array([115.7, -70.9]), "inD": np.array([133.0, -57.0])}
ANGLES = {"rounD": [10, 100, 185, 287], "inD": [24, 85, 210]}


def unit(angle):
    a = np.radians(angle)
    return np.array([np.cos(a), np.sin(a)])


def arm(site, p):
    return int(np.argmax((p - CENTERS[site]) @ np.stack([unit(a) for a in ANGLES[site]]).T))


@njit(cache=True)
def smooth(z):
    # Two axes share covariance and gains.
    n = len(z)
    dt = 0.04
    F = np.array([[1.0, dt, dt * dt / 2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
    q = np.array([dt**3 / 6, dt**2 / 2, dt])
    Q = 25 * np.outer(q, q)
    P = np.eye(3) * 10
    x = np.zeros((3, 2))
    x[0] = z[0]
    xs = np.empty((n, 3, 2))
    gains = np.empty((n, 3, 3))
    for i in range(n):
        pred = F @ P @ F.T + Q
        gains[i] = P @ F.T @ np.linalg.inv(pred)
        x = F @ x
        k = pred[:, 0] / (pred[0, 0] + 0.01)
        x += np.outer(k, z[i] - x[0])
        P = pred - np.outer(k, pred[0])
        xs[i] = x
    for i in range(n - 2, -1, -1):
        xs[i] += gains[i + 1] @ (xs[i + 1] - F @ xs[i])
    return xs


def validate(df, hz):
    import pandera.pandas as pa

    pa.DataFrameSchema(
        {
            "trackId": pa.Column(int),
            "frame": pa.Column(int),
            "class": pa.Column(
                str,
                pa.Check.isin(
                    [
                        "car",
                        "van",
                        "truck",
                        "truck_bus",
                        "bus",
                        "bicycle",
                        "pedestrian",
                        "motorcycle",
                        "trailer",
                    ]
                ),
            ),
        }
    ).validate(df)
    if hz != 25 or not df.groupby("trackId").frame.diff().dropna().eq(1).all():
        raise ValueError("non-contiguous 25 Hz recording")


def read(site, rid="00"):
    def csv(key):
        return pd.read_csv(ROOT / "raw" / site / f"{rid}_{key}.csv")

    m = csv("recordingMeta").iloc[0]
    meta = csv("tracksMeta")
    df = csv("tracks").merge(meta[["trackId", "class"]], validate="many_to_one")
    validate(df, m.frameRate)
    summary = dict(
        tracks=len(meta),
        classes=meta["class"].value_counts().to_dict(),
        long=int((meta.length >= 14).sum()),
        utm=[float(m.xUtmOrigin), float(m.yUtmOrigin)],
    )
    tracks = {}
    errors: dict[str, list[float]] = {}
    for i, d in df.groupby("trackId"):
        c = d["class"].iat[0]
        z = d[["xCenter", "yCenter"]].to_numpy().copy(order="C")
        x = smooth(z)
        v = np.linalg.norm(x[:, 1], axis=1)
        h = np.arctan2(x[:, 1, 1], x[:, 1, 0])
        h = (
            pd.Series(np.where(v > 0.8, h, np.nan))
            .ffill()
            .fillna(np.deg2rad(d.heading.iat[0]))
            .values
        )
        errors.setdefault(c, []).append(np.mean(np.sum((z - x[:, 0]) ** 2, axis=1)))
        if c not in ["truck_bus", "bus", "car", "van", "truck"]:
            continue
        tracks[int(i)] = dict(
            i=int(i),
            kind=c,
            p=x[:, 0],
            h=h,
            v=v,
            t=d.frame.to_numpy() / 25,
            L=float(d.length.iat[0]),
            W=float(d.width.iat[0]),
            a=arm(site, z[0]),
            b=arm(site, z[-1]),
        )
    summary["rms_m"] = {k: float(np.sqrt(np.mean(v))) for k, v in errors.items()}
    return tracks, summary


def gaps(arrival, entry, stream):
    # Stream tuples contain centre passage time, occupancy half-duration, type, speed.
    prev = arrival
    for t, d, c, v in sorted(stream):
        if t < arrival:
            continue
        end = t - d
        if t >= entry:
            yield max(0, end - prev), True, c, v, max(0, end - entry)
            break
        if end > prev:
            yield end - prev, False, c, v, None
        prev = max(prev, t + d)


def classify(c):
    return c if c in ("car", "van") else "HGV"


def extract(site, tracks, split):
    lo, hi = np.array(SPLITS[site][split]) / 25
    C = CENTERS[site]
    stream: dict[int, list[tuple]] = {}
    events = []
    demand = []
    for a, az in enumerate(ANGLES[site]):
        u = unit(az)
        side = unit(az + 90)
        gate = C + u * 11 + side * 3 if site == "rounD" else np.array([132.0, -54.0])
        stream[a] = []
        for g in tracks.values():
            if g["a"] == a:
                continue
            dist = np.linalg.norm(g["p"] - gate, axis=1)
            k = dist.argmin()
            if (
                dist[k] < 5.5
                and lo <= g["t"][k] <= hi
                and g["v"][k] > 1
                and (site == "inD" or np.dot([np.cos(g["h"][k]), np.sin(g["h"][k])], side) > 0.35)
            ):
                stream[a].append(
                    (g["t"][k], g["L"] / 2 / g["v"][k], classify(g["kind"]), g["v"][k])
                )
    for g in tracks.values():
        a = g["a"]
        if g["t"][0] < lo or g["t"][-1] > hi or a == g["b"]:
            continue
        u = unit(ANGLES[site][a])
        r = (g["p"] - C) @ u
        k = np.flatnonzero(r < (12 if site == "rounD" else 4))
        if len(k) == 0 or k[0] < 3:
            continue
        j = k[0]
        t = g["t"][j]
        demand.append(
            dict(
                id=g["i"],
                arm=a,
                exit=g["b"],
                time=float(t - lo),
                kind=g["kind"],
                start=float(g["t"][0] - lo),
                speed=float(g["v"][j]),
            )
        )
        if site == "inD" and a != 1:
            continue
        if g["kind"] != "car":
            continue
        first = np.flatnonzero(r < r[j] + 5)[0]
        arrival = g["t"][first]
        seq = list(gaps(arrival, t, stream[a]))
        if not seq or not seq[-1][1] or seq[-1][0] > 20:
            continue
        gap, _, c, v, pet = seq[-1]
        events.append(
            dict(
                id=g["i"],
                arm=a,
                t=t,
                gap=gap,
                cls=c,
                entry=g["v"][j],
                circ=v,
                pet=pet,
                forced=float(pet < 1),
                queued=bool(g["v"][first : j + 1].min() < 2),
                reject=[s[0] for s in seq[:-1]],
                start=arrival,
            )
        )
    events.sort(key=lambda e: e["t"])
    last: dict[int, float] = {}
    for e in events:
        p = last.get(e["arm"])
        e["headway"] = e["t"] - p if p is not None and e["queued"] and e["start"] <= p else None
        last[e["arm"]] = e["t"]
    return events, sorted(demand, key=lambda e: e["time"])


def critical(rows):
    pairs = [(max(e["reject"], default=0), e["gap"]) for e in rows]
    valid = np.array([(r, a) for r, a in pairs if 0 <= r < a])
    if not len(valid) or not any(valid[:, 0]):
        return None, None, len(valid)
    r, a = valid.T

    def nll(x):
        mu, s = x
        return -np.log(
            np.maximum(
                1e-14, ndtr((np.log(a) - mu) / s) - ndtr((np.log(np.maximum(r, 1e-9)) - mu) / s)
            )
        ).sum()

    fit = minimize(nll, [1, 0.5], bounds=[(-3, 3), (0.05, 2)])
    rejects = np.array([v for e in rows for v in e["reject"]])
    grid = np.unique(np.r_[a, rejects])
    diff = (
        np.searchsorted(np.sort(a), grid) / len(a)
        + np.searchsorted(np.sort(rejects), grid) / len(rejects)
        - 1
    )
    return float(np.exp(fit.x[0])), float(grid[np.abs(diff).argmin()]), len(valid)


def canonical_scenario(record: dict) -> str:
    """Remove sub-micrometre hardware variation before computing a scenario ID."""
    poses = [
        [i, kind, *(round(float(x), 6) or 0.0 for x in pose)] for i, kind, *pose in record["actors"]
    ]
    return yaml.safe_dump({**record, "actors": poses}, sort_keys=True)


def scenarios(site, tracks, split):
    lo, hi = SPLITS[site][split]
    out = ROOT / "scenarios" / split
    out.mkdir(parents=True, exist_ok=True)
    for g in tracks.values():
        if classify(g["kind"]) != "HGV":
            continue
        for j in range(0, len(g["t"]), 25):
            t = g["t"][j]
            if not lo <= round(t * 25) <= hi - 125:
                continue
            actors = []
            for h in tracks.values():
                k = round((t - h["t"][0]) * 25)
                if 0 <= k < len(h["p"]) and np.linalg.norm(h["p"][k] - g["p"][j]) < 25:
                    actors.append(
                        [h["i"], h["kind"], *h["p"][k].tolist(), float(h["v"][k]), float(h["h"][k])]
                    )
            if len(actors) >= 3:
                record = dict(
                    version=1,
                    site=site,
                    recording="00",
                    frames=[round(t * 25), round(t * 25) + 125],
                    actors=actors,
                    demand=len(actors),
                    seed=42,
                )
                s = canonical_scenario(record)
                (out / (hashlib.sha256(s.encode()).hexdigest() + ".yaml")).write_text(s)
                break


def main():
    import pickle

    inv = {}
    for site in SPLITS:
        tr, inv[site] = read(site)
        pickle.dump(tr, open(ROOT / (site + ".pkl"), "wb"))
        for sp in SPLITS[site]:
            scenarios(site, tr, sp)
            events, demand = extract(site, tr, sp)
            print(sp, len(demand), len(events), critical(events), flush=True)
            (ROOT / (sp + ".json")).write_text(json.dumps([events, demand]))
    Path("results/inventory.json").write_text(json.dumps(inv, indent=2))


if __name__ == "__main__":
    main()
