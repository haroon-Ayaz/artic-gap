"""Paired, fixed-trajectory counterfactual. No claim of trailer ground truth."""

import json
import pickle
from pathlib import Path

import numpy as np
import shapely as sh
from scipy.spatial import cKDTree

from artic_gap.metrics.geometry import drac, pet, ttc
from artic_gap.vehicles.artic import FR, B, D, L, bodies, box, follow, unit


def interval(polygon, zone, t, k):
    lo = hi = k
    while lo > 0 and polygon[lo - 1].intersects(zone):
        lo -= 1
    while hi + 1 < len(t) and polygon[hi + 1].intersects(zone):
        hi += 1
    return t[lo], t[hi]


def bootstrap(x, seed=39):
    if len(x) == 0:
        return None
    x = np.asarray(x)
    means = np.random.default_rng(seed).choice(x, (1000, len(x))).mean(1)
    return dict(n=len(x), mean=float(np.mean(x)), ci=np.percentile(means, [2.5, 97.5]).tolist())


def replay(site):
    tracks = pickle.load(open(f"data/{site}.pkl", "rb"))
    outcomes = []
    examples = []
    for g in tracks.values():
        if g["L"] < 14 or g["kind"] == "bus":
            continue
        p, h, t = g["p"], g["h"], g["t"]
        # Align both design vehicles at the same nose.
        rear = p + (8.25 - FR) * unit(h)
        b = follow(rear, h)
        tractor, trailer = bodies(rear, h, b)
        rigid = box(p, h, 16.5, 2.5)
        observed = box(p, h, g["L"], g["W"])
        art = sh.union(tractor, trailer)

        def sweep(a):
            return sh.union_all(a)

        ref, model = sweep(observed), sweep(art)
        axle = rear + D * unit(h) - B * unit(b)
        offset = cKDTree(rear + L * unit(h)).query(axle)[0]
        valid = np.cumsum(np.r_[0, np.linalg.norm(np.diff(rear, axis=0), axis=1)]) > 12
        row = dict(
            iou=ref.intersection(model).area / ref.union(model).area,
            max_offset=float(offset[valid].max()) if valid.any() else None,
            rigid=0,
            artic=0,
            only_artic=0,
            only_rigid=0,
            pairs=0,
            pet_rigid=0,
            pet_artic=0,
            min_sep=None,
            max_drac=0.0,
        )
        for o in tracks.values():
            if g["i"] == o["i"] or (o["L"] >= 14 and o["kind"] != "bus" and o["i"] < g["i"]):
                continue
            i0 = max(0, round((o["t"][0] - t[0]) * 25))
            j0 = max(0, round((t[0] - o["t"][0]) * 25))
            n = min(len(t) - i0, len(o["t"]) - j0)
            if n <= 0:
                continue
            near = np.where(np.linalg.norm(p[i0 : i0 + n] - o["p"][j0 : j0 + n], axis=1) < 40)[0]
            if not len(near):
                continue
            row["pairs"] += 1
            car = box(o["p"], o["h"], o["L"], o["W"])
            minima = [np.inf, np.inf]
            sep = [np.inf, np.inf]
            for k in near:
                i, j = i0 + k, j0 + k
                v, w = g["v"][i] * unit(h[i]), o["v"][j] * unit(o["h"][j])
                for idx, body in enumerate([rigid[i], art[i]]):
                    d = body.distance(car[j])
                    if d < sep[idx]:
                        sep[idx] = d
                    z = (
                        ttc(body, v, car[j], w)
                        if idx == 0
                        else min(ttc(a, v, car[j], w) for a in [tractor[i], trailer[i]])
                    )
                    if z < minima[idx]:
                        minima[idx] = z
                        if idx == 1:
                            example = [rigid[i], tractor[i], trailer[i], car[j]]
                    if idx == 1 and d > 0.1:
                        dp = o["p"][j] - p[i]
                        row["max_drac"] = max(
                            row["max_drac"],
                            float(drac((v - w) @ dp / max(np.linalg.norm(dp), 0.1), d)),
                        )
            for idx, key in enumerate(["rigid", "artic"]):
                row[key] += int(minima[idx] <= 1.5)
                # PET on the common swept area, using actual occupancy frames.
                body = [rigid, art][idx]
                zone = sh.intersection(sweep(body[near + i0]), sweep(car[near + j0]))
                if not zone.is_empty:
                    # Localise to a shared patch instead of treating an entire shared lane as one point.
                    patch = zone.representative_point().buffer(0.25)
                    ix = np.where(sh.intersects(body, patch))[0]
                    jx = np.where(sh.intersects(car, patch))[0]
                    if len(ix) and len(jx):
                        row["pet_" + key] += int(
                            pet((t[ix[0]], t[ix[-1]]), (o["t"][jx[0]], o["t"][jx[-1]])) <= 5
                        )
            row["min_sep"] = min(sep[1], row["min_sep"] if row["min_sep"] is not None else np.inf)
            row["only_rigid"] += int(minima[0] <= 1.5 < minima[1])
            if minima[1] <= 1.5 < minima[0]:
                row["only_artic"] += 1
                examples.append((example, minima))
        outcomes.append(row)
    Path(f"data/{site}-details.json").write_text(json.dumps(outcomes))
    if examples:
        pickle.dump(examples, open(f"data/{site}-examples.pkl", "wb"))
    return {k: bootstrap([r[k] for r in outcomes if r[k] is not None]) for k in outcomes[0]} | {
        "counts": {
            k: sum(r[k] for r in outcomes)
            for k in (
                "pairs",
                "rigid",
                "artic",
                "only_artic",
                "only_rigid",
                "pet_rigid",
                "pet_artic",
            )
        }
    }


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    sites = ["rounD", "inD"]
    with ProcessPoolExecutor(2) as pool:
        out = dict(zip(sites, pool.map(replay, sites)))
    Path("results/replay.json").write_text(json.dumps(out, indent=2))
