"""Teacher data is limited to the first calibration block."""

import json
import pickle

import numpy as np
import torch

from artic_gap.data.events import ANGLES, CENTERS, unit
from artic_gap.marl.env import ACC, DIM
from artic_gap.marl.train import net


def observation(g, k, tr, site, phi=0.0):
    p = g["p"][k]
    t = g["t"][k]
    r = (p - CENTERS[site]) @ unit(ANGLES[site][g["a"]])
    d = r - (12 if site == "rounD" else 4)
    x = [g["v"][k] / 15, (g["v"][k] - g["v"][max(0, k - 5)]) / 1.0, d / 35, 0.0, phi]
    other = []
    for a in tr.values():
        j = round(25 * (t - a["t"][0]))
        if j < 0 or j >= len(a["t"]) or a is g:
            continue
        rel = a["p"][j] - p
        if a["a"] == g["a"]:
            if rel @ unit(ANGLES[site][g["a"]]) < 0:
                x[3] += 0.2
        else:
            other.append((np.linalg.norm(rel) / 40, a["v"][j] / 15, float(a["L"] > 10), 0.0))
    for o in sorted(other)[:2]:
        x.extend(o)
    return x + [0.0] * (DIM - len(x))


def main():
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr = pickle.load(open("data/rounD.pkl", "rb"))
    _, demand = json.load(open("data/train.json"))
    inputs = []
    labels = []
    for d in demand:
        g = tr[d["id"]]
        if g["kind"] != "car":
            continue
        for k in range(5, len(g["t"]) - 5, 5):
            if 0 < d["time"] - g["t"][k] < 5:
                x = observation(g, k, tr, "rounD")
                if 0 < x[2] <= 1:
                    inputs.append(x)
                    labels.append(np.argmin(abs(ACC - (g["v"][k + 5] - g["v"][k]) * 5)))
    X = torch.tensor(inputs, dtype=torch.float32, device=device)
    y = torch.tensor(labels, device=device)
    for seed in [13, 29, 71]:
        torch.manual_seed(seed)
        m = net(DIM, 7).to(device)
        opt = torch.optim.Adam(m.parameters(), lr=0.002)
        for epoch in range(80):
            for idx in torch.randperm(len(X), device=device).split(512):
                loss = torch.nn.functional.cross_entropy(m(X[idx]), y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        print(seed, len(X), float(loss.detach()), device)
        torch.save(m.state_dict(), f"data/models/clone-{seed}.pt")


if __name__ == "__main__":
    main()
