import json
from pathlib import Path

import numpy as np
import yaml

R = yaml.safe_load(Path("config/reward.yaml").read_text())


def social(x, y, phi):
    return x * np.cos(phi) + y * np.sin(phi)


def choice(g):
    # Counterfactual normalised progress minus exposure cost for entering vs waiting.
    return R["progress"] * 0.5 + R["time"] - R["near"] * np.clip((3 - g) / 3, 0, 1), -R[
        "near"
    ] * np.exp(-g / 3)


def infer(rows):
    phi = np.linspace(0, np.pi / 2, 91)
    angles = []
    for e in rows:
        g = np.array([*e["reject"], e["gap"]])[:, None]
        own, others = choice(g)
        logits = 4 * social(own, others, phi)
        ll = logits[-1] - np.logaddexp(0, logits).sum(0)
        angles.append(int(ll.argmax()))
    return angles


if __name__ == "__main__":
    rows = json.load(open("data/train.json"))[0]
    angles = infer(rows)
    Path("results/svo.json").write_text(
        json.dumps(
            dict(
                histogram=np.bincount(angles, minlength=91).tolist(),
                n=len(rows),
                rejected_gaps=sum(len(e["reject"]) for e in rows),
                with_rejection=sum(bool(e["reject"]) for e in rows),
            )
        )
    )
