"""Stratified estimates with resampling by entry, never by individual frame."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

from artic_gap.data.events import critical
from artic_gap.metrics.replay import bootstrap


def estimate(e):
    mle, raff, n = critical(e)
    rng = np.random.default_rng(45)
    rejections = sum(bool(r["reject"]) for r in e)
    intervals = [None, None]
    if mle is not None:
        # Resamples with no rejections have no identifiable interval likelihood.
        draws = [critical([e[k] for k in rng.integers(len(e), size=len(e))]) for _ in range(200)]
        valid = [(x, y) for x, y, _ in draws if x is not None]
        if valid:
            intervals = np.percentile(valid, [2.5, 97.5], axis=0).T.tolist()
    return dict(
        n=len(e),
        usable=n,
        rejections=rejections,
        mle=mle,
        raff=raff,
        ci=intervals,
        headway=bootstrap([r["headway"] for r in e if r["headway"] is not None]),
        forced=bootstrap([r["forced"] for r in e]),
        gap=bootstrap([r["gap"] for r in e]),
    )


def main():
    report = {}
    for split in ("train", "test", "transfer"):
        rows = json.load(open("data/" + split + ".json"))[0]
        report[split] = {"all": estimate(rows)}
        for a in ["all", *sorted(set(e["arm"] for e in rows))]:
            for c in ["car", "van", "HGV"]:
                subset = [r for r in rows if (a == "all" or r["arm"] == a) and r["cls"] == c]
                report[split][str(a) + "-" + c] = estimate(subset)
        if split == "train":
            r = ks_2samp(*[[e["gap"] for e in rows if e["cls"] == c] for c in ["car", "HGV"]])
            report[split]["comparison"] = {"ks": float(r.statistic), "p": float(r.pvalue)}
    Path("results/gaps.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
