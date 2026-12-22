"""Summarise actual cgroup CPU time and nvidia-smi samples separately."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np


def main():
    lines = Path("data/use.log").read_text().splitlines()
    rows = []
    for a, b in zip(lines[::2], lines[1::2]):
        ts, gpu, mem, power = a.split(",")
        rows.append(
            [
                datetime.strptime(ts, "%Y/%m/%d %H:%M:%S.%f").timestamp(),
                int(gpu),
                int(mem),
                int(b.split()[1]) / 1e6,
            ]
        )
    x = np.array(rows)
    training = x[x[:, 2] > 10]
    cores = np.diff(x[:, 3]) / np.diff(x[:, 0])
    r = dict(
        samples=len(x),
        peak_cpu_cores=float(cores.max()),
        peak_gpu_pct=int(x[:, 1].max()),
        resident_gpu_pct_mean=float(training[:, 1].mean()),
        peak_vram_mib=int(x[:, 2].max()),
    )
    Path("results/resources.json").write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
