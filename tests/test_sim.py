import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from artic_gap.marl.env import Approach, N
from artic_gap.sim.network import build, path


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    for d in ["sites", "config"]:
        shutil.copytree(d, tmp_path / d)
    monkeypatch.chdir(tmp_path)
    Path("results").mkdir()
    Path("data").mkdir()
    Path("results/svo.json").write_text(json.dumps({"histogram": [1] * 91}))
    demand = [
        dict(id=k, start=k * 3, time=k * 3 + 4, arm=k % 4, exit=(k + 2) % 4, kind="car")
        for k in range(20)
    ]
    Path("data/train.json").write_text(json.dumps([[], demand]))


def test_uk(workspace):
    build("uk")
    cfg = yaml.safe_load(open("sites/uk/site.yaml"))
    file = Path("data/uk.rou.xml")
    file.write_text(
        "<routes>"
        + "".join(
            f'<vehicle id="{k}" depart="{k * 3600 / cfg["demand_vph"]}"><route edges="{path("uk", k % 4, (k + 2) % 4)}"/></vehicle>'
            for k in range(12)
        )
        + "</routes>"
    )
    subprocess.run(
        [
            "sumo",
            "-n",
            "data/net/uk/site.net.xml",
            "-r",
            str(file),
            "--end",
            "60",
            "--summary-output",
            "data/summary.xml",
        ],
        check=True,
    )
    assert 'time="59.00"' in Path("data/summary.xml").read_text()


def test_episode(workspace):
    build("rounD")
    env = Approach(params={}, seconds=120)

    def run():
        env.reset(42)
        snapshots = []
        while not env.done:
            x, mask = env.padded()
            assert len(x) == N and mask.sum() == len(env.agents) and not x[~mask].any()
            snapshots.append(x.copy())
            env.step({i: 5 for i in env.agents})
        assert not env.agents and 60 <= env.t < 120
        env.close()
        return np.stack(snapshots)

    assert np.array_equal(run(), run())
