"""Register aggregate runs and weights after the experiment grid completes."""

import json
import os
import subprocess
from pathlib import Path

import mlflow
import yaml

revision = (
    os.getenv("REVISION")
    or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
)
mlflow.set_tracking_uri("sqlite:///data/mlflow.db")
mlflow.set_experiment("artic-gap")
config = {
    str(f): yaml.safe_load(f.read_text())
    for d in ("config", "sites")
    for f in Path(d).rglob("*.yaml")
}
config["driver"] = json.load(open("results/calibration.json"))["params"]
for r in json.load(open("results/evaluation.json")):
    split, mode, seed, flow, count, auto = r["args"]
    with mlflow.start_run(run_name=f"{mode}-{split}-{seed}-{count}"):
        mlflow.log_params(
            dict(
                split=split,
                mode=mode,
                seed=seed,
                flow=flow,
                count=count,
                automated=auto,
                revision=revision,
            )
        )
        mlflow.log_dict(config, "config.json")
        mlflow.log_metrics({k: v for k, v in r["metrics"].items() if isinstance(v, (int, float))})
        if not count:
            for p in json.load(open("results/training.json")):
                if p["mode"] == mode and p["seed"] == seed:
                    mlflow.log_metrics(
                        {k: p[k] for k in ["reward", "loss", "transitions"]}, step=p["epoch"]
                    )
