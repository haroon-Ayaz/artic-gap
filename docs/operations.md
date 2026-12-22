# Operations

## Check the published study

Use Python 3.11 and SUMO 1.25.0. On Linux x86-64 install the shared libraries listed in the Dockerfile, then run from the checkout root.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make verify
```

The test suite creates synthetic traffic and needs no recording or trained model. It runs SUMO and netconvert. A failed check means the numerical report, type checks, simulation smoke run or a verification fixture needs attention. Inspect the first failing command. The optional container build uses a CPU PyTorch wheel.

```sh
docker build --platform linux/amd64 -t artic-gap .
docker run --rm --platform linux/amd64 artic-gap
```

For Apple silicon, install CMake, a C++ toolchain and the Python requirements. Run `bash scripts/build_macos.sh` once and `source scripts/local.sh` from the checkout root in each shell. This builds headless SUMO and netconvert under the ignored data directory. Local verification uses TraCI. Full calibration and controlled replay require Linux x86-64 libsumo.

## Reproduce the experiments

Use a separate checkout for reruns to preserve the archived results. Confirm the sample terms permit your use. Keep all raw and derived records local. Recording 00 for each site is the supported experiment. The reader accepts other IDs, but map anchors, split boundaries and access rights must be set for new recordings.

```sh
export WORKERS=10
make fetch
make prepare
make calibrate
make train
make evaluate
make report
make verify
```

The fetch command validates eight SHA-256 hashes. Stop on mismatch and check the source. Preparation regenerates scenarios and trains no neural networks. Calibration runs the training window first. The learner performs 24 updates per variant and saves the last actor for each seed. Evaluation needs all nine checkpoints. A full grid uses a larger machine than the smoke test. Set WORKERS below the CPU quota and reduce it on low-memory systems. Use a CUDA-enabled PyTorch installation for GPU optimisation. Rollouts use CPU inference and a single learner transfers batched updates to CUDA.

For optional tracking, install `requirements-tracking.txt`, initialise DVC with `dvc init` in a fresh checkout, then use `make track`. Local DVC caches hold scenarios and models. No remote storage is configured. MLflow uses a local SQLite store and writes resolved settings. If running outside Git, set REVISION to the source revision. To read a local store use `mlflow ui --backend-store-uri sqlite:///data/mlflow.db --host 127.0.0.1` with the full MLflow UI package installed.

## Read the evidence

Read the sample count before the estimate. A red row may mean the reference is absent. It may also mean the model missed a threshold. The interval column explains the evidence. Bootstrap bounds describe this sample only. Results from a mixed scenario do not validate an automated driving system.

The paired replay uses every candidate long vehicle. The ladder uses complete entry windows and the matched journey experiment uses one controlled car at a time. For a single mixed run after loading the checkpoints, use the following from the project root.

```python
from artic_gap.marl.evaluate import rollout
print(rollout(("test", "svo", 13, 0.8, 1, True)))
```

Arguments select evaluation split, population, seed, arrival multiplier, number of designated lorries and automated control. Inspect completion count, collisions and stalls before interpreting trip times. Shadow replay and saturation measurements vary by machine.

## Provenance

The archived hardware summary describes the original run and is not recomputed automatically. To record a new resource trace, alternate timestamped nvidia-smi samples of GPU utilisation, memory in MiB and power with the cgroup v2 cpu.stat usage_usec line in data/use.log. Run `python -m artic_gap.report.resources` before regenerating the report. Samples include warm-up and evaluation. The peak is the largest observed interval, not a continuous bound.

All public result JSON files have an entry in the [manifest](../results/manifest.sha256). Running `make report` intentionally rewrites the report and manifest, while `make verify` only checks them. Changes to credibility targets after examining test results require a new independent evaluation.

## Inspect a local interaction

After preparation, install the optional viewer in the same environment and run it on the loopback interface.

```sh
python -m pip install streamlit==1.69.0
python -m streamlit run scripts/viewer.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Select a long candidate, scrub the five-second window or play from the current frame. Change the footprint to inspect separation. Both TTC estimates remain visible for comparison. The illustration follows the measured box, holds the tractor heading and reconstructs trailer yaw. The plot shows a modelled vehicle, even when the observed label may include a bus. The player is an inspection tool and does not measure real-time performance. Only use trusted locally generated track files. Close the service with Ctrl-C.

The original run stored full-precision scenario floats. Fresh runs round poses to six decimal places before hashing to remove numerical differences between machines. Use a fresh output directory for regeneration. The cached training data and weights are unchanged by this naming convention.
