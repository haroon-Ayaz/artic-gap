export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export OMP_NUM_THREADS = 1
export VECLIB_MAXIMUM_THREADS = 1
.PHONY: verify test fetch prepare calibrate train evaluate report run track
verify: test
	ruff check artic_gap tests scripts
	ruff format --check artic_gap tests scripts
	mypy artic_gap
	python -m artic_gap.report.render --check

test:
	python -m pytest -q

fetch:
	bash scripts/fetch_data.sh

prepare:
	python -m artic_gap.sim.network
	python -m artic_gap.data.events
	python -m artic_gap.data.mapcheck
	python -m artic_gap.scenarios.contracts
	python -m artic_gap.data.statistics
	python -m artic_gap.marl.social
	python -m artic_gap.metrics.replay

calibrate:
	python -m artic_gap.sim.calibrate

train:
	python -m artic_gap.marl.train
	python -m artic_gap.marl.clone

evaluate:
	python -m artic_gap.marl.evaluate
	python -m artic_gap.marl.log_replay
	python -m artic_gap.twin.shadow

track:
	dvc add data/scenarios data/models
	python scripts/record.py

report:
	python -m artic_gap.report.render

run:
	$(MAKE) fetch
	$(MAKE) prepare
	$(MAKE) calibrate
	$(MAKE) train
	$(MAKE) evaluate
	$(MAKE) report
