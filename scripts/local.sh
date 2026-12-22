# Source from the repository root after local source build on macOS.
source .venv/bin/activate
export SUMO_HOME="$PWD/data/build/sumo-1_25_0"
export PATH="$SUMO_HOME/bin:$PATH"
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
