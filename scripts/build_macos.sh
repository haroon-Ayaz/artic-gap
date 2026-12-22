#!/usr/bin/env bash
set -euo pipefail
mkdir -p data/build
cd data/build
curl -fsSL --retry 3 https://codeload.github.com/apache/xerces-c/tar.gz/refs/tags/v3.3.0 | tar xz
cmake -S xerces-c-3.3.0 -B xer -DCMAKE_INSTALL_PREFIX="$PWD/local" -Dnetwork=OFF -Dtranscoder=iconv -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build xer -j "${JOBS:-6}" --target install
curl -fsSL --retry 3 https://codeload.github.com/eclipse-sumo/sumo/tar.gz/refs/tags/v1_25_0 | tar -xz --include '*/src*' --include '*/CMake*' --include '*/build_config*' --include '*/tools*' --include '*/data*'
cmake -S sumo-1_25_0 -B build -DCMAKE_PREFIX_PATH="$PWD/local" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCHECK_OPTIONAL_LIBS=OFF
cmake --build build --target sumo netconvert -j "${JOBS:-6}"
