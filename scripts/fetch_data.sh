#!/usr/bin/env bash
set -eu
base=https://raw.githubusercontent.com/ZhuoCaooo/trajectory_dataset_support/main/trajectory_sample
for ds in rounD inD; do
 mkdir -p data/raw/$ds
 for f in tracks.csv tracksMeta.csv recordingMeta.csv background.png; do
   curl -fsSL --retry 3 "$base/$ds/data/00_$f" -o "data/raw/$ds/00_$f"
 done
done
shasum -a 256 -c SHA256SUMS
