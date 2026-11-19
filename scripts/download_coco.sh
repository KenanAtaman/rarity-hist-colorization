#!/usr/bin/env bash
# Download MS-COCO 2017 train/val images into data/coco (about 19 GB + 1 GB). Safe to re-run.
set -e
ROOT=${1:-data/coco}
mkdir -p "$ROOT" && cd "$ROOT"
for s in train2017 val2017; do
  [ -d "$s" ] && { echo "$s exists, skipping"; continue; }
  wget -q --show-progress "http://images.cocodataset.org/zips/$s.zip"
  unzip -q "$s.zip" && rm "$s.zip"
done
