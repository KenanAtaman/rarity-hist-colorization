"""Pick a fixed random subset of Places365 validation images as the out-of-domain test set.

    # 1) download + extract (about 525 MB): see the notebook, or
    #    wget https://data.csail.mit.edu/places/places365/val_256.tar && mkdir -p data/places && tar -xf val_256.tar -C data/places
    # 2) python scripts/make_places_list.py --places_dir data/places/val_256 --data_root data/places

Writes artifacts/splits/places_test.txt (paths relative to --data_root). Evaluate with
    python -m eval.evaluate --config ... --data_root data/places --test_list artifacts/splits/places_test.txt --tag places
"""
import argparse
import os
import random

ap = argparse.ArgumentParser()
ap.add_argument("--places_dir", default="data/places/val_256")
ap.add_argument("--data_root", default="data/places")
ap.add_argument("--out", default="artifacts/splits/places_test.txt")
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

files = sorted(f for f in os.listdir(a.places_dir) if f.lower().endswith(".jpg"))
chosen = sorted(random.Random(a.seed).sample(files, min(a.n, len(files))))
rel = os.path.relpath(a.places_dir, a.data_root)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, "w") as f:
    f.write("\n".join(f"{rel}/{c}" for c in chosen) + "\n")
print(f"{len(chosen)} of {len(files)} images -> {a.out}")
