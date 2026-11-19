"""Create the train / val / test image lists (deterministic, so every member gets the same split).

    python scripts/make_splits.py --coco_root data/coco

Expects  <coco_root>/train2017/*.jpg  and  <coco_root>/val2017/*.jpg
Writes   artifacts/splits/coco_{train,val,test}.txt
    train: 24,000 and val: 1,000 images sampled (seed 0) from train2017 (25k subset)
    test : all 5,000 images of val2017
"""
import argparse
import os
import random

ap = argparse.ArgumentParser()
ap.add_argument("--coco_root", default="data/coco")
ap.add_argument("--out", default="artifacts/splits")
ap.add_argument("--n_trainval", type=int, default=25000)
ap.add_argument("--n_val", type=int, default=1000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()


def listing(sub):
    d = os.path.join(a.coco_root, sub)
    return sorted(f"{sub}/{f}" for f in os.listdir(d) if f.lower().endswith(".jpg"))


train_all, test = listing("train2017"), listing("val2017")
rng = random.Random(a.seed)
subset = rng.sample(train_all, a.n_trainval)
val, train = subset[:a.n_val], subset[a.n_val:]
os.makedirs(a.out, exist_ok=True)
for name, files in [("train", sorted(train)), ("val", sorted(val)), ("test", test)]:
    with open(os.path.join(a.out, f"coco_{name}.txt"), "w") as f:
        f.write("\n".join(files) + "\n")
    print(f"{name}: {len(files)} images")
