"""Step 2 — duplicate-grouped, stratified train/val/test split.
- Lesion images only (647); normals excluded from training (kept for FP check).
- Groups: union-find over exact sha256 matches + phash hamming <= 6 (ANY class,
  so cross-class near-duplicates also stay together).
- Multi-class groups (e.g. the benign(433)/malignant(145) exact pair) -> train.
- Stratify by (class, lesion-size tertile) using pre-defined tertile cuts from
  the audit: small <= 0.031694, medium <= 0.103850, large > 0.103850
  (lesion area fraction at original resolution).
- Target split 70/15/15 at the IMAGE level, greedy per stratum, seed 42.
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
rng = np.random.default_rng(SEED)

man = pd.read_csv(ROOT / "data" / "manifest.csv")
les = man[man["lesion_px"] > 0].copy()
print("lesion images:", len(les))

# --- duplicate groups (any class) ---
parent = {i: i for i in man["image_id"]}
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[ra] = rb

# exact sha matches
for _, g in man.groupby("img_sha256")["image_id"].apply(list).items():
    for x in g[1:]:
        union(g[0], x)
# phash <= 6, any class
from itertools import combinations
rows = list(zip(man["image_id"], man["phash"]))
cross_class_pairs = 0
for (i1, h1), (i2, h2) in combinations(rows, 2):
    if bin(int(h1, 16) ^ int(h2, 16)).count("1") <= 6:
        union(i1, i2)
        c1 = man.loc[man["image_id"] == i1, "class"].iloc[0]
        c2 = man.loc[man["image_id"] == i2, "class"].iloc[0]
        if c1 != c2:
            cross_class_pairs += 1
print("cross-class phash<=6 pairs:", cross_class_pairs)

clusters = defaultdict(list)
for i in man["image_id"]:
    clusters[find(i)].append(i)
groups = [sorted(v) for v in clusters.values()]
print("total groups:", len(groups), "| multi-image groups:", sum(1 for g in groups if len(g) > 1))

# --- size tertile (pre-defined cuts from audit, computed BEFORE any split) ---
T1, T2 = 0.03169418377324222, 0.10385013612420053
def tertile(f):
    return "small" if f <= T1 else ("medium" if f <= T2 else "large")
les["tertile"] = les["lesion_frac"].apply(tertile)
print(les.groupby(["class", "tertile"]).size().to_dict())

# group -> (classes, tertiles, image count) using lesion members only
gid_of = {}
for gi, g in enumerate(groups):
    for i in g:
        gid_of[i] = gi
les["gid"] = les["image_id"].map(gid_of)

group_info = {}
for gi, g in les.groupby("gid"):
    classes = set(g["class"])
    terts = set(g["tertile"])
    group_info[gi] = {
        "images": list(g["image_id"]),
        "classes": sorted(classes),
        "tertiles": sorted(terts),
        "n": len(g),
        "multi_class": len(classes) > 1,
        "stratum": (g["class"].iloc[0], g["tertile"].iloc[0]) if len(classes) == 1 else "MULTI",
    }
multi_groups = [gi for gi, v in group_info.items() if v["multi_class"]]
print("multi-class groups:", [(gi, group_info[gi]["images"]) for gi in multi_groups])

# --- greedy stratified assignment ---
# targets: 70/15/15 of 647 images -> 453 / 97 / 97
targets = {"train": 453, "val": 97, "test": 97}
assign = {}   # gid -> split
counts = {"train": 0, "val": 0, "test": 0}
# multi-class groups go to train first
for gi in multi_groups:
    assign[gi] = "train"
    counts["train"] += group_info[gi]["n"]

# per-stratum greedy: shuffle groups within stratum, fill splits proportionally
strata = defaultdict(list)
for gi, v in group_info.items():
    if gi in assign:
        continue
    strata[v["stratum"]].append(gi)

for stratum, gids in sorted(strata.items()):
    gids = list(gids)
    rng.shuffle(gids)
    total = sum(group_info[g]["n"] for g in gids)
    # desired counts for this stratum (proportional to global 70/15/15)
    want = {"train": round(total * 0.70), "val": round(total * 0.15)}
    want["test"] = total - want["train"] - want["val"]
    got = {"train": 0, "val": 0, "test": 0}
    for gi in gids:
        n = group_info[gi]["n"]
        # pick the split furthest below its want (relative)
        order = sorted(["train", "val", "test"],
                       key=lambda s: (got[s] - want[s]) / max(want[s], 1))
        s = order[0]
        assign[gi] = s
        got[s] += n
        counts[s] += n
    print(stratum, "total", total, "->", got, "(want", want, ")")

les["split"] = les["gid"].map(assign)
print("\nfinal counts:", counts)
print(les.groupby(["split", "class"]).size().to_dict())
print(les.groupby(["split", "tertile"]).size().to_dict())
# leakage check: no group in >1 split
leak = les.groupby("gid")["split"].nunique()
assert (leak == 1).all(), "LEAK: group spans splits!"
print("leakage check passed: every duplicate group is in exactly one split.")

out = ROOT / "splits"
out.mkdir(exist_ok=True)
les[["image_id", "class", "tertile", "lesion_frac", "split", "gid"]].to_csv(out / "splits.csv", index=False)
normals = man[man["class"] == "normal"][["image_id", "class"]].copy()
normals["split"] = "fp_check"
normals.to_csv(out / "normals_fp_check.csv", index=False)
with open(out / "split_summary.json", "w") as f:
    json.dump({
        "seed": SEED, "targets": targets, "final_counts": counts,
        "tertile_cuts": {"small_max": T1, "medium_max": T2},
        "n_groups": len(groups), "multi_image_groups": int(sum(1 for g in groups if len(g) > 1)),
        "multi_class_groups": [group_info[gi]["images"] for gi in multi_groups],
        "by_split_class": {f"{k[0]}/{k[1]}": int(v) for k, v in les.groupby(["split", "class"]).size().items()},
        "by_split_tertile": {f"{k[0]}/{k[1]}": int(v) for k, v in les.groupby(["split", "tertile"]).size().items()},
    }, f, indent=2)
print("wrote splits/splits.csv, splits/normals_fp_check.csv, splits/split_summary.json")
