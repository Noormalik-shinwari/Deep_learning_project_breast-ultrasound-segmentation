"""Step 1 — BUSI dataset audit.
Extracts images/masks from the MedOtter/BUSI parquet mirror, verifies counts,
image-mask correspondence, sizes, lesion-area distribution and near-duplicates
(perceptual hash), and writes a manifest + audit report.
"""
import io, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import pyarrow.parquet as pq
from imagehash import phash

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT_IMG = DATA / "images"
OUT_MSK = DATA / "masks"
OUT_IMG.mkdir(parents=True, exist_ok=True)
OUT_MSK.mkdir(parents=True, exist_ok=True)

t = pq.read_table(DATA / "busi.parquet")
df = t.to_pandas()
print("rows:", len(df))
print(df["class_label"].value_counts().to_dict())
print("has_multifocal_lesion:", df["has_multifocal_lesion"].value_counts(dropna=False).to_dict())
print("image_id unique:", df["image_id"].nunique(), "| duplicated ids:", int(df["image_id"].duplicated().sum()))

records = []
for i, row in df.iterrows():
    img_bytes = row["image"]["bytes"]
    msk_bytes = row["mask"]["bytes"] if row["mask"] is not None else None
    img = Image.open(io.BytesIO(img_bytes))
    img_arr = np.array(img.convert("L"))
    rec = {
        "image_id": row["image_id"],
        "class": row["class_label"],
        "orig_path": row["image"]["path"],
        "img_size": f"{img.width}x{img.height}",
        "img_mode": img.mode,
        "img_sha256": hashlib.sha256(img_bytes).hexdigest()[:16],
        "img_mean": float(img_arr.mean()),
        "img_std": float(img_arr.std()),
    }
    # perceptual hash of the image (for duplicate detection)
    rec["phash"] = str(phash(Image.open(io.BytesIO(img_bytes)).convert("L")))
    if msk_bytes:
        m = Image.open(io.BytesIO(msk_bytes))
        m_arr = np.array(m.convert("L"))
        vals = np.unique(m_arr)
        binary = (m_arr > 127).astype(np.uint8)
        rec.update({
            "mask_size": f"{m.width}x{m.height}",
            "mask_mode": m.mode,
            "mask_unique_vals": [int(v) for v in vals[:8]],
            "mask_n_unique": int(len(vals)),
            "lesion_px": int(binary.sum()),
            "lesion_frac": float(binary.mean()),
            "mask_matches_img_size": (m.width == img.width and m.height == img.height),
        })
        # save mask as png (binary)
        Image.fromarray(binary * 255).save(OUT_MSK / f"{row['image_id']}_mask.png")
    else:
        rec.update({"mask_size": None, "mask_mode": None, "mask_unique_vals": None,
                    "mask_n_unique": None, "lesion_px": None, "lesion_frac": None,
                    "mask_matches_img_size": None})
    # save image as png (grayscale, original resolution)
    img.convert("L").save(OUT_IMG / f"{row['image_id']}.png")
    records.append(rec)

man = pd.DataFrame(records)
man.to_csv(ROOT / "data" / "manifest.csv", index=False)

print("\n--- class counts ---")
print(man["class"].value_counts().to_dict())
print("\n--- mask present by class ---")
print(man.groupby("class")["mask_size"].apply(lambda s: s.notna().sum()).to_dict())
print("\n--- image sizes ---")
print(man["img_size"].value_counts().head(10).to_dict())
print("\n--- mask==image size mismatches ---")
print("mismatches:", int((man["mask_matches_img_size"] == False).sum()))
print("\n--- blank masks (lesion_px == 0) by class ---")
print(man[man["lesion_px"] == 0]["class"].value_counts().to_dict())
print("\n--- non-binary masks (n_unique not in {1,2}) ---")
print(man[~man["mask_n_unique"].isin([1, 2])][["image_id", "class", "mask_n_unique"]].to_dict("records")[:5])

les = man[man["lesion_px"] > 0]
print("\n--- lesion area fraction (lesion images only, n=%d) ---" % len(les))
print(les["lesion_frac"].describe().to_dict())
q = les["lesion_frac"].quantile([1/3, 2/3])
print("tertile cut points:", q.to_dict())

print("\n--- exact duplicates (sha256) ---")
dups = man[man.duplicated("img_sha256", keep=False)].sort_values("img_sha256")
print("rows in exact-dup groups:", len(dups))
print(dups[["image_id", "class", "img_sha256"]].to_dict("records")[:10])

print("\n--- near-duplicates (phash hamming <= 6, same class) ---")
from itertools import combinations
groups = []
seen = set()
hashes = list(zip(man["image_id"], man["class"], man["phash"]))
for (i1, c1, h1), (i2, c2, h2) in combinations(hashes, 2):
    if c1 != c2:
        continue
    d = bin(int(h1, 16) ^ int(h2, 16)).count("1")
    if d <= 6:
        groups.append((i1, i2, d))
print("near-dup pairs (hamming<=6):", len(groups))
print(groups[:10])

# duplicate groups via union-find on near-dup pairs (hamming<=6) + exact
parent = {i: i for i in man["image_id"]}
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb: parent[ra] = rb
for a, b, _ in groups:
    union(a, b)
for sha, g in man.groupby("img_sha256")["image_id"].apply(list).items():
    for x in g[1:]:
        union(g[0], x)
from collections import defaultdict
clusters = defaultdict(list)
for i in man["image_id"]:
    clusters[find(i)].append(i)
multi = [v for v in clusters.values() if len(v) > 1]
print("duplicate clusters (exact + phash<=6):", len(multi), "| images involved:", sum(len(v) for v in multi))
with open(ROOT / "data" / "duplicate_groups.json", "w") as f:
    json.dump(multi, f, indent=1)

audit = {
    "total_rows": int(len(man)),
    "class_counts": man["class"].value_counts().to_dict(),
    "mask_present_by_class": man.groupby("class")["mask_size"].apply(lambda s: int(s.notna().sum())).to_dict(),
    "blank_masks_by_class": man[man["lesion_px"] == 0]["class"].value_counts().to_dict(),
    "size_mismatch_count": int((man["mask_matches_img_size"] == False).sum()),
    "image_sizes_top": man["img_size"].value_counts().head(10).to_dict(),
    "lesion_frac_describe": {k: float(v) for k, v in les["lesion_frac"].describe().items()},
    "tertile_cut_points": {str(k): float(v) for k, v in q.items()},
    "exact_dup_rows": int(len(dups)),
    "near_dup_pairs_phash_le6": int(len(groups)),
    "dup_clusters": int(len(multi)),
    "dup_images_involved": int(sum(len(v) for v in multi)),
    "lesion_images_n": int(len(les)),
}
with open(ROOT / "data" / "audit.json", "w") as f:
    json.dump(audit, f, indent=2)
print("\nAudit written to data/audit.json")
print(json.dumps(audit, indent=2))
