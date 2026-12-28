"""Evaluate trained checkpoints on the held-out test set (+ normals FP check).
Reports per-image mean Dice / IoU / Boundary F1 / HD95 overall, by lesion-size
tertile and by class; saves per-image CSV, summary JSON, and overlay figures.
Usage: python code/evaluate.py --exps E1 E2 E3
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import BUSIDataset
from losses_metrics import all_metrics
from models import UNet, AttentionUNet

ROOT = Path(__file__).resolve().parent.parent
IMG = 128


def build(exp, base):
    return UNet(base=base) if exp == "E1" else AttentionUNet(base=base)


def predict(model, ds):
    model.eval()
    rows = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(len(ds)):
            b = ds[i]
            x = b["image"][None].to(memory_format=torch.channels_last)
            logits = model(x)
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
            pred = prob > 0.5
            gt = b["mask"][0].numpy() > 0.5
            m = all_metrics(pred, gt, tol=2)
            m.update({"image_id": b["image_id"], "class": b["class"],
                      "tertile": b["tertile"], "lesion_frac": b["lesion_frac"],
                      "pred_frac": float(pred.mean())})
            rows.append((m, b, prob))
    secs = time.time() - t0
    return rows, secs / max(len(ds), 1)


def summarize(rows):
    df = pd.DataFrame([r[0] for r in rows])
    out = {"n": int(len(df))}
    for col in ["dice", "iou", "bf1", "hd95"]:
        out[col] = {"mean": float(df[col].mean()), "std": float(df[col].std()),
                    "median": float(df[col].median())}
    out["by_tertile"] = {}
    for t, g in df.groupby("tertile"):
        out["by_tertile"][t] = {"n": int(len(g)), **{c: float(g[c].mean())
                                for c in ["dice", "iou", "bf1", "hd95"]}}
    out["by_class"] = {}
    for c, g in df.groupby("class"):
        out["by_class"][c] = {"n": int(len(g)), **{k: float(g[k].mean())
                              for k in ["dice", "iou", "bf1", "hd95"]}}
    return out, df


def overlay_figure(rows, path, title):
    """3 example overlays: best, median, worst Dice (image | GT green | pred red outline)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.DataFrame([r[0] for r in rows])
    order = df["dice"].argsort()
    picks = [("worst", order.iloc[0]), ("median", order.iloc[len(order) // 2]),
             ("best", order.iloc[-1])]
    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    for r, (label, idx) in enumerate(picks):
        m, b, prob = rows[idx]
        img = b["image"][0].numpy()
        gt = b["mask"][0].numpy() > 0.5
        pred = prob > 0.5
        axes[r, 0].imshow(img, cmap="gray"); axes[r, 0].set_title(f"{label} img")
        axes[r, 1].imshow(img, cmap="gray")
        axes[r, 1].imshow(np.ma.masked_where(~gt, gt), cmap="Greens", alpha=0.7)
        axes[r, 1].set_title(f"GT (Dice n/a)")
        axes[r, 2].imshow(img, cmap="gray")
        axes[r, 2].imshow(np.ma.masked_where(~pred, pred), cmap="Reds", alpha=0.7)
        axes[r, 2].imshow(np.ma.masked_where(~gt, gt), cmap="Greens", alpha=0.35)
        axes[r, 2].set_title(f"pred red / GT green  Dice={m['dice']:.2f}")
        for c in range(3):
            axes[r, c].axis("off")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", default=["E1", "E2", "E3"])
    ap.add_argument("--img-size", type=int, default=128)
    args = ap.parse_args()
    torch.set_num_threads(2)
    test_ds = BUSIDataset("test", args.img_size, augment=False)
    summary = {}
    for exp in args.exps:
        ck = torch.load(ROOT / "weights" / f"{exp}_best.pth", map_location="cpu",
                        weights_only=False)
        base = ck["config"].get("base", 16)
        model = build(exp, base).to(memory_format=torch.channels_last)
        model.load_state_dict(ck["model"])
        rows, sec_per_img = predict(model, test_ds)
        s, df = summarize(rows)
        s["best_val_dice"] = float(ck["best_dice"])
        s["best_epoch"] = int(ck["epoch"]) + 1
        s["params"] = int(sum(p.numel() for p in model.parameters()))
        s["base_width"] = base
        s["inference_sec_per_image_cpu"] = round(sec_per_img, 4)
        # normals false-positive check
        normals = pd.read_csv(ROOT / "splits" / "normals_fp_check.csv")
        fp_fracs, fp_any = [], 0
        model.eval()
        with torch.no_grad():
            for iid in normals["image_id"]:
                img = np.array(Image.open(ROOT / "data" / "images" / f"{iid}.png")
                               .resize((args.img_size, args.img_size), Image.BILINEAR),
                               dtype=np.float32) / 255.0
                x = torch.from_numpy(img[None, None]).to(memory_format=torch.channels_last)
                prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()
                pred = prob > 0.5
                fp_fracs.append(float(pred.mean()))
                fp_any += int(pred.any())
        s["normals_fp_check"] = {
            "n": int(len(normals)),
            "images_with_any_false_positive_px": int(fp_any),
            "fp_rate": round(fp_any / len(normals), 4),
            "mean_pred_lesion_frac": round(float(np.mean(fp_fracs)), 5),
        }
        outdir = ROOT / "results" / exp
        outdir.mkdir(parents=True, exist_ok=True)
        df.to_csv(outdir / "test_per_image.csv", index=False)
        with open(outdir / "test_metrics.json", "w") as f:
            json.dump(s, f, indent=2)
        overlay_figure(rows, ROOT / "figures" / f"{exp}_overlays.png",
                       f"{exp} — test examples (green=GT, red=pred)")
        summary[exp] = s
        print(f"{exp}: Dice {s['dice']['mean']:.4f} IoU {s['iou']['mean']:.4f} "
              f"BF1 {s['bf1']['mean']:.4f} HD95 {s['hd95']['mean']:.2f} "
              f"| small Dice {s['by_tertile']['small']['dice']:.4f} "
              f"med {s['by_tertile']['medium']['dice']:.4f} "
              f"large {s['by_tertile']['large']['dice']:.4f} "
              f"| normals FP rate {s['normals_fp_check']['fp_rate']:.3f}")
    with open(ROOT / "results" / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("wrote results/summary.json + per-experiment test_metrics.json")


if __name__ == "__main__":
    main()
