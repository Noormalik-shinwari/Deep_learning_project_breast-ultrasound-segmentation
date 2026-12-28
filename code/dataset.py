"""BUSI dataset: loads PNGs written by audit_dataset.py, resizes to IMG_SIZE,
applies identical geometric augmentation to image + mask (train only), and
optionally returns the Kervadec signed distance map (computed on the fly from
the augmented mask so it always matches the mask).
"""
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from losses_metrics import signed_distance_map

ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent


class BUSIDataset(Dataset):
    def __init__(self, split, img_size=128, augment=False, need_phi=False, seed=42):
        df = pd.read_csv(ROOT / "splits" / "splits.csv")
        self.rows = df[df["split"] == split].reset_index(drop=True)
        self.img_size = img_size
        self.augment = augment
        self.need_phi = need_phi
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def _load(self, image_id):
        img = np.array(Image.open(ROOT / "data" / "images" / f"{image_id}.png")
                       .resize((self.img_size, self.img_size), Image.BILINEAR),
                       dtype=np.float32) / 255.0
        msk = np.array(Image.open(ROOT / "data" / "masks" / f"{image_id}_mask.png")
                       .resize((self.img_size, self.img_size), Image.NEAREST),
                       dtype=np.float32) / 255.0
        return img, (msk > 0.5).astype(np.float32)

    def _augment(self, img, msk):
        rng = self.rng
        # horizontal flip
        if rng.random() < 0.5:
            img, msk = img[:, ::-1].copy(), msk[:, ::-1].copy()
        # small rotation (+/-10 deg) via PIL on stacked arrays
        angle = float(rng.uniform(-10, 10))
        if abs(angle) > 0.5:
            pil_i = Image.fromarray((img * 255).astype(np.uint8)).rotate(
                angle, resample=Image.BILINEAR, fillcolor=0)
            pil_m = Image.fromarray((msk * 255).astype(np.uint8)).rotate(
                angle, resample=Image.NEAREST, fillcolor=0)
            img = np.array(pil_i, dtype=np.float32) / 255.0
            msk = (np.array(pil_m, dtype=np.float32) / 255.0 > 0.5).astype(np.float32)
        # brightness / contrast on image only
        if rng.random() < 0.5:
            b = float(rng.uniform(-0.1, 0.1))
            c = float(rng.uniform(0.85, 1.15))
            img = np.clip((img - 0.5) * c + 0.5 + b, 0, 1).astype(np.float32)
        # small translation (+/-5%)
        dy, dx = int(rng.integers(-6, 7)), int(rng.integers(-6, 7))
        if dy or dx:
            img = np.roll(np.roll(img, dy, axis=0), dx, axis=1)
            msk = np.roll(np.roll(msk, dy, axis=0), dx, axis=1)
            # zero the wrapped edge rows/cols
            if dy > 0: img[:dy, :] = 0; msk[:dy, :] = 0
            if dy < 0: img[dy:, :] = 0; msk[dy:, :] = 0
            if dx > 0: img[:, :dx] = 0; msk[:, :dx] = 0
            if dx < 0: img[:, dx:] = 0; msk[:, dx:] = 0
        return img, msk

    def __getitem__(self, idx):
        row = self.rows.iloc[idx]
        img, msk = self._load(row["image_id"])
        if self.augment:
            img, msk = self._augment(img, msk)
        out = {
            "image": torch.from_numpy(img[None, :, :]),
            "mask": torch.from_numpy(msk[None, :, :]),
            "image_id": row["image_id"],
            "class": row["class"],
            "tertile": row["tertile"],
            "lesion_frac": float(row["lesion_frac"]),
        }
        if self.need_phi:
            phi = signed_distance_map((msk > 0.5).astype(np.uint8))
            out["phi"] = torch.from_numpy(phi[None, :, :])
        return out
