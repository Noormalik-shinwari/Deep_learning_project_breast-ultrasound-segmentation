"""Losses and per-image metrics.
- DiceLoss, BCE+Dice, and Kervadec boundary loss (Kervadec et al., 2019):
  L_boundary = mean(phi_G * s_theta), where phi_G is the signed distance map
  of the ground truth (negative inside the lesion, positive outside, clipped
  to +/-10 px) and s_theta is the predicted foreground probability.
- Metrics (per image, threshold 0.5): Dice, IoU, Boundary F1 (tolerance 2 px
  at 128x128), HD95. Empty-prediction edge cases are handled explicitly:
  both empty -> Dice 1, HD95 0; pred empty / GT non-empty -> Dice 0,
  HD95 = image diagonal (181.0 px at 128x128).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, binary_erosion
from scipy.spatial import cKDTree


def signed_distance_map(mask):
    """mask: (H, W) uint8 {0,1}. Returns float32 phi: <0 inside, >0 outside.
    Kervadec et al. (2019) convention: phi_G(p) = -dist(p, boundary) inside
    the ground truth, +dist(p, boundary) outside.
    distance_transform_edt(m) = distance to nearest background pixel, so it
    is >0 INSIDE the lesion; distance_transform_edt(~m) is >0 OUTSIDE.
    Hence phi = EDT(~m) - EDT(m). (An earlier version had this backwards,
    which inverted the boundary-loss gradient; fixed 2026-11-25.)
    """
    m = mask.astype(bool)
    if m.all() or not m.any():
        return np.zeros(mask.shape, dtype=np.float32)
    dist_in = distance_transform_edt(m)    # >0 inside lesion
    dist_out = distance_transform_edt(~m)  # >0 outside lesion
    phi = dist_out - dist_in  # negative inside, positive outside
    return np.clip(phi, -10, 10).astype(np.float32)


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, target):
        prob = torch.sigmoid(logits)
        inter = (prob * target).sum(dim=(1, 2, 3))
        denom = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        dice = (2 * inter + self.smooth) / (denom + self.smooth)
        return (1 - dice).mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, alpha=0.5, beta=0.5):
        super().__init__()
        self.alpha, self.beta = alpha, beta
        self.dice = DiceLoss()

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target)
        return self.alpha * bce + self.beta * self.dice(logits, target)


class BCEDiceBoundaryLoss(nn.Module):
    """L = alpha*BCE + beta*Dice + gamma*Boundary (Kervadec)."""
    def __init__(self, alpha=0.4, beta=0.4, gamma=0.2):
        super().__init__()
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        self.dice = DiceLoss()

    def forward(self, logits, target, phi):
        bce = F.binary_cross_entropy_with_logits(logits, target)
        dice = self.dice(logits, target)
        prob = torch.sigmoid(logits)
        boundary = (phi * prob).mean()
        return self.alpha * bce + self.beta * dice + self.gamma * boundary


# ---------------- metrics (numpy, per image) ----------------

def _boundary(mask):
    """1-px boundary of a binary mask via erosion."""
    m = mask.astype(bool)
    if not m.any():
        return np.zeros_like(m)
    return m & ~binary_erosion(m)


def dice_score(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter = (pred & gt).sum()
    denom = pred.sum() + gt.sum()
    if denom == 0:
        return 1.0
    return 2.0 * inter / denom


def iou_score(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter = (pred & gt).sum()
    union = (pred | gt).sum()
    if union == 0:
        return 1.0
    return inter / union


def boundary_f1(pred, gt, tol=2):
    pb, gb = _boundary(pred), _boundary(gt)
    if not gb.any():
        return 1.0 if not pb.any() else 0.0
    if not pb.any():
        return 0.0
    # distance from each pred-boundary px to nearest gt-boundary px
    d_gt = distance_transform_edt(~gb)
    d_pred = distance_transform_edt(~pb)
    py, px = np.where(pb)
    gy, gx = np.where(gb)
    prec = (d_gt[py, px] <= tol).mean()
    rec = (d_pred[gy, gx] <= tol).mean()
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def hd95(pred, gt):
    pb, gb = _boundary(pred), _boundary(gt)
    diag = float(np.hypot(*pred.shape))
    if not gb.any():
        return 0.0 if not pb.any() else diag
    if not pb.any():
        return diag
    tree_g = cKDTree(np.column_stack(np.where(gb)))
    tree_p = cKDTree(np.column_stack(np.where(pb)))
    d1, _ = tree_g.query(np.column_stack(np.where(pb)), k=1)
    d2, _ = tree_p.query(np.column_stack(np.where(gb)), k=1)
    return float(max(np.percentile(d1, 95), np.percentile(d2, 95)))


def all_metrics(pred, gt, tol=2):
    return {
        "dice": dice_score(pred, gt),
        "iou": iou_score(pred, gt),
        "bf1": boundary_f1(pred, gt, tol=tol),
        "hd95": hd95(pred, gt),
    }
