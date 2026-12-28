"""Train one experiment. Usage:
  python code/train.py --exp E1 --epochs 25 [--resume]
  python code/train.py --exp E3 --epochs 25 --gamma 0.1 --alpha 0.45 --beta 0.45
Experiments (fixed protocol, seed 42, 128x128, batch 8, Adam lr 1e-3,
base width 16, early stopping patience 8):
  E1: U-Net          + BCE+Dice
  E2: Attention U-Net + BCE+Dice
  E3: Attention U-Net + BCE+Dice+Boundary (alpha .4 / beta .4 / gamma .2;
       --alpha/--beta/--gamma override for the E3a/b sweep, gamma in {0.01, 0.1, 1.0})
Best checkpoint by val Dice; per-epoch checkpoint (last.pth) enables resume.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import BUSIDataset
from losses_metrics import BCEDiceLoss, BCEDiceBoundaryLoss, dice_score
from models import UNet, AttentionUNet, count_params

ROOT = Path(__file__).resolve().parent.parent
SEED = 42


def set_seed(s):
    torch.manual_seed(s)
    np.random.seed(s)
    # VM has ~1.5 shared CPUs: 2 threads + channels_last is fastest here
    # (benchmarked: 1.13 s/batch vs 2.81 s/batch for 4 threads contiguous).
    torch.set_num_threads(2)


def build(exp, base=16, alpha=0.4, beta=0.4, gamma=0.2):
    if exp == "E1":
        return UNet(base=base), BCEDiceLoss(alpha=0.5, beta=0.5), False
    if exp == "E2":
        return AttentionUNet(base=base), BCEDiceLoss(alpha=0.5, beta=0.5), False
    if exp == "E3":
        return AttentionUNet(base=base), BCEDiceBoundaryLoss(alpha=alpha, beta=beta, gamma=gamma), True
    raise ValueError(exp)


def val_dice(model, loader, device):
    model.eval()
    scores = []
    with torch.no_grad():
        for b in loader:
            logits = model(b["image"].to(device, memory_format=torch.channels_last))
            prob = torch.sigmoid(logits).cpu().numpy()[:, 0]
            gt = b["mask"].cpu().numpy()[:, 0]
            for p, g in zip(prob, gt):
                scores.append(dice_score(p > 0.5, g > 0.5))
    return float(np.mean(scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["E1", "E2", "E3"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--base", type=int, default=16,
                    help="base width (16 = compute-constrained pilot; full U-Net uses 32)")
    ap.add_argument("--alpha", type=float, default=0.4,
                    help="E3 only: BCE weight in BCE+Dice+Boundary (default 0.4)")
    ap.add_argument("--beta", type=float, default=0.4,
                    help="E3 only: Dice weight in BCE+Dice+Boundary (default 0.4)")
    ap.add_argument("--gamma", type=float, default=0.2,
                    help="E3 only: boundary-loss weight (default 0.2; sweep 0.01 / 0.1 / 1.0 for E3a/b)")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    set_seed(SEED)
    device = torch.device("cpu")
    t0 = time.time()

    model, criterion, need_phi = build(args.exp, base=args.base,
                                       alpha=args.alpha, beta=args.beta, gamma=args.gamma)
    model = model.to(memory_format=torch.channels_last)
    n_params = count_params(model)
    train_ds = BUSIDataset("train", args.img_size, augment=True, need_phi=need_phi, seed=SEED)
    val_ds = BUSIDataset("val", args.img_size, augment=False, need_phi=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=0, generator=torch.Generator().manual_seed(SEED))
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4)

    outdir = ROOT / "results" / args.exp
    outdir.mkdir(parents=True, exist_ok=True)
    wdir = ROOT / "weights"
    wdir.mkdir(exist_ok=True)
    hist_path = outdir / "history.csv"
    start_epoch, best_dice, history = 0, -1.0, []
    if args.resume and (wdir / f"{args.exp}_last.pth").exists():
        ck = torch.load(wdir / f"{args.exp}_last.pth", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch = ck["epoch"] + 1
        best_dice = ck["best_dice"]
        if hist_path.exists():
            import csv
            with open(hist_path) as f:
                history = list(csv.DictReader(f))
        print(f"resumed {args.exp} from epoch {start_epoch} (best val Dice {best_dice:.4f})")

    print(f"{args.exp}: {type(model).__name__} params={n_params:,} "
          f"loss={type(criterion).__name__} train={len(train_ds)} val={len(val_ds)} "
          f"epochs={args.epochs} batch={args.batch} lr={args.lr}")
    bad = 0
    for epoch in range(start_epoch, args.epochs):
        et0 = time.time()
        model.train()
        tot_loss, nb = 0.0, 0
        for b in train_dl:
            x = b["image"].to(device, memory_format=torch.channels_last)
            y = b["mask"].to(device)
            opt.zero_grad()
            logits = model(x)
            if need_phi:
                loss = criterion(logits, y, b["phi"].to(device))
            else:
                loss = criterion(logits, y)
            loss.backward()
            opt.step()
            tot_loss += loss.item()
            nb += 1
        vd = val_dice(model, val_dl, device)
        sched.step(vd)
        rec = {"epoch": epoch + 1, "train_loss": tot_loss / nb,
               "val_dice": vd, "lr": opt.param_groups[0]["lr"],
               "epoch_sec": round(time.time() - et0, 1)}
        history.append(rec)
        print(f"  epoch {epoch+1}/{args.epochs} loss={rec['train_loss']:.4f} "
              f"val_dice={vd:.4f} lr={rec['lr']:.2e} ({rec['epoch_sec']}s)", flush=True)
        # save last + best
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "epoch": epoch, "best_dice": best_dice, "config": vars(args)},
                   wdir / f"{args.exp}_last.pth")
        if vd > best_dice:
            best_dice = vd
            bad = 0
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "best_dice": best_dice, "config": vars(args)},
                       wdir / f"{args.exp}_best.pth")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"  early stopping at epoch {epoch+1} (patience {args.patience})")
                break
        import csv
        with open(hist_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)

    total_min = (time.time() - t0) / 60
    meta = {"exp": args.exp, "model": type(model).__name__, "loss": type(criterion).__name__,
            "params": n_params, "epochs_run": len(history), "best_val_dice": best_dice,
            "train_time_min": round(total_min, 2), "config": vars(args)}
    with open(outdir / "train_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"{args.exp} done: best val Dice {best_dice:.4f}, "
          f"epochs run {len(history)}, train time {total_min:.1f} min")


if __name__ == "__main__":
    main()
