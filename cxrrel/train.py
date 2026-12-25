"""Train one backbone with one seed on the development site.

    python -m cxrrel.train --config configs/default.yaml --backbone resnet50 --seed 0
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from .config import load_config, out_path
from .data import build_cohort, make_dataset
from .models import build_model
from .splits import get_split


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_logits(model, loader, device) -> np.ndarray:
    model.eval()
    out = []
    for x, _, _ in loader:
        out.append(model(x.to(device)).float().squeeze(1).cpu())
    return torch.cat(out).numpy()


def train(cfg: dict, backbone: str, seed: int) -> dict:
    tc = cfg["train"]
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = get_split(cfg, build_cohort(cfg, cfg["train_site"]))
    tr, va = df[df.split == "train"], df[df.split == "val"]
    nw = int(cfg["preprocess"].get("num_workers", 4))
    g = torch.Generator().manual_seed(seed)
    dl_tr = DataLoader(make_dataset(tr, train=True), batch_size=tc["batch_size"],
                       shuffle=True, num_workers=nw, drop_last=True, generator=g,
                       pin_memory=device == "cuda")
    dl_va = DataLoader(make_dataset(va, train=False), batch_size=tc["batch_size"] * 2,
                       shuffle=False, num_workers=nw)

    model = build_model(backbone, pretrained=tc["pretrained"],
                        dropout=tc["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"],
                            weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"])
    use_amp = bool(tc.get("amp", True)) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    lossf = torch.nn.BCEWithLogitsLoss()

    run = f"{backbone}_seed{seed}"
    ckpt = out_path(cfg, "runs", run, "best.pt")
    log = []
    best, bad = -1.0, 0
    for ep in range(tc["epochs"]):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y, _ in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=use_amp):
                loss = lossf(model(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(y)
            n += len(y)
        sched.step()
        val_logits = predict_logits(model, dl_va, device)
        auc = roc_auc_score(va["label"].values, val_logits)
        log.append(dict(epoch=ep, train_loss=tot / max(n, 1), val_auroc=auc,
                        seconds=time.time() - t0))
        print(f"[{run}] epoch {ep:02d} loss {tot / max(n, 1):.4f} "
              f"val AUROC {auc:.4f}")
        if auc > best:
            best, bad = auc, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= tc["patience"]:
                break
    pd.DataFrame(log).to_csv(out_path(cfg, "runs", run, "train_log.csv"), index=False)
    info = dict(backbone=backbone, seed=seed, best_val_auroc=best,
                epochs_run=len(log), device=device,
                n_train=len(tr), n_val=len(va))
    out_path(cfg, "runs", run, "info.json").write_text(json.dumps(info, indent=2))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--set", nargs="*", default=[], help="override a.b=value")
    ap.add_argument("--skip-existing", action="store_true",
                    help="do nothing if runs/<backbone>_seed<seed>/best.pt exists "
                         "(re-use of the previous checkpoints, TODO_kaggle.md B path 1)")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    ckpt = out_path(cfg, "runs", f"{a.backbone}_seed{a.seed}", "best.pt")
    if a.skip_existing and ckpt.exists():
        print(f"skip training: {ckpt} exists")
        return
    train(cfg, a.backbone, a.seed)


if __name__ == "__main__":
    main()
