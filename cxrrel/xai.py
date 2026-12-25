"""Grad-CAM / Score-CAM with a quantitative Pointing Game against expert boxes:
  * RSNA internal test positives (boxes of the RSNA radiologists);
  * VinDr-CXR external positives, if VinDr is an external site (boxes drawn for
    Consolidation or Lung Opacity by any of the readers, pooled; SAP A.12).
Output: analysis/xai.json, top-level keys = RSNA (unchanged), key "vindr" = VinDr.

    python -m cxrrel.xai --config configs/default.yaml --seed 0
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.special import expit

from .config import is_synthetic, load_config, out_path, paper_path
from .data import build_cohort, make_dataset, scaled_boxes
from .models import gradcam_target_layer, load_checkpoint
from .splits import get_split


class _Single(torch.nn.Module):
    """Wrap a 1-logit model as a 2-logit model so CAM targets class 1."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        z = self.m(x)
        return torch.cat([-z, z], 1)


def is_flat(cam: np.ndarray) -> bool:
    """A constant map (e.g. all zeros) has no peak: it localises nothing."""
    return not np.isfinite(cam).all() or float(np.ptp(cam)) == 0.0


def pointing_hit(cam: np.ndarray, boxes, tol: float) -> bool:
    if is_flat(cam):            # argmax would default to pixel (0, 0): never a hit
        return False
    yx = np.unravel_index(np.argmax(cam), cam.shape)
    y, x = yx
    for bx, by, bw, bh in boxes:
        if bx - tol <= x <= bx + bw + tol and by - tol <= y <= by + bh + tol:
            return True
    return False


def energy_in_boxes(cam: np.ndarray, boxes) -> float:
    m = np.zeros_like(cam, bool)
    for bx, by, bw, bh in boxes:
        m[int(max(by, 0)):int(by + bh), int(max(bx, 0)):int(bx + bw)] = True
    tot = cam.sum()
    return float(cam[m].sum() / tot) if tot > 0 else float("nan")


def positives_with_boxes(df, max_cases: int, seed: int = 0):
    """Positive images that have at least one box, sampled reproducibly."""
    pos = df[(df.label == 1) & (df.boxes.astype(str) != "[]")]
    return pos.sample(min(max_cases, len(pos)), random_state=seed).reset_index(drop=True)


def summarise_pg(hits: dict, energy: dict, flat: dict | None = None) -> dict:
    """Flat maps count as misses in the Pointing Game; their number is reported."""
    flat = flat or {k: [] for k in hits}
    return {k: dict(pointing_game=float(np.mean(hits[k])) if hits[k] else float("nan"),
                    energy_in_box=(float(np.nanmean(energy[k]))
                                   if np.isfinite(energy[k]).any() else float("nan")),
                    n_cases=len(hits[k]), n_flat_maps=int(sum(flat.get(k, []))))
            for k in hits}


def run_pointing_game(model, cams_fns, pos, size, tol, device, keep=64):
    """Pointing Game over the images of `pos` (cohort rows with boxes)."""
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    tgt = [ClassifierOutputTarget(1)]
    ds = make_dataset(pos, train=False)
    hits = {k: [] for k in cams_fns}
    energy = {k: [] for k in cams_fns}
    flat = {k: [] for k in cams_fns}
    probs, cams = [], []
    for i in range(len(ds)):
        x, _, _ = ds[i]
        x = x[None].to(device)
        with torch.no_grad():
            probs.append(float(expit(model(x).item())))
        boxes = scaled_boxes(pos.iloc[i], size)
        cs = {k: fn(input_tensor=x, targets=tgt)[0] for k, fn in cams_fns.items()}
        for k, c in cs.items():
            hits[k].append(pointing_hit(c, boxes, tol))
            energy[k].append(energy_in_boxes(c, boxes))
            flat[k].append(is_flat(c))
        if i < keep:
            cams.append((i, cs["gradcam"], cs["scorecam"]))
    return summarise_pg(hits, energy, flat), np.array(probs), cams


def main():
    from pytorch_grad_cam import GradCAM, ScoreCAM

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_cases", type=int, default=300)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    if cfg["train_site"] != "rsna":
        raise SystemExit("Pointing Game needs RSNA boxes (train_site: rsna).")

    bb = cfg["train"]["main_backbone"]
    size = cfg["preprocess"]["img_size"]
    tol = cfg["xai"]["pointing_tolerance_px"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_checkpoint(out_path(cfg, "runs", f"{bb}_seed{a.seed}", "best.pt"),
                            bb, cfg["train"]["dropout"]).to(device).eval()
    wrapped = _Single(model).eval()
    layer = [gradcam_target_layer(model, bb)]

    fns = {"gradcam": GradCAM(model=wrapped, target_layers=layer),
           "scorecam": ScoreCAM(model=wrapped, target_layers=layer)}

    df = get_split(cfg, build_cohort(cfg, "rsna"))
    test = df[df.split == "test"].reset_index(drop=True)
    pos = positives_with_boxes(test, a.max_cases)
    res, probs, cams = run_pointing_game(model, fns, pos, size, tol, device)
    if "vindr" in cfg["external_sites"]:
        vpos = positives_with_boxes(build_cohort(cfg, "vindr"), a.max_cases)
        res["vindr"], _, _ = run_pointing_game(model, fns, vpos, size, tol, device, keep=0)
        res["vindr"]["boxes"] = "Consolidation or Lung Opacity, all readers pooled"
    res["synthetic"] = is_synthetic(cfg)
    out_path(cfg, "analysis", "xai.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    # Figure: 4 real test positives (2 highest / 2 lowest predicted prob)
    avail = [i for i, _, _ in cams]
    order = sorted(avail, key=lambda i: -probs[i])
    pick = order[:2] + order[-2:]
    fig, axes = plt.subplots(2, len(pick), figsize=(2.3 * len(pick), 4.8))
    for j, i in enumerate(pick):
        _, c_g, c_s = next(t for t in cams if t[0] == i)
        img = np.asarray(Image.open(pos.iloc[i]["cache_path"]))
        for r, (c, nm) in enumerate(((c_g, "Grad-CAM"), (c_s, "Score-CAM"))):
            ax = axes[r, j]
            ax.imshow(img, cmap="gray")
            ax.imshow(c, cmap="jet", alpha=0.35)
            for bx, by, bw, bh in scaled_boxes(pos.iloc[i], size):
                ax.add_patch(patches.Rectangle((bx, by), bw, bh, fill=False,
                                               ec="white", lw=1.2, ls="--"))
            yx = np.unravel_index(np.argmax(c), c.shape)
            ax.plot(yx[1], yx[0], "w+", ms=10, mew=2)
            ax.set_xticks([]), ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(nm)
            if r == 0:
                ax.set_title(f"p = {probs[i]:.2f}", fontsize=9)
    if res["synthetic"]:
        fig.suptitle("SYNTHETIC SMOKE TEST - NOT REAL DATA", color="red")
    fig.tight_layout()
    fig.savefig(paper_path(cfg, "figures", "fig_saliency.png"), dpi=200)


if __name__ == "__main__":
    main()
