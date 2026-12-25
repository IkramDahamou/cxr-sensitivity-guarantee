"""Per-image latency of the full decision pipeline on the current device.

    python -m cxrrel.latency --config configs/default.yaml --runs 100
"""
from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np
import torch
from PIL import Image

from .config import load_config, out_path
from .data import build_cohort, read_image
from .models import load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    bb = cfg["train"]["main_backbone"]
    size = cfg["preprocess"]["img_size"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_checkpoint(out_path(cfg, "runs", f"{bb}_seed{a.seed}", "best.pt"),
                            bb, cfg["train"]["dropout"]).to(device)
    df = build_cohort(cfg, cfg["train_site"]).sample(a.runs + 10, random_state=0,
                                                     replace=True)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    t = {"read_preprocess": [], "inference": [], "decision": []}
    for k, path in enumerate(df["image_path"]):
        t0 = time.perf_counter()
        arr = read_image(path)
        im = Image.fromarray((arr * 255).astype(np.uint8)).resize((size, size))
        x = torch.from_numpy(np.asarray(im, np.float32) / 255.0)[None, None]
        x = ((x.repeat(1, 3, 1, 1).to(device)) - mean) / std
        sync()
        t1 = time.perf_counter()
        with torch.no_grad():
            model.eval()
            z = model(x)
            sync()
            t2 = time.perf_counter()
        p = torch.sigmoid(z / 1.0).item()   # temperature + threshold: same cost as the real T, thr
        _ = p >= 0.5
        t3 = time.perf_counter()
        if k >= 10:  # warm-up
            t["read_preprocess"].append(1e3 * (t1 - t0))
            t["inference"].append(1e3 * (t2 - t1))
            t["decision"].append(1e3 * (t3 - t2))
    tot = np.sum([np.array(v) for v in t.values()], 0)
    res = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)))
           for k, v in t.items()}
    res["total"] = dict(mean=float(tot.mean()), sd=float(tot.std(ddof=1)))
    res["device"] = (torch.cuda.get_device_name(0) if device == "cuda"
                     else platform.processor() or platform.machine())
    out_path(cfg, "analysis", "latency.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
