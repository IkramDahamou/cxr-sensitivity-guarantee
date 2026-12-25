"""Foundation-model comparator (SAP v1.1, A.1): frozen BiomedCLIP image encoder +
logistic-regression probe. C is chosen on the internal val split among
C_GRID; a single deterministic fit (no seeds to average).

    pip install open_clip_torch
    python -m cxrrel.biomedclip_probe --config configs/default.yaml

Writes predictions in the same format as predict.py under
outputs/preds/biomedclip_probe_seed0/, so analyze.py applies exactly the same
post-hoc protocol (T, threshold, conformal quantiles on RSNA cal) and every
criterion. Also writes probe.json (chosen C, val AUROC per C) and caches the
image embeddings (features/<set>.npy) so that a re-run does not recompute them.

Limitation (SAP A.11): BiomedCLIP was pre-trained on PubMed Central figure-caption
pairs; overlap with the public images used here is possible and cannot be checked.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .config import load_config, out_path
from .predict import eval_sets

HUB = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
C_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0)      # SAP A.1 (frozen)
RUN = "biomedclip_probe_seed0"


def fit_probe(Xtr, ytr, Xva, yva, grid=C_GRID):
    """Select C on validation AUROC (first best on ties, i.e. the most
    regularised), then return (C, {C: val AUROC}, classifier fitted on train)."""
    scores = {}
    for C in grid:
        clf = LogisticRegression(C=C, max_iter=5000, random_state=0).fit(Xtr, ytr)
        scores[C] = float(roc_auc_score(yva, clf.decision_function(Xva)))
    best = max(grid, key=lambda c: (scores[c], -c))
    clf = LogisticRegression(C=best, max_iter=5000, random_state=0).fit(Xtr, ytr)
    return best, scores, clf


@torch.no_grad()
def features(model, preprocess, df, device, bs=64) -> np.ndarray:
    out = []
    paths = df["cache_path"].tolist()
    for i in range(0, len(paths), bs):
        ims = [preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + bs]]
        z = model.encode_image(torch.stack(ims).to(device))
        out.append(torch.nn.functional.normalize(z, dim=-1).float().cpu())
    return torch.cat(out).numpy()


def main():
    import open_clip

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = open_clip.create_model_from_pretrained(HUB)
    model = model.to(device).eval()

    sets = eval_sets(cfg)
    from .data import build_cohort
    from .splits import get_split
    dev = get_split(cfg, build_cohort(cfg, cfg["train_site"]))
    sets = {"internal_train": dev[dev.split == "train"], **sets}

    def feats(name, df):
        f = out_path(cfg, "preds", RUN, "features", f"{name}.npy")
        uid_f = f.with_suffix(".uids.txt")
        if f.exists() and uid_f.exists() and uid_f.read_text().split("\n") == list(df["uid"]):
            return np.load(f)
        X = features(model, preprocess, df, device)
        np.save(f, X.astype(np.float32))
        uid_f.write_text("\n".join(df["uid"]))
        return X

    X = {name: feats(name, df) for name, df in sets.items()}
    C, scores, clf = fit_probe(X["internal_train"], sets["internal_train"]["label"].values,
                               X["internal_val"], sets["internal_val"]["label"].values)
    for name, df in sets.items():
        if name == "internal_train":
            continue
        pd.DataFrame({"uid": df["uid"].values, "label": df["label"].values,
                      "logit": clf.decision_function(X[name])}).to_csv(
            out_path(cfg, "preds", RUN, f"{name}.csv"), index=False)
    info = dict(model=HUB, C=C, val_auroc_by_C={str(k): v for k, v in scores.items()},
                n_train=int(len(sets["internal_train"])))
    out_path(cfg, "preds", RUN, "probe.json").write_text(json.dumps(info, indent=2))
    print(f"BiomedCLIP probe: C={C}, val AUROC={scores[C]:.4f}")


if __name__ == "__main__":
    main()
