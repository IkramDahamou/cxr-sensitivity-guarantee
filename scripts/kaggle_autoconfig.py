"""Find the datasets attached to a Kaggle notebook (/kaggle/input) and
write configs/kaggle.yaml with the right paths.

    python scripts/kaggle_autoconfig.py [INPUT_DIR] [OUT_YAML]

No recursive search: only the first levels of INPUT_DIR are listed (see
cxrrel/kaggle_paths.py); a recursive search took about 3 hours per call.
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

INPUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/kaggle/input")
HERE = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "configs" / "kaggle.yaml"
sys.path.insert(0, str(HERE))
from cxrrel.kaggle_paths import find_all, find_glob  # noqa: E402


def find(rel: str):
    hits = find_all(rel, INPUT)
    return hits[0] if hits else None


cfg = yaml.safe_load((HERE / "configs" / "default.yaml").read_text())

rsna = find("stage_2_train_labels.csv")
if rsna is None:
    raise SystemExit("RSNA not found: add the competition data "
                     "'rsna-pneumonia-detection-challenge' to the notebook.")
cfg["sites"]["rsna"]["root"] = str(rsna.parent)
print("RSNA     ->", rsna.parent)

ext = []
chex = vindr = None
for p in find_all("train.csv", INPUT):
    with open(p, errors="ignore") as fh:
        head = fh.readline()
    if chex is None and "Frontal/Lateral" in head and "Pneumonia" in head:
        chex = p.parent
    if vindr is None and "class_name" in head and "rad_id" in head:
        vindr = p.parent
if chex is not None:
    cfg["sites"]["chexpert"]["root"] = str(chex)
    csvs = [c for c in ("train.csv", "valid.csv") if (chex / c).exists()]
    cfg["sites"]["chexpert"]["csvs"] = csvs
    ext.append("chexpert")
    print("CheXpert ->", chex)
else:
    print("CheXpert not found (add a 'CheXpert-v1.0-small' dataset to the notebook)")

if vindr is not None:
    cfg["sites"]["vindr"]["root"] = str(vindr)
    ext.append("vindr")
    print("VinDr    ->", vindr)
else:
    print("VinDr-CXR not found (add the competition data "
          "'vinbigdata-chest-xray-abnormalities-detection' to the notebook)")

_pad = find_glob("PADCHEST_chest_x_ray_images_labels_160K*.csv", INPUT)
pad = _pad[0] if _pad else None
if pad is not None:
    cfg["sites"]["padchest"]["root"] = str(pad.parent)
    cfg["sites"]["padchest"]["labels_csv"] = pad.name
    ext.append("padchest")
    print("PadChest ->", pad.parent)

if not ext:
    raise SystemExit("No external site found: at least CheXpert is required.")
cfg["external_sites"] = ext
cfg["output_dir"] = "/kaggle/working/outputs"
cfg["paper_dir"] = "/kaggle/working/paper"
cfg["preprocess"]["cache_dir"] = "/kaggle/working/cache"
cfg["preprocess"]["num_workers"] = 4
out = OUT
out.write_text(yaml.safe_dump(cfg, sort_keys=False))
print("wrote", out)
