"""Cohort construction for RSNA, CheXpert, VinDr-CXR and PadChest, image I/O,
resized-image cache and the PyTorch Dataset.

Every cohort table has the same columns:

    uid, site, image_path, label, patient_id, sex, age, view, boxes

`label` is the shared endpoint (pneumonia-type opacity, 1/0) defined in
the config; `boxes` is a JSON list of [x, y, w, h] in original pixels
(RSNA; VinDr-CXR: boxes of the readers who marked a positive class).
"""
from __future__ import annotations

import ast
import io
import json
import re
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import out_path

COLUMNS = ["uid", "site", "image_path", "label", "patient_id", "sex",
           "age", "view", "boxes"]


# ------------------------------------------------------------------
# Image reading
# ------------------------------------------------------------------
def read_image(path: str | Path) -> np.ndarray:
    """Return a 2-D float32 image scaled to [0, 1] (robust percentiles)."""
    path = Path(path)
    if path.suffix.lower() in (".dcm", ".dicom"):
        import pydicom
        ds = pydicom.dcmread(str(path))
        arr = ds.pixel_array.astype(np.float32)
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            arr = arr.max() - arr
    else:
        im = Image.open(path)
        if im.mode in ("RGB", "RGBA", "P", "LA"):
            im = im.convert("L")
        arr = np.asarray(im).astype(np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    lo, hi = np.percentile(arr, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def _norm_sex(v) -> str | float:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = str(v).strip().upper()
    if s in ("M", "MALE"):
        return "M"
    if s in ("F", "FEMALE"):
        return "F"
    return np.nan


def _parse_dicom_age(v) -> float:
    """DICOM AgeString like '058Y' or plain '58'."""
    if v is None:
        return np.nan
    s = str(v).strip().upper()
    m = re.match(r"^(\d+)([DWMY]?)$", s)
    if not m:
        return np.nan
    n, unit = float(m.group(1)), m.group(2) or "Y"
    return {"Y": n, "M": n / 12, "W": n / 52, "D": n / 365}[unit]


# ------------------------------------------------------------------
# Site-specific cohort builders
# ------------------------------------------------------------------
def build_rsna(cfg: dict) -> pd.DataFrame:
    import pydicom
    sc = cfg["sites"]["rsna"]
    root = Path(sc["root"])
    lab = pd.read_csv(root / sc["labels_csv"])
    rows = []
    for pid, g in lab.groupby("patientId", sort=False):
        target = int(g["Target"].max())
        boxes = []
        if target == 1:
            boxes = g[["x", "y", "width", "height"]].dropna().values.tolist()
        img = root / sc["images_dir"] / f"{pid}.dcm"
        ds = pydicom.dcmread(str(img), stop_before_pixels=True)
        rows.append(dict(
            uid=f"rsna:{pid}", site="rsna", image_path=str(img), label=target,
            patient_id=f"rsna:{pid}",
            sex=_norm_sex(getattr(ds, "PatientSex", None)),
            age=_parse_dicom_age(getattr(ds, "PatientAge", None)),
            view=str(getattr(ds, "ViewPosition", "")).strip() or np.nan,
            boxes=json.dumps(boxes)))
    return pd.DataFrame(rows, columns=COLUMNS)


def _chexpert_frontal(cfg: dict) -> pd.DataFrame:
    """All CheXpert rows of the configured CSVs (frontal only if configured),
    in file order, with a resolved absolute image path in `_img`."""
    sc = cfg["sites"]["chexpert"]
    root = Path(sc["root"])
    frames = [pd.read_csv(root / c) for c in sc["csvs"]]
    df = pd.concat(frames, ignore_index=True)
    if sc.get("frontal_only", True):
        df = df[df["Frontal/Lateral"] == "Frontal"]
    # 'CheXpert-v1.0-small/train/...' may sit next to root, inside root, or
    # inside root with the first folder stripped (Kaggle mirrors): detect once.
    first = Path(df["Path"].iloc[0])
    candidates = [lambda p: root.parent / p, lambda p: root / p,
                  lambda p: root / Path(*p.parts[1:])]
    resolve = next((c for c in candidates if c(first).exists()), candidates[0])
    df = df.copy()
    df["_img"] = [str(resolve(Path(p))) for p in df["Path"]]
    return df


def chexpert_endpoint(frame: pd.DataFrame, columns, uncertain: str) -> tuple[pd.DataFrame, pd.Series]:
    """Apply an endpoint definition to CheXpert rows.

    positive  : any of `columns` == 1
    uncertain : any of `columns` == -1 and none == 1
      'ignore' -> uncertain rows are EXCLUDED  (U-Ignore)
      'ones'   -> uncertain rows are POSITIVE  (U-Ones)
      'zeros'  -> uncertain rows are NEGATIVE  (U-Zeros)
    Returns (kept rows, 0/1 label aligned with them)."""
    vals = frame[list(columns)].astype(float)
    pos = (vals == 1).any(axis=1)
    unc = (vals == -1).any(axis=1) & ~pos
    if uncertain == "ignore":
        return frame[~unc], pos[~unc].astype(int)
    if uncertain == "ones":
        return frame, (pos | unc).astype(int)
    if uncertain == "zeros":
        return frame, pos.astype(int)
    raise ValueError(f"unknown uncertain-label policy: {uncertain}")


def _chexpert_rows(frame: pd.DataFrame, labels) -> pd.DataFrame:
    rows = []
    for (_, r), y in zip(frame.iterrows(), labels):
        rel = Path(r["Path"])
        m = re.search(r"patient(\d+)", str(rel))
        rows.append(dict(
            uid=f"chexpert:{rel.as_posix()}", site="chexpert",
            image_path=r["_img"], label=int(y),
            patient_id=f"chexpert:{m.group(1) if m else rel.parts[-3]}",
            sex=_norm_sex(r.get("Sex")), age=float(r.get("Age", np.nan)),
            view=r.get("AP/PA", np.nan), boxes="[]"))
    return pd.DataFrame(rows, columns=COLUMNS)


def chexpert_variant(cfg: dict, columns, uncertain: str, frame=None) -> pd.DataFrame:
    """Cohort (one image per patient = first kept frontal image) under an
    endpoint definition. The primary cohort is the special case of the
    configured endpoint, built in the same order as before:
    endpoint filter first, then first image per patient."""
    frame = _chexpert_frontal(cfg) if frame is None else frame
    kept, y = chexpert_endpoint(frame, columns, uncertain)
    out = _chexpert_rows(kept, y)
    if cfg.get("external_one_image_per_patient", True):
        out = out.drop_duplicates("patient_id", keep="first")
    return out


def build_chexpert(cfg: dict) -> pd.DataFrame:
    ep = cfg["endpoint"]
    return chexpert_variant(cfg, ep["chexpert_positive_columns"],
                            ep.get("chexpert_uncertain", "ignore"))


def build_chexpert_labelvar(cfg: dict) -> pd.DataFrame:
    """Images needed by the label-sensitivity variants (SAP A.3, S1-S3) that are
    NOT in the primary CheXpert cohort. Label is -1 (undefined): the analysis
    re-labels every image with the variant definition, without re-predicting."""
    frame = _chexpert_frontal(cfg)
    ep = cfg["endpoint"]
    primary = chexpert_variant(cfg, ep["chexpert_positive_columns"],
                               ep.get("chexpert_uncertain", "ignore"), frame)
    have = set(primary["uid"])
    extra = []
    for v in cfg["analysis"].get("label_variants", {}).get("chexpert", {}).values():
        c = chexpert_variant(cfg, v["columns"], v["uncertain"], frame)
        extra.append(c[~c["uid"].isin(have)])
    if not extra:
        return pd.DataFrame(columns=COLUMNS)
    out = pd.concat(extra, ignore_index=True).drop_duplicates("uid")
    out["label"] = -1
    out["site"] = "chexpert_labelvar"
    return out[COLUMNS]


def _parse_padchest_labels(s) -> list[str]:
    if not isinstance(s, str):
        return []
    try:
        lst = ast.literal_eval(s)
    except (ValueError, SyntaxError):
        lst = s.strip("[]").split(",")
    return [str(x).strip().strip("'\"").strip().lower() for x in lst]


def build_padchest(cfg: dict) -> pd.DataFrame:
    sc = cfg["sites"]["padchest"]
    ep = cfg["endpoint"]
    root = Path(sc["root"])
    df = pd.read_csv(root / sc["labels_csv"], low_memory=False)
    if sc.get("physician_labelled_only", True):
        df = df[df["MethodLabel"].astype(str).str.strip() == "Physician"]
    df = df[df["Projection"].isin(sc["projections"])]
    positives = {p.lower() for p in ep["padchest_positive_labels"]}
    rows = []
    for _, r in df.iterrows():
        labels = _parse_padchest_labels(r["Labels"])
        if not labels:
            continue
        y = int(any(l in positives for l in labels))
        try:
            year = int(str(int(r["StudyDate_DICOM"]))[:4])
            age = float(year - float(r["PatientBirth"]))
        except (ValueError, TypeError):
            age = np.nan
        img = root / sc["images_dir"] / str(int(r["ImageDir"])) / r["ImageID"]
        rows.append(dict(
            uid=f"padchest:{r['ImageID']}", site="padchest",
            image_path=str(img), label=y,
            patient_id=f"padchest:{r['PatientID']}",
            sex=_norm_sex(r.get("PatientSex_DICOM")), age=age,
            view=r["Projection"], boxes="[]",
            _date=r["StudyDate_DICOM"]))
    out = pd.DataFrame(rows)
    out = out.sort_values(["patient_id", "_date"]).drop(columns="_date")
    return out[COLUMNS]


# ------------------------------------------------------------------
# VinDr-CXR (Kaggle VinBigData release), SAP v1.1 A.2
# ------------------------------------------------------------------
def _valid_age(v) -> float:
    """VinDr DICOM age, same validity rule as scripts/vindr_metadata_check.py
    (SAP A.10): unit Y only, 1..100 years; anything else is missing."""
    if v is None:
        return np.nan
    m = re.fullmatch(r"0*(\d{1,3})([YMWD]?)", str(v).strip().upper())
    if not m:
        return np.nan
    n, unit = int(m.group(1)), m.group(2) or "Y"
    return float(n) if unit == "Y" and 0 < n <= 100 else np.nan


def vindr_endpoint(ann: pd.DataFrame, classes, min_readers: int) -> pd.Series:
    """image_id -> 0/1: positive if at least `min_readers` DISTINCT radiologists
    marked any of `classes` (case-insensitive). Every image in `ann` gets a
    label (images with only 'No finding' or other findings are negative)."""
    cls = {c.strip().lower() for c in classes}
    pos = ann[ann["class_name"].astype(str).str.strip().str.lower().isin(cls)]
    readers = pos.groupby("image_id")["rad_id"].nunique()
    ids = pd.Index(ann["image_id"].unique(), name="image_id")
    return (readers.reindex(ids).fillna(0) >= int(min_readers)).astype(int)


def vindr_boxes(ann: pd.DataFrame, classes) -> dict:
    """image_id -> JSON list of [x, y, w, h] (original pixels) of every box
    drawn for one of `classes`, all readers pooled."""
    cls = {c.strip().lower() for c in classes}
    a = ann[ann["class_name"].astype(str).str.strip().str.lower().isin(cls)]
    a = a.dropna(subset=["x_min", "y_min", "x_max", "y_max"])
    out = {}
    for iid, g in a.groupby("image_id"):
        out[iid] = json.dumps([[float(r.x_min), float(r.y_min),
                                float(r.x_max - r.x_min), float(r.y_max - r.y_min)]
                               for r in g.itertuples()])
    return out


def _vindr_annotations(cfg: dict) -> pd.DataFrame:
    sc = cfg["sites"]["vindr"]
    return pd.read_csv(Path(sc["root"]) / sc["labels_csv"])


def vindr_variant(cfg: dict, classes, min_readers: int, ann=None) -> pd.DataFrame:
    """uid/patient_id/label of VinDr-CXR under an endpoint definition
    (label-sensitivity variants S4/S5 re-label the same images)."""
    ann = _vindr_annotations(cfg) if ann is None else ann
    y = vindr_endpoint(ann, classes, min_readers)
    uid = "vindr:" + y.index.astype(str)
    return pd.DataFrame({"uid": uid, "patient_id": uid, "label": y.values})


def build_vindr(cfg: dict) -> pd.DataFrame:
    """One row per image. VinDr-CXR has no patient identifier: each image is
    its own unit (patient_id = uid). Sex/age/view come from DICOM headers."""
    import pydicom
    sc, ep = cfg["sites"]["vindr"], cfg["endpoint"]
    root = Path(sc["root"])
    ann = _vindr_annotations(cfg)
    y = vindr_endpoint(ann, ep["vindr_positive_classes"], ep["vindr_min_readers"])
    boxes = vindr_boxes(ann, ep["vindr_positive_classes"])
    img_dir = root / sc["images_dir"]
    rows = []
    for iid, lab in y.items():
        img = next((img_dir / f"{iid}{ext}" for ext in (".dicom", ".dcm")
                    if (img_dir / f"{iid}{ext}").exists()), img_dir / f"{iid}.dicom")
        try:
            ds = pydicom.dcmread(str(img), stop_before_pixels=True)
            sex = _norm_sex(getattr(ds, "PatientSex", None))
            age = _valid_age(getattr(ds, "PatientAge", None))
            view = str(getattr(ds, "ViewPosition", "")).strip() or np.nan
        except Exception:          # unreadable header: kept, excluded later if pixels fail
            sex, age, view = np.nan, np.nan, np.nan
        rows.append(dict(uid=f"vindr:{iid}", site="vindr", image_path=str(img),
                         label=int(lab), patient_id=f"vindr:{iid}", sex=sex,
                         age=age, view=view,
                         boxes=boxes.get(iid, "[]") if lab == 1 else "[]"))
    return pd.DataFrame(rows, columns=COLUMNS)


BUILDERS = {"rsna": build_rsna, "chexpert": build_chexpert,
            "padchest": build_padchest, "vindr": build_vindr,
            "chexpert_labelvar": build_chexpert_labelvar}


# ------------------------------------------------------------------
# Cohort + cache API
# ------------------------------------------------------------------
def add_age_group(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    sg = cfg["subgroups"]
    df = df.copy()
    df["age_group"] = pd.cut(df["age"], bins=sg["age_bins"],
                             labels=sg["age_labels"], right=False).astype(object)
    df["subgroup"] = np.where(
        df["sex"].isna() | df["age_group"].isna(), np.nan,
        df["sex"].astype(str) + "|" + df["age_group"].astype(str))
    return df


def _cache_one(row: tuple, cache_root: Path, size: int):
    uid, path = row
    dst = cache_root / (re.sub(r"[^A-Za-z0-9_.-]", "_", uid) + ".png")
    try:
        if dst.exists() and dst.with_suffix(".json").exists():
            meta = json.loads((dst.with_suffix(".json")).read_text())
            return uid, str(dst), meta["h"], meta["w"], None
        arr = read_image(path)
        h, w = arr.shape
        im = Image.fromarray((arr * 255).astype(np.uint8)).resize(
            (size, size), Image.BILINEAR)
        im.save(dst)
        dst.with_suffix(".json").write_text(json.dumps({"h": h, "w": w}))
        return uid, str(dst), h, w, None
    except Exception as e:  # corrupted file, missing file, ...
        return uid, None, None, None, f"{type(e).__name__}: {e}"


def build_cohort(cfg: dict, site: str, rebuild: bool = False) -> pd.DataFrame:
    """Build (or load) the cohort table for `site`, with cached images."""
    csv = out_path(cfg, "cohorts", f"{site}.csv")
    if csv.exists() and not rebuild:
        df = pd.read_csv(csv)
        return add_age_group(df, cfg)

    df = BUILDERS[site](cfg)
    # *_labelvar sets are unions of per-variant cohorts, already one image per
    # patient WITHIN each variant: never de-duplicated again.
    if (site != cfg["train_site"] and not site.endswith("_labelvar")
            and cfg.get("external_one_image_per_patient", True)):
        df = df.drop_duplicates("patient_id", keep="first")

    pp = cfg["preprocess"]
    cache_root = Path(pp["cache_dir"])
    if not cache_root.is_absolute():
        cache_root = Path(cfg["_base_dir"]) / cache_root
    cache_root = cache_root / site / str(pp["img_size"])
    cache_root.mkdir(parents=True, exist_ok=True)

    fn = partial(_cache_one, cache_root=cache_root, size=pp["img_size"])
    items = list(zip(df["uid"], df["image_path"]))
    nw = int(pp.get("num_workers", 4))
    t0 = time.time()
    step = max(1, len(items) // 10)
    print(f"[{site}] caching {len(items)} images ({nw} workers)", flush=True)

    def _progress(i):
        if (i + 1) % step == 0 or i + 1 == len(items):
            print(f"[{site}] cached {i + 1}/{len(items)} "
                  f"({time.time() - t0:.0f} s)", flush=True)

    res = []
    if nw > 1:
        with Pool(nw) as pool:
            for i, r in enumerate(pool.imap(fn, items, chunksize=64)):
                res.append(r)
                _progress(i)
    else:
        for i, it in enumerate(items):
            res.append(fn(it))
            _progress(i)
    meta = pd.DataFrame(res, columns=["uid", "cache_path", "orig_h",
                                      "orig_w", "error"])
    df = df.merge(meta, on="uid", how="left")
    n_err = int(meta["error"].notna().sum())
    if n_err:
        err_csv = out_path(cfg, "cohorts", f"{site}_unreadable.csv")
        df[df["error"].notna()][["uid", "image_path", "error"]].to_csv(
            err_csv, index=False)
        print(f"[{site}] {n_err} unreadable images excluded -> {err_csv}")
    df = df[df["error"].isna()].drop(columns="error")
    df.to_csv(csv, index=False)
    return add_age_group(df, cfg)


def scaled_boxes(row: pd.Series, size: int) -> list[list[float]]:
    boxes = json.loads(row["boxes"]) if isinstance(row["boxes"], str) else []
    sx, sy = size / float(row["orig_w"]), size / float(row["orig_h"])
    return [[x * sx, y * sy, w * sx, h * sy] for x, y, w, h in boxes]


# ------------------------------------------------------------------
# Perturbations for the robustness experiment (applied in [0,1] space)
# ------------------------------------------------------------------
def perturb(img: np.ndarray, kind: str | None, level: float | None,
            rng: np.random.Generator) -> np.ndarray:
    if kind is None:
        return img
    if kind == "gaussian":
        return np.clip(img + rng.normal(0, level, img.shape), 0, 1).astype(np.float32)
    if kind == "jpeg":
        buf = io.BytesIO()
        Image.fromarray((img * 255).astype(np.uint8)).save(
            buf, format="JPEG", quality=int(level))
        buf.seek(0)
        return np.asarray(Image.open(buf)).astype(np.float32) / 255.0
    if kind in ("border_only", "border_occluded"):
        # Shortcut tests on complementary regions. `level` is the relative
        # width of the outer frame (where laterality markers / burnt-in text sit).
        #   border_only     : frame visible, centre replaced by a constant
        #   border_occluded : centre visible, frame replaced by a constant
        # The constant is the mean of the *visible* region, so the masked
        # region leaks no information (not even its mean intensity).
        frame = frame_mask(img.shape, level)
        keep = frame if kind == "border_only" else ~frame
        out = np.full_like(img, img[keep].mean())
        out[keep] = img[keep]
        return out
    raise ValueError(kind)


def frame_mask(shape: tuple[int, int], level: float) -> np.ndarray:
    """Boolean mask, True on the outer frame of relative width `level`."""
    h, w = shape
    bh, bw = max(1, int(h * level)), max(1, int(w * level))
    m = np.zeros((h, w), dtype=bool)
    m[:bh], m[-bh:], m[:, :bw], m[:, -bw:] = True, True, True, True
    return m


# ------------------------------------------------------------------
# Torch dataset
# ------------------------------------------------------------------
def make_dataset(df: pd.DataFrame, train: bool, perturbation=None, seed=0):
    import torch
    from torch.utils.data import Dataset
    import torchvision.transforms.v2 as T

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    aug = T.Compose([
        T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        T.ColorJitter(brightness=0.1, contrast=0.1),
    ]) if train else None

    class _DS(Dataset):
        def __init__(self):
            self.paths = df["cache_path"].tolist()
            self.labels = df["label"].astype(np.float32).tolist()
            self.kind, self.level = perturbation or (None, None)
            self.seed = seed

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            img = np.asarray(Image.open(self.paths[i])).astype(np.float32) / 255.0
            if self.kind is not None:
                rng = np.random.default_rng(self.seed * 1_000_003 + i)
                img = perturb(img, self.kind, self.level, rng)
            x = torch.from_numpy(np.ascontiguousarray(img))[None].repeat(3, 1, 1)
            if aug is not None:
                x = aug(x)
            x = (x - mean) / std
            return x, torch.tensor(self.labels[i]), i

    return _DS()
