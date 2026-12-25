"""Inputs are found at fixed depth, never by a recursive search of /kaggle/input
(each recursive search took about 3 h on Kaggle, 2026-12-23)."""
import json
import subprocess
import sys
from pathlib import Path

import yaml

from cxrrel.kaggle_paths import find_all, find_glob, find_one

ROOT = Path(__file__).resolve().parent.parent


def _touch(p: Path, text: str = "x"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def _kaggle_tree(tmp: Path) -> Path:
    inp = tmp / "input"
    rsna = inp / "competitions" / "rsna-pneumonia-detection-challenge"
    _touch(rsna / "stage_2_train_labels.csv", "patientId,x,y,width,height,Target\n")
    imgs = rsna / "stage_2_train_images"
    for i in range(600):                       # an image folder: never listed
        _touch(imgs / f"{i}.dcm")
    _touch(imgs / "sub" / "stage_2_train_labels.csv")          # decoy
    vd = inp / "competitions" / "vinbigdata-chest-xray-abnormalities-detection"
    _touch(vd / "train.csv", "image_id,class_name,class_id,rad_id,x_min\n")
    _touch(vd / "train" / "a.dicom")
    chex = inp / "datasets" / "ashery" / "chexpert"
    _touch(chex / "train.csv", "Path,Sex,Age,Frontal/Lateral,AP/PA,Pneumonia\n")
    _touch(chex / "valid.csv", "Path,Sex,Age,Frontal/Lateral,AP/PA,Pneumonia\n")
    for i in range(600):                       # patient folders: never listed
        (chex / "train" / f"patient{i:05d}").mkdir(parents=True)
    _touch(chex / "train" / "patient00001" / "train.csv")      # decoy, deep
    ck = inp / "datasets" / "ikramdah" / "jhir-checkpoints"
    for s in range(3):
        _touch(ck / "runs" / f"resnet50_seed{s}" / "best.pt")
    _touch(ck / "splits" / "rsna_split.csv")
    _touch(inp / "datasets" / "ikramdah" / "jhir-code" / "code" / "cxrrel" / "__init__.py")
    return inp


def test_fixed_depth_lookups(tmp_path):
    inp = _kaggle_tree(tmp_path)
    hits = find_all("train.csv", inp)
    assert [h.parent.name for h in hits] == [
        "vinbigdata-chest-xray-abnormalities-detection", "chexpert"] or \
        sorted(h.parent.name for h in hits) == sorted(
        ["vinbigdata-chest-xray-abnormalities-detection", "chexpert"])
    assert len(find_all("stage_2_train_labels.csv", inp)) == 1     # decoy unseen
    sp = find_one("splits/rsna_split.csv", "split", inp)
    assert sp.parent.parent.name == "jhir-checkpoints"
    for s in range(3):
        find_one(f"runs/resnet50_seed{s}/best.pt", "checkpoint", inp)
    assert find_glob("valid*.csv", inp)[0].parent.name == "chexpert"


def test_find_one_stops_on_duplicates(tmp_path):
    inp = _kaggle_tree(tmp_path)
    _touch(inp / "datasets" / "ikramdah" / "cxr-v2-outputs" / "splits" / "rsna_split.csv")
    try:
        find_one("splits/rsna_split.csv", "split", inp)
    except SystemExit as e:
        assert "found 2" in str(e)
    else:
        raise AssertionError("duplicates must stop the run")


def test_autoconfig_on_kaggle_layout(tmp_path):
    inp = _kaggle_tree(tmp_path)
    out = tmp_path / "kaggle.yaml"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "kaggle_autoconfig.py"),
                        str(inp), str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    cfg = yaml.safe_load(out.read_text())
    assert cfg["external_sites"] == ["chexpert", "vindr"]
    assert cfg["sites"]["rsna"]["root"].endswith("rsna-pneumonia-detection-challenge")
    assert cfg["sites"]["chexpert"]["root"].endswith("chexpert")
    assert cfg["sites"]["vindr"]["root"].endswith("vinbigdata-chest-xray-abnormalities-detection")


def test_no_recursive_search_in_kaggle_code():
    for f in ("run_on_kaggle.ipynb", "run_r7_on_kaggle.ipynb"):
        path = ROOT / f if (ROOT / f).exists() else ROOT / "notebooks" / f
        nb = json.loads(path.read_text(encoding="utf-8"))
        code = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        assert "rglob" not in code and "os.walk" not in code, f
    assert "rglob" not in (ROOT / "scripts" / "kaggle_autoconfig.py").read_text()
