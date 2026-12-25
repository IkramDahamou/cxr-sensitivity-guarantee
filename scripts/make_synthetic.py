"""Create a TINY synthetic copy of the RSNA / CheXpert / PadChest folder
layouts to smoke-test the pipeline end to end (file parsing, splits,
training, inference, analysis, report). The images are noise with a
bright blob for positives. Every root receives a marker file, and the
report generator watermarks anything computed from it.

NEVER use these numbers in a manuscript.

    python scripts/make_synthetic.py --out /tmp/synthetic
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

MARKER = "SYNTHETIC_DATA_DO_NOT_PUBLISH"


def fake_image(rng, positive, size=128, box=None):
    img = rng.normal(0.45, 0.12, (size, size))
    yy, xx = np.mgrid[0:size, 0:size]
    img -= 0.15 * np.exp(-(((xx - 0.3 * size) / (0.13 * size)) ** 2 + ((yy - 0.5 * size) / (0.25 * size)) ** 2))
    img -= 0.15 * np.exp(-(((xx - 0.7 * size) / (0.13 * size)) ** 2 + ((yy - 0.5 * size) / (0.25 * size)) ** 2))
    if positive:
        if box is None:
            cx, cy = rng.uniform(0.25, 0.75) * size, rng.uniform(0.3, 0.7) * size
        else:
            cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
        img += 0.35 * np.exp(-(((xx - cx) / (0.08 * size)) ** 2 + ((yy - cy) / (0.08 * size)) ** 2))
    return np.clip(img, 0, 1)


def write_dicom(path, arr, sex, age, view):
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.PatientSex, ds.PatientAge, ds.ViewPosition = sex, f"{age:03d}Y", view
    ds.Modality, ds.PhotometricInterpretation = "CR", "MONOCHROME2"
    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel, ds.BitsAllocated, ds.BitsStored, ds.HighBit = 1, 8, 8, 7
    ds.PixelRepresentation = 0
    ds.PixelData = (arr * 255).astype(np.uint8).tobytes()
    ds.save_as(str(path), enforce_file_format=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_rsna", type=int, default=400)
    ap.add_argument("--n_ext", type=int, default=200)
    a = ap.parse_args()
    out = Path(a.out)
    rng = np.random.default_rng(0)
    S = 128

    # ---- RSNA ----
    r = out / "rsna"
    (r / "stage_2_train_images").mkdir(parents=True, exist_ok=True)
    (r / MARKER).write_text("synthetic")
    lines = ["patientId,x,y,width,height,Target"]
    for i in range(a.n_rsna):
        pid = f"synth{i:05d}"
        pos = rng.random() < 0.3
        sex = "F" if rng.random() < 0.45 else "M"
        age = int(rng.integers(5, 90))
        box = None
        if pos:
            box = [float(rng.uniform(20, 70)), float(rng.uniform(30, 70)), 30.0, 30.0]
            lines.append(f"{pid},{box[0] * 8},{box[1] * 8},{box[2] * 8},{box[3] * 8},1")
        else:
            lines.append(f"{pid},,,,,0")
        img = fake_image(rng, pos, S, box)
        img = np.array(Image.fromarray((img * 255).astype(np.uint8)).resize((S * 8, S * 8))) / 255.0
        write_dicom(r / "stage_2_train_images" / f"{pid}.dcm", img, sex, age,
                    "PA" if rng.random() < 0.5 else "AP")
    (r / "stage_2_train_labels.csv").write_text("\n".join(lines) + "\n")

    # ---- CheXpert-small ----
    c = out / "CheXpert-v1.0-small"
    (c / MARKER).parent.mkdir(parents=True, exist_ok=True)
    (c / MARKER).write_text("synthetic")
    hdr = ("Path,Sex,Age,Frontal/Lateral,AP/PA,No Finding,Enlarged Cardiomediastinum,"
           "Cardiomegaly,Lung Opacity,Lung Lesion,Edema,Consolidation,Pneumonia,"
           "Atelectasis,Pneumothorax,Pleural Effusion,Pleural Other,Fracture,Support Devices")
    for split, n in (("train", a.n_ext), ("valid", 20)):
        rows = [hdr]
        for i in range(n):
            pid = f"patient{(i if split == 'train' else 90000 + i):05d}"
            rel = f"CheXpert-v1.0-small/{split}/{pid}/study1/view1_frontal.jpg"
            p = out / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            u = rng.random()
            pneu = "1.0" if u < 0.15 else ("-1.0" if u < 0.2 else "")
            cons = "1.0" if rng.random() < 0.05 else ""
            pos = pneu == "1.0" or cons == "1.0"
            Image.fromarray((fake_image(rng, pos, 160) * 255).astype(np.uint8)).save(p, quality=90)
            sex = "Female" if rng.random() < 0.45 else "Male"
            rows.append(f"{rel},{sex},{int(rng.integers(18, 90))},Frontal,AP,,,,,,,{cons},{pneu},,,,,,")
        (c / f"{split}.csv").write_text("\n".join(rows) + "\n")

    # ---- PadChest ----
    pc = out / "padchest"
    (pc / "images" / "0").mkdir(parents=True, exist_ok=True)
    (pc / MARKER).write_text("synthetic")
    rows = ["ImageID,ImageDir,StudyDate_DICOM,StudyID,PatientID,PatientBirth,"
            "PatientSex_DICOM,ViewPosition_DICOM,Projection,MethodProjection,Labels,MethodLabel"]
    for i in range(a.n_ext):
        iid = f"img{i:05d}.png"
        pos = rng.random() < 0.12
        img16 = (fake_image(rng, pos, 200) * 65535).astype(np.uint16)
        Image.fromarray(img16).save(pc / "images" / "0" / iid)
        labels = "['pneumonia']" if pos else "['normal']"
        rows.append(f"{iid},0,20150612,s{i},p{i},{int(rng.integers(1925, 2005))},"
                    f"{'F' if rng.random() < 0.5 else 'M'},POSTEROANTERIOR,PA,Manual review,"
                    f"\"{labels}\",Physician")
    (pc / "PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv").write_text("\n".join(rows) + "\n")
    # ---- VinDr-CXR (Kaggle VinBigData layout: train.csv + train/<image_id>.dicom) ----
    v = out / "vindr"
    (v / "train").mkdir(parents=True, exist_ok=True)
    (v / MARKER).write_text("synthetic")
    rows = ["image_id,class_name,class_id,rad_id,x_min,y_min,x_max,y_max"]
    for i in range(a.n_ext):
        iid = f"vd{i:05d}"
        n_pos = int(rng.choice([0, 1, 2, 3], p=[0.80, 0.06, 0.07, 0.07]))   # readers marking opacity
        for k, rad in enumerate(("R8", "R9", "R10")):
            if k < n_pos:
                cls = "Lung Opacity" if rng.random() < 0.6 else "Consolidation"
                cid = 7 if cls == "Lung Opacity" else 4
                rows.append(f"{iid},{cls},{cid},{rad},40,50,120,140")
            else:
                rows.append(f"{iid},No finding,14,{rad},,,,")
        img = fake_image(rng, n_pos >= 2, S)
        img = np.array(Image.fromarray((img * 255).astype(np.uint8)).resize((S * 8, S * 8))) / 255.0
        sex = "F" if rng.random() < 0.5 else ("M" if rng.random() < 0.9 else "O")
        write_dicom(v / "train" / f"{iid}.dicom", img, sex, int(rng.integers(18, 90)), "PA")
    (v / "train.csv").write_text("\n".join(rows) + "\n")
    print(json.dumps({"rsna": str(r), "chexpert": str(c), "padchest": str(pc), "vindr": str(v)}, indent=2))


if __name__ == "__main__":
    main()
