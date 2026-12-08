"""Local paths, dataset checks and AP50 reporting shared by train.py and evaluate.py."""
import csv
import math
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets" / "recycling6" / "data.yaml"
INITIAL_WEIGHTS = ROOT / "weights" / "yolo26s.pt"
RUNS = ROOT / "runs"
NAMES = ["pet_bottle", "glass", "plastic_film", "paper", "can", "plastic_other"]
TARGET = 0.85
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def ordered_names(names):
    if isinstance(names, dict):
        by_id = {int(k): v for k, v in names.items()}
        if sorted(by_id) != list(range(len(by_id))):
            raise ValueError(f"Class IDs must start at 0 and be consecutive: {names}")
        return [by_id[i] for i in range(len(by_id))]
    return list(names)


def read_boxes(label, nc):
    counts = [0] * nc
    for number, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw_id, *coords = line.split()
            cid = int(raw_id)
            x, y, w, h = map(float, coords)
            if not 0 <= cid < nc or not all(math.isfinite(v) for v in (x, y, w, h)):
                raise ValueError("invalid ID or non-finite coordinate")
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError("invalid normalized xywh")
            if min(x-w/2, y-h/2) < -1e-5 or max(x+w/2, y+h/2) > 1.00001:
                raise ValueError("box extends beyond image")
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{label}:{number}: {exc}") from exc
        counts[cid] += 1
    return counts


def check_inputs(data=DATA, names=None, splits=("train", "val", "test")):
    """Check every image/label pair and YOLO box in each requested split."""
    import torch

    names = NAMES if names is None else names
    config = yaml.safe_load(data.read_text(encoding="utf-8-sig"))
    if ordered_names(config["names"]) != names or config.get("nc", len(names)) != len(names):
        raise ValueError(f"{data} must define these class IDs in order: {names}")
    if config.get("path") not in (None, "", "."):
        raise ValueError(f"Use the portable data.yaml with split paths relative to {data.parent}")
    print(f"Python: {sys.executable}\nDataset: {data}", flush=True)
    print("ID order: " + " / ".join(f"{i} {n}" for i, n in enumerate(names)), flush=True)
    stats = {}
    for split in splits:
        root = data.parent
        img_dir, lbl_dir = root / "images" / split, root / "labels" / split
        pictures = [p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        images = {p.relative_to(img_dir).with_suffix("") for p in pictures}
        labels = {p.relative_to(lbl_dir).with_suffix(""): p for p in lbl_dir.rglob("*.txt")}
        if len(pictures) != len(images):
            raise ValueError(f"{split}: multiple images share the same label filename")
        if not images or images != labels.keys():
            missing = set(images).symmetric_difference(labels)
            raise ValueError(f"{split}: missing image or label; examples: {sorted(missing)[:4]}")
        if (root / config[split]).resolve(strict=True) != img_dir.resolve():
            raise ValueError(f"Unexpected {split} layout: {config[split]}")
        counts = [0] * len(names)
        for label in labels.values():
            boxes = read_boxes(label, len(names))
            counts = [total + n for total, n in zip(counts, boxes)]
        print(f"{split}: {len(images):,} images / boxes by ID {counts}", flush=True)
        stats[split] = (len(images), counts)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select the GPU-enabled project .venv in PyCharm.")
    print(f"GPU: {torch.cuda.get_device_name(0)} (PyTorch {torch.__version__})", flush=True)
    return stats


def measure(metrics, names, counts):
    positions = {int(cid): i for i, cid in enumerate(metrics.box.ap_class_index)}
    rows = []
    for cid, name in enumerate(names):
        i = positions.get(cid)
        values = [None] * 4
        status = "no_ground_truth" if not counts[cid] else "unmeasured"
        if counts[cid] > 0 and i is not None:
            measured = list(map(float, metrics.box.class_result(i)))
            if all(math.isfinite(v) for v in measured):
                values = measured
                status = "pass" if values[2] >= TARGET else "below_target"
        rows.append(dict(class_id=cid, name=name, instances=counts[cid],
                         precision=values[0], recall=values[1], AP50=values[2],
                         AP50_95=values[3], status=status))
    complete = all(r["AP50"] is not None for r in rows)
    mean = sum(r["AP50"] for r in rows)/len(rows) if complete else None
    return rows, dict(target_AP50=TARGET, measured_mAP50=mean, all_classes_measured=complete,
                      overall_target_met=mean >= TARGET if complete else None,
                      every_class_target_met=all(r["status"] == "pass" for r in rows) if complete else None)


def write_rows(path, rows, append=False):
    header = not append or not path.is_file()
    with path.open("a" if append else "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if header:
            writer.writeheader()
        writer.writerows(rows)


def show_ap(rows):
    return " | ".join(f"{r['name']} {r['AP50']:.1%}" if r["AP50"] is not None
                      else f"{r['name']} {r['status']}" for r in rows)
