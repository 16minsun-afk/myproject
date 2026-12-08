"""Audit, train, resume, or test the six-class YOLO26s recycling detector."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("RECYCLE_PROJECT", HERE.parent)).resolve()
WORKSPACE = PROJECT / "six5000"
NAMES = ["pet_bottle", "glass", "plastic_film", "paper", "can", "plastic_other"]
PREVIOUS = PROJECT / "runs/recycling6_20261129_141137_907dfd0b/weights/best_min_ap50.pt"


def digest(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def inspect_pair(pair):
    from yolo_runner import read_boxes

    image, label = map(Path, pair)
    return digest(image), digest(label), read_boxes(label, len(NAMES))


def audit(data, extra_test=None):
    from ultralytics.data.base import BaseDataset
    from ultralytics.data.utils import check_det_dataset, img2label_paths
    from yolo_runner import ordered_names

    config = check_det_dataset(data, autodownload=False)
    if ordered_names(config["names"]) != NAMES:
        raise ValueError(f"Expected IDs 0–5 in this order: {NAMES}")
    seen = {}
    audit_hash = hashlib.sha256()
    extra_hash = hashlib.sha256()
    stats = {}
    split_inputs = {split: config[split] for split in ("train", "val", "test")}
    if extra_test is not None:
        split_inputs["extra_test"] = str(extra_test)
    for split, source in split_inputs.items():
        # Use the same image resolver and image-to-label convention as the installed trainer.
        images = BaseDataset.get_img_files(SimpleNamespace(fraction=1.0, prefix=""), source)
        pointers = img2label_paths(images)
        if len(set(pointers)) != len(pointers):
            raise ValueError(f"{split}: at least one image was repeated or shares a label file.")
        positives, boxes = Counter(), Counter()
        rows = []
        with ThreadPoolExecutor(max_workers=8) as pool:
            for image, (image_hash, label_hash, objects) in zip(images, pool.map(inspect_pair, zip(images, pointers))):
                if image_hash in seen:
                    prior_split, prior_image = seen[image_hash]
                    raise ValueError(f"Duplicate photograph across {prior_split}/{split}: {prior_image}, {image}")
                seen[image_hash] = (split, image)
                positives.update(cid for cid, count in enumerate(objects) if count)
                boxes.update({cid: count for cid, count in enumerate(objects)})
                rows.append(f"{split}/{image_hash}/{label_hash}\n")
        split_hash = extra_hash if split == "extra_test" else audit_hash
        for row in sorted(rows):
            split_hash.update(row.encode("ascii"))
        stats[split] = {"images": len(images), "positive_photos": [positives[i] for i in range(6)],
                        "boxes": [boxes[i] for i in range(6)]}
        print(split, json.dumps(stats[split]), flush=True)
        if split != "extra_test" and min(positives[i] for i in range(6)) == 0:
            raise ValueError(f"{split}: every target class needs at least one real annotation.")
    report = {"data": str(data), "sha256": audit_hash.hexdigest(), "classes": NAMES, "splits": stats,
              "all_5000": min(stats["train"]["positive_photos"]) >= 5000}
    if extra_test is not None:
        if not sum(stats["extra_test"]["boxes"]):
            raise ValueError("Extra test set has no annotated objects of interest.")
        report["extra_test_sha256"] = extra_hash.hexdigest()
    return report


def checkpoint(report, output, trainer):
    from yolo_runner import measure, show_ap

    epoch = int(trainer.epoch) + 1
    val = report["splits"]["val"]
    counts = val["boxes"]
    if trainer.validator.seen != val["images"] or list(map(int, trainer.validator.metrics.nt_per_class)) != counts:
        raise RuntimeError("Validator scored different images or boxes from the audited split. Inspect the run warnings.")
    rows, summary = measure(trainer.validator.metrics, NAMES, counts)
    record = {"split": "val", "epoch": epoch, **summary, "per_class": rows}
    print(f"Epoch {epoch} validation AP50 | {show_ap(rows)}", flush=True)
    save_json(output / "per_epoch" / f"{epoch:04d}.json", record)
    if not summary["all_classes_measured"]:
        return
    minimum = min(row["AP50"] for row in rows)
    best_record = output / "best_min_ap50.json"
    if best_record.is_file():
        saved = json.loads(best_record.read_text(encoding="utf-8"))
        if minimum <= saved["min_ap50"]:
            return
    weight = output / "weights" / "best_min_ap50.pt"
    temp = weight.with_suffix(".tmp")
    shutil.copyfile(trainer.last, temp)
    temp.replace(weight)
    save_json(best_record, {**record, "min_ap50": minimum, "weights_sha256": digest(weight)})


def evaluate(data, weights, report, args):
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from yolo_runner import measure, ordered_names

    class CountValidator(DetectionValidator):
        def finalize_metrics(self):
            super().finalize_metrics()
            self.metrics.scored_images = self.seen

    model = YOLO(str(weights))
    if ordered_names(model.names) != NAMES:
        raise ValueError("Selected test checkpoint uses unexpected class IDs.")
    split = "test"
    if args.extra_test_images:
        import yaml
        from ultralytics.data.utils import check_det_dataset

        split = "extra_test"
        cfg = check_det_dataset(data, autodownload=False)
        extra_cfg = {"train": cfg["train"], "val": cfg["val"], "test": str(args.extra_test_images), "names": NAMES}
        data = args.project / "inputs" / (report["sha256"][:12] + "_" + report["extra_test_sha256"][:12] + ".yaml")
        data.parent.mkdir(parents=True, exist_ok=True)
        data.write_text(yaml.safe_dump(extra_cfg, sort_keys=False), encoding="utf-8")
    metrics = model.val(validator=CountValidator, data=str(data), split="test", imgsz=args.imgsz,
                        batch=args.batch, device=args.device, workers=0, rect=False, conf=.001,
                        iou=.7, nms=True, agnostic_nms=False, quantize=None, max_det=300,
                        plots=True, project=str(args.project.resolve()), name=args.name, exist_ok=False)
    expected = report["splits"][split]
    if metrics.scored_images != expected["images"] or list(map(int, metrics.nt_per_class)) != expected["boxes"]:
        raise RuntimeError("Number of test images or ground-truth boxes scored differs from audit.")
    rows, summary = measure(metrics, NAMES, expected["boxes"])
    result = {**summary, "split": split, "images": metrics.scored_images, "per_class": rows,
              "weights_sha256": digest(weights), "dataset_sha256": report["sha256"],
              "imgsz": args.imgsz, "fixed_canvas": True, "all_5000": report["all_5000"]}
    if args.extra_test_images:
        result.update(extra_test_sha256=report["extra_test_sha256"], extra_test_images=str(args.extra_test_images))
    output = Path(metrics.save_dir) / "per_class.json"
    save_json(output, result)
    print(json.dumps(result, indent=2), flush=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=WORKSPACE / "dataset/data.yaml")
    parser.add_argument("--project", type=Path, default=WORKSPACE / "runs")
    parser.add_argument("--project-root", type=Path, default=PROJECT, help="Existing six-class PyCharm project.")
    parser.add_argument("--initial-weights", type=Path)
    parser.add_argument("--name", help="New run's folder name.")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--lr0", type=float, default=.00045)
    parser.add_argument("--device", default="0")
    parser.add_argument("--partial", action="store_true", help="Explicitly allow a labelled pilot below 5,000/class.")
    parser.add_argument("--require-fingerprint", help="Require this SHA256 of actual images and labels before running.")
    parser.add_argument("--extra-test-images", type=Path, help="Optional new-source holdout directory or YOLO image list for --test.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--resume", type=Path, metavar="LAST_PT")
    mode.add_argument("--test", type=Path, metavar="SELECTED_PT")
    args = parser.parse_args(argv)
    if args.extra_test_images:
        if not args.test:
            parser.error("--extra-test-images requires --test and a validation-selected checkpoint.")
        args.extra_test_images = args.extra_test_images.resolve(strict=True)
    if min(args.epochs, args.batch, args.imgsz) < 1 or args.workers < 0 or args.patience < 0 or args.lr0 <= 0:
        parser.error("Invalid training parameters.")
    if args.name and (Path(args.name).name != args.name or args.name in (".", "..")):
        parser.error("--name must be a single run-folder name.")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(HERE / "runtime"))
    project_root = args.project_root.resolve(strict=True)
    # The same box checks and AP implementation as the installed 6-class project.
    sys.path.insert(0, str(project_root))
    from yolo_runner import NAMES as installed_names, ordered_names
    if installed_names != NAMES:
        raise ValueError(f"Expected the installed six-class yolo_runner.py in {project_root}.")
    import torch
    import ultralytics
    from ultralytics import YOLO, utils
    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable for the chosen device.")
    if (project_root / "weights/yolo26n.pt").is_file():
        utils.WEIGHTS_DIR = project_root / "weights"
    data = args.data.resolve(strict=True)
    report = audit(data, args.extra_test_images)
    if args.require_fingerprint and report["sha256"] != args.require_fingerprint:
        raise ValueError("Dataset contents differ from the approved dataset fingerprint.")
    if not report["all_5000"] and not args.partial:
        raise ValueError("Fewer than 5,000 distinct training photos for a class. See positive_photos.")
    if args.check:
        print("Verified", report["sha256"], "5,000 per class:", report["all_5000"], flush=True)
        return report
    args.project = args.project.resolve()
    args.name = args.name or datetime.now().strftime("six5000_%Y%m%d_%H%M%S")
    if args.test:
        return evaluate(data, args.test.resolve(strict=True), report, args)
    if args.resume:
        weight = args.resume.resolve(strict=True)
        out = weight.parent.parent
        previous = json.loads((out / "dataset_audit.json").read_text(encoding="utf-8"))
        if previous["sha256"] != report["sha256"] or weight.name != "last.pt":
            raise ValueError("Resume requires the original dataset and last.pt.")
    else:
        previous_weights = project_root / PREVIOUS.relative_to(PROJECT)
        released_weights = HERE / "models/recycling6_yolo26s.pt"
        default = next((candidate for candidate in (previous_weights, released_weights) if candidate.is_file()),
                       project_root / "weights/yolo26s.pt")
        weight = (args.initial_weights or default).resolve(strict=True)
        out = args.project / args.name
        out.mkdir(parents=True, exist_ok=False)
        save_json(out / "dataset_audit.json", report)
        save_json(out / "experiment.json", {"start_weights": str(weight), "start_weights_sha256": digest(weight),
                  "torch": str(torch.__version__), "ultralytics": ultralytics.__version__, "device": args.device,
                  "gpu": torch.cuda.get_device_name(int(args.device)) if args.device.isdigit() else args.device,
                  "dataset_sha256": report["sha256"], "all_5000": report["all_5000"]})
    model = YOLO(str(weight))
    if model.task != "detect" or model.model.yaml.get("scale") != "s":
        raise ValueError("Expected a YOLO26s detection checkpoint.")
    if args.resume and (model.ckpt.get("epoch", -1) < 0 or model.ckpt.get("optimizer") is None):
        raise ValueError("This checkpoint has finished training. Start a new named experiment to fine-tune it.")

    def verify_head(trainer):
        if trainer.model.model[-1].nc != 6 or ordered_names(trainer.model.names) != NAMES:
            raise ValueError("Trained head/IDs do not match 6-class dataset.")
    model.add_callback("on_train_start", verify_head)
    model.add_callback("on_model_save", lambda trainer: checkpoint(report, out, trainer))
    if args.resume:
        model.train(resume=True, data=str(data), save_dir=str(out), device=args.device,
                    batch=args.batch, imgsz=args.imgsz, workers=args.workers)
    else:
        model.train(data=str(data), project=str(args.project), name=args.name, exist_ok=True,
                    epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
                    workers=args.workers, patience=args.patience, optimizer="AdamW", lr0=args.lr0,
                    lrf=.07, warmup_epochs=1, close_mosaic=min(3, args.epochs), amp=True, cache=False,
                    val=True, save=True, plots=True, deterministic=True, seed=42, resume=False)
    save_json(out / "train_completed.json", {"epoch": int(model.trainer.epoch) + 1,
              "dataset_sha256": report["sha256"], "selected_weights": "weights/best_min_ap50.pt"})
    return out


if __name__ == "__main__":
    main()
