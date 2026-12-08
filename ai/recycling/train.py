"""Start a six-class YOLO26s run from PyCharm's Run button, or use --check."""
import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from yolo_runner import DATA, INITIAL_WEIGHTS, NAMES, ROOT, RUNS, check_inputs, measure, ordered_names, show_ap, write_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", "--show-config", action="store_true", help="Check project data, initial model and GPU.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1:
        parser.error("epochs and batch must be positive")
    splits = ("train", "val", "test") if args.check else ("train", "val")
    stats = check_inputs(splits=splits)
    for split in splits:
        if min(stats[split][1]) == 0:
            raise ValueError(f"{split} has no ground-truth boxes for one or more of the six target classes.")
    from ultralytics import YOLO, utils

    model = YOLO(str(INITIAL_WEIGHTS.resolve(strict=True)))
    if model.task != "detect" or len(model.names) != 80 or model.model.yaml.get("scale") != "s":
        raise ValueError("Expected the original COCO-pretrained YOLO26s at weights/yolo26s.pt.")
    amp = (ROOT / "weights" / "yolo26n.pt").is_file()
    if amp:
        # Ultralytics looks in WEIGHTS_DIR for its local AMP reference model.
        utils.WEIGHTS_DIR = ROOT / "weights"
    print(f"Model: YOLO26s | weights: {INITIAL_WEIGHTS}", flush=True)
    print(f"epochs={args.epochs}  imgsz=640  batch={args.batch}  lr0=0.001  AMP={amp}", flush=True)
    print(f"Run directories: {RUNS} | goal: AP50 >= 85% for every class", flush=True)
    if args.check:
        print("Checks passed.", flush=True)
        return

    # Ultralytics builds the detection head from the class count in data.yaml.
    def check_head(trainer):
        if trainer.model.model[-1].nc != len(NAMES) or ordered_names(trainer.model.names) != NAMES:
            raise ValueError("Training model class IDs differ from data.yaml.")
        print(f"Training head: {len(NAMES)} classes | {NAMES}", flush=True)

    model.add_callback("on_train_start", check_head)
    best_min = -1.0
    def record_epoch(trainer):
        nonlocal best_min
        epoch = trainer.epoch + 1
        rows, report = measure(trainer.validator.metrics, NAMES, stats["val"][1])
        out = Path(trainer.save_dir)
        write_rows(out / "val_per_class_per_epoch.csv", [dict(epoch=epoch, **row) for row in rows], append=True)
        print(f"Epoch {epoch} | val AP50 | {show_ap(rows)}", flush=True)
        if report["all_classes_measured"]:
            minimum = min(row["AP50"] for row in rows)
            if minimum > best_min:
                target = out / "weights" / "best_min_ap50.pt"
                tmp = target.with_suffix(".tmp")
                shutil.copyfile(trainer.last, tmp)
                tmp.replace(target)
                best_min = minimum
                (out / "best_min_ap50.json").write_text(json.dumps(
                    dict(epoch=epoch, split="val", min_AP50=minimum, per_class=rows, **report),
                    indent=2, allow_nan=False), encoding="utf-8")

    model.add_callback("on_model_save", record_epoch)
    name = f"recycling6_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    model.train(data=str(DATA), project=str(RUNS), name=name, exist_ok=False,
                epochs=args.epochs, batch=args.batch, imgsz=640, device=0, workers=0,
                optimizer="AdamW", lr0=0.001, lrf=0.05, warmup_epochs=1, close_mosaic=8,
                seed=42, patience=12, amp=amp, cache=False, val=True, save=True, resume=False)
    print(f"New run: {model.trainer.save_dir}", flush=True)
    print(f"Best validation fitness: {model.trainer.best}", flush=True)
    print(f"Best minimum class AP50: {Path(model.trainer.save_dir) / 'weights' / 'best_min_ap50.pt'}", flush=True)


if __name__ == "__main__":
    main()
