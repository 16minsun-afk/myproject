"""Evaluate a selected project checkpoint on validation, or explicitly select --split test."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from yolo_runner import DATA, NAMES, ROOT, RUNS, check_inputs, measure, ordered_names, show_ap, write_rows


def resolve_weights(value):
    choices = [value] if value.is_absolute() else [ROOT / value, RUNS / value]
    for candidate in choices:
        candidate = candidate.resolve()
        if candidate.is_file() and candidate.is_relative_to(RUNS.resolve()):
            return candidate
    raise ValueError(f"Choose a trained checkpoint under {RUNS}: {value}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Run-relative checkpoint path, e.g. recycling6_run/weights/best_min_ap50.pt")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()
    weights = resolve_weights(args.weights)
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect.val import DetectionValidator

    model = YOLO(str(weights))
    names = ordered_names(model.names)
    if names == NAMES:
        data, size, batch, tag = DATA, 640, 8, "recycling6"
    elif names == NAMES[:5]:
        data, size, batch, tag = ROOT / "datasets" / "tr2_5class" / "data.yaml", 640, 4, "tr2"
    else:
        raise ValueError(f"Checkpoint class IDs differ from project class definitions: {names}")
    expected_images, counts = check_inputs(data, names, (args.split,))[args.split]
    class CountValidator(DetectionValidator):
        def finalize_metrics(self):
            super().finalize_metrics()
            self.metrics.scored_image_count = self.seen

    frozen = dict(rect=False, nms=True, agnostic_nms=False, quantize=None) if tag == "recycling6" else {}
    name = f"{tag}_{args.split}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    metrics = model.val(
        validator=CountValidator, data=str(data), split=args.split, imgsz=size, batch=batch, device=0, workers=0,
        conf=0.001, iou=0.7, max_det=300, augment=False, single_cls=False, classes=None, fraction=1.0,
        plots=True, project=str(RUNS), name=name, exist_ok=False, **frozen,
    )
    if metrics.scored_image_count != expected_images or list(map(int, metrics.nt_per_class)) != counts:
        raise RuntimeError("Scored image/label counts differ from the selected split, inspect validation warnings.")
    out = Path(metrics.save_dir)
    rows, result = measure(metrics, names, counts)
    # Preserve original result filenames and fields for existing consumers.
    weights_label = weights.relative_to(RUNS) if weights.is_relative_to(RUNS) else weights.relative_to(ROOT)
    result.update(split=args.split, weights=str(weights_label), target_mAP50=result["target_AP50"],
                  target_met=result["overall_target_met"], images=expected_images, imgsz=size, batch=batch,
                  per_class=rows, fixed_canvas=(tag == "recycling6"),
                  weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    csv_rows = []
    for row in rows:
        csv_rows.append({"split": args.split, "class_id": row["class_id"], "class": row["name"],
                         "precision": row["precision"], "recall": row["recall"], "AP50": row["AP50"],
                         "AP50_95": row["AP50_95"], "instances": row["instances"], "status": row["status"]})
    write_rows(out / "per_class_metrics.csv", csv_rows)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{args.split} AP50 | {show_ap(rows)}", flush=True)
    print(f"Average target met: {result['overall_target_met']} | Every class met target: {result['every_class_target_met']}", flush=True)
    print(f"Evaluation directory: {out}", flush=True)


if __name__ == "__main__":
    main()
