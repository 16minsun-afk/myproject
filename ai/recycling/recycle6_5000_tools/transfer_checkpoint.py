"""Make a standalone local copy of a validation-selected YOLO26s checkpoint."""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

CLASSES = ["pet_bottle", "glass", "plastic_film", "paper", "can", "plastic_other"]
WEIGHTS = "best_min_ap50.pt"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def _check_model(path):
    from ultralytics import YOLO

    model = YOLO(str(path), verbose=False)
    config = model.model.yaml
    if (model.task != "detect" or config.get("scale") != "s" or
            Path(config.get("yaml_file", "")).stem != "yolo26s" or
            model.names != dict(enumerate(CLASSES))):
        raise ValueError(f"Expected a six-class YOLO26s detection checkpoint: {path}")


def _validated_receipt(record, fingerprint):
    counts = record.get("train_positive_photos")
    epoch = record.get("epoch")
    stamp = record.get("source_time_ns")
    run = record.get("origin_run")
    return (record.get("format") == 1 and record.get("dataset_sha256") == fingerprint
            and record.get("classes") == CLASSES
            and isinstance(counts, list) and len(counts) == 6 and all(type(n) is int and n >= 5000 for n in counts)
            and isinstance(run, str) and run and Path(run).name == run
            and type(epoch) is int and epoch > 0 and type(stamp) is int and stamp > 0
            and type(record.get("training_completed")) is bool
            and bool(re.fullmatch(r"[0-9a-f]{64}", str(record.get("weights_sha256", "")))))


def _source(report_path, fingerprint):
    run = report_path.parent
    audit_path = run / "dataset_audit.json"
    if not audit_path.is_file():
        return None
    audit = _read(audit_path)
    if audit.get("sha256") != fingerprint:
        return None
    counts = audit["splits"]["train"]["positive_photos"]
    if audit.get("all_5000") is not True or audit.get("classes") != CLASSES:
        raise ValueError(f"Incorrect dataset audit in {run.name}")
    report = _read(report_path)
    classes = report["per_class"]
    if (report.get("split") != "val" or report.get("all_classes_measured") is not True
            or [r["class_id"] for r in classes] != list(range(6))
            or [r["name"] for r in classes] != CLASSES
            or not all(isinstance(r.get("AP50"), (float, int)) and math.isfinite(r["AP50"])
                       and 0 <= r["AP50"] <= 1 for r in classes)
            or not math.isclose(min(r["AP50"] for r in classes), report["min_ap50"], abs_tol=1e-8)):
        raise ValueError(f"Invalid validation AP50 record in {run.name}")
    completed_path = run / "train_completed.json"
    complete = completed_path.is_file()
    if complete:
        final = _read(completed_path)
        if (final.get("dataset_sha256") != fingerprint or final.get("epoch", 0) < report["epoch"]
                or Path(final.get("selected_weights", "")).as_posix() != "weights/" + WEIGHTS):
            raise ValueError(f"Completion receipt differs from the checkpoint in {run.name}")
    stamp = (completed_path if complete else report_path).stat().st_mtime_ns
    record = {"format": 1, "dataset_sha256": fingerprint, "weights_sha256": report["weights_sha256"],
              "classes": CLASSES, "train_positive_photos": counts, "origin_run": run.name,
              "epoch": report["epoch"], "training_completed": complete, "source_time_ns": stamp}
    if not _validated_receipt(record, fingerprint):
        raise ValueError(f"Invalid provenance for {run.name}")
    return (record, run / "weights" / WEIGHTS)


def _rank(record):
    return record["training_completed"], record["source_time_ns"], record["origin_run"], record["epoch"]


def _result(path, record):
    state = "완료" if record["training_completed"] else "진행 중 선정본"
    return path, record["epoch"], f"5,000장 학습 {state} · {record['origin_run']}"


def latest_import(local: Path, fingerprint: str) -> tuple[Path, int, str] | None:
    """Return the newest verified completed copy, or a provisional copy if necessary."""
    if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ValueError("Expected a SHA-256 dataset fingerprint.")
    candidates = []
    for receipt in (Path(local) / "checkpoints").glob("*/checkpoint.json"):
        if receipt.parent.name.startswith("."):
            continue
        try:
            record = _read(receipt)
            if _validated_receipt(record, fingerprint):
                candidates.append((record, receipt.with_name(WEIGHTS)))
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    for record, path in sorted(candidates, key=lambda item: _rank(item[0]), reverse=True):
        if path.is_file() and _digest(path) == record["weights_sha256"]:
            return _result(path, record)
        print(f"Ignoring damaged imported weights: {path}", file=sys.stderr)
    return None


def _copy(source, record, local):
    root = local / "checkpoints"
    root.mkdir(parents=True, exist_ok=True)
    body = (json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    final = root / hashlib.sha256(body).hexdigest()[:32]
    if not final.exists():
        with tempfile.TemporaryDirectory(dir=root, prefix=".pending-") as temp:
            stage = Path(temp) / "snapshot"
            stage.mkdir()
            staged_file = stage / WEIGHTS
            shutil.copyfile(source, staged_file)
            if _digest(staged_file) != record["weights_sha256"]:
                raise ValueError(f"Source bytes no longer match the selected epoch in {record['origin_run']}")
            _check_model(staged_file)
            (stage / "checkpoint.json").write_bytes(body)
            try:
                stage.rename(final)
            except OSError:
                if not final.is_dir():
                    raise
    # A second process may have just published this identical snapshot.
    if (final / "checkpoint.json").read_bytes() != body or _digest(final / WEIGHTS) != record["weights_sha256"]:
        raise ValueError(f"The immutable imported checkpoint is damaged: {final}")
    return _result(final / WEIGHTS, record)


def sync_checkpoint(external: Path, local: Path, fingerprint: str) -> tuple[Path, int, str] | None:
    """Retain previous good copies and atomically install a current verified source."""
    external, local = Path(external).resolve(), Path(local).resolve()
    prior = latest_import(local, fingerprint)
    if external == local:
        return prior
    for attempt in range(3):
        candidates = []
        for report in (external / "runs").glob("*/best_min_ap50.json"):
            source = _source(report, fingerprint)
            if source is not None:
                candidates.append(source)
        if not candidates:
            return prior
        record, weights = max(candidates, key=lambda item: _rank(item[0]))
        if prior and _rank(_read(prior[0].with_name("checkpoint.json"))) >= _rank(record):
            return prior
        try:
            return _copy(weights, record, local)
        except (FileNotFoundError, ValueError):
            # The trainer atomically replaces weights and the selection record separately.
            if record["training_completed"] or attempt == 2:
                raise
            time.sleep(.2)
    return prior
