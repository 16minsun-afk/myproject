"""PyCharm Run: wait for a qualified dataset, fine-tune YOLO26s, then evaluate the selected epoch."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock, Timeout

import train


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Tee:
    def __init__(self, screen, log):
        self.screen = screen
        self.log = log

    def write(self, text):
        self.log.write(text)
        self.screen.write(text)
        return len(text)

    def flush(self):
        self.log.flush()
        self.screen.flush()

    def __getattr__(self, key):
        return getattr(self.screen, key)


def mark(data, marker, project_root):
    # train.main --check hashes the actual images and labels and refuses deficient classes.
    report = train.main(["--data", str(data), "--project-root", str(project_root), "--device", "cpu", "--check"])
    record = {"created_utc": utc(), "dataset_sha256": report["sha256"],
              "yaml_sha256": train.digest(data), "classes": report["classes"], "splits": report["splits"]}
    with FileLock(str(marker) + ".lock", timeout=60):
        train.save_json(marker, record)
    print(f"Ready for training: {marker}", flush=True)


def run(args, directory, marker):
    status_path = directory / "status.json"
    gpu_lock = None

    def status(stage, **extra):
        train.save_json(status_path, {"stage": stage, "updated_utc": utc(), "pid": os.getpid(), **extra})
        print(f"{utc()}  {stage}", flush=True)

    try:
        status("waiting_for_ready", marker=str(marker))
        while not marker.is_file():
            time.sleep(10)
        approval = read(marker)
        dataset_sha = approval["dataset_sha256"]
        if approval["classes"] != train.NAMES or len(approval["splits"]["train"]["positive_photos"]) != 6:
            raise ValueError("The ready marker is for a different class mapping.")
        if min(approval["splits"]["train"]["positive_photos"]) < 5000 or train.digest(args.data) != approval["yaml_sha256"]:
            raise ValueError("The ready marker does not match a qualified dataset.")
        if args.device.isdigit():
            gpu_lock = FileLock(str(directory.parent / f"gpu_{args.device}.lock"))
            status("waiting_for_gpu", device=args.device)
            gpu_lock.acquire()

        plan = dict(dataset_sha256=dataset_sha, epochs=args.epochs, patience=args.patience, lr0=args.lr0,
                    imgsz=args.imgsz, start_weights=str(args.initial_weights) if args.initial_weights else None)
        plan_path = directory / "plan.json"
        previous_plan = read(plan_path) if plan_path.is_file() else None
        if previous_plan is not None and previous_plan != plan:
            raise ValueError("This job name belongs to a different dataset or training plan. Choose a new --name.")
        out = args.project / args.name
        if out.exists() and previous_plan is None:
            raise FileExistsError(f"A separate training run already owns {out}. Choose a new --name.")
        train.save_json(plan_path, plan)
        common = ["--data", str(args.data), "--project-root", str(args.project_root),
                  "--require-fingerprint", dataset_sha, "--project", str(args.project),
                  "--batch", str(args.batch), "--workers", str(args.workers), "--imgsz", str(args.imgsz),
                  "--device", args.device]
        test_receipt = directory / "test.json"
        complete = out / "train_completed.json"
        last = out / "weights/last.pt"
        if complete.is_file():
            if read(complete)["dataset_sha256"] != dataset_sha:
                raise ValueError("Completed run and ready dataset differ.")
        else:
            if out.exists() and not last.is_file():
                # Preserve any diagnostics from a crash before the first checkpoint.
                recovery = directory / f"before_epoch_1_{time.time_ns()}"
                out.rename(recovery)
            if last.is_file():
                status("resuming", checkpoint=str(last))
                train.main([*common, "--resume", str(last)])
            else:
                status("training", directory=str(out))
                options = ["--name", args.name, "--epochs", str(args.epochs), "--patience", str(args.patience),
                           "--lr0", str(args.lr0)]
                if args.initial_weights:
                    options += ["--initial-weights", str(args.initial_weights)]
                train.main([*common, *options])

        selected = out / "weights/best_min_ap50.pt"
        weight_sha = train.digest(selected)
        if test_receipt.is_file():
            receipt = read(test_receipt)
            result = Path(receipt["result"])
            if train.digest(result) != receipt["result_sha256"]:
                raise ValueError("The completed test result differs from the recorded result.")
        else:
            status("testing", checkpoint=str(selected))
            result = train.main([*common, "--name", args.name + "_test", "--test", str(selected)])
            train.save_json(test_receipt, {"result": str(result), "result_sha256": train.digest(result)})
        metrics = read(result)
        if metrics["dataset_sha256"] != dataset_sha or metrics["weights_sha256"] != weight_sha:
            raise ValueError("Evaluation result does not match dataset and selected checkpoint.")
        status("complete", result=str(result), weights=str(selected), measured_mAP50=metrics["measured_mAP50"],
               every_class_target_met=metrics["every_class_target_met"])
    except KeyboardInterrupt:
        status("interrupted")
        raise
    except Exception as exc:
        status("failed", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise
    finally:
        if gpu_lock is not None and gpu_lock.is_locked:
            gpu_lock.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mark-ready", action="store_true", help="Audit the completed dataset, then publish its fingerprint.")
    parser.add_argument("--data", type=Path, default=train.WORKSPACE / "dataset/data.yaml")
    parser.add_argument("--project-root", type=Path, default=train.PROJECT)
    parser.add_argument("--project", type=Path, default=train.WORKSPACE / "runs")
    parser.add_argument("--name", default="recycle6_5k")
    parser.add_argument("--initial-weights", type=Path)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr0", type=float, default=.00045)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in ("", ".", ".."):
        parser.error("--name must be a single run-folder name.")
    if args.device != "cpu" and not args.device.isdigit():
        parser.error("Choose one GPU index or cpu for this laptop job.")
    args.project = args.project.resolve()
    args.data = args.data.resolve()
    marker = args.data.parent / "READY.json"
    if args.mark_ready:
        mark(args.data, marker, args.project_root)
        return
    directory = args.project / "jobs" / args.name
    directory.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(directory / "active.lock"), timeout=0):
            with (directory / "console.log").open("a", encoding="utf-8", buffering=1) as log:
                with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
                    run(args, directory, marker)
    except Timeout:
        parser.exit(2, f"Job {args.name} is already active. Monitor {directory / 'console.log'}\n")


if __name__ == "__main__":
    main()
