"""Run this file in the existing PyCharm project to train or watch the six-class detector."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from filelock import FileLock, Timeout

from recycle6_5000_tools.transfer_checkpoint import latest_import, sync_checkpoint

# 완료된 실험의 가중치에서 이어서 학습할 최대 추가 에포크입니다.
EPOCHS = 96
BASE_NAME = "recycle6_5k"
CLASSES = ["pet_bottle", "glass", "plastic_film", "paper", "can", "plastic_other"]
KOREAN = ["페트병", "유리", "비닐", "종이", "캔", "일반 플라스틱"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def active(job):
    lock = job / "active.lock"
    if not lock.is_file():
        return False
    try:
        with FileLock(str(lock), timeout=0):
            return False
    except Timeout:
        return True


def jobs(folder):
    root = folder / "runs/jobs"
    if not root.is_dir():
        return []
    results = [p for p in root.iterdir() if p.is_dir() and (p.name == BASE_NAME or p.name.startswith(BASE_NAME + "_pycharm_"))]
    return sorted(results, key=lambda p: p.name, reverse=True)


def choose_workspace(project, requested):
    local = (requested or project / "six5000").resolve()
    if not (local / "dataset/READY.json").is_file() or not (local / "dataset/data.yaml").is_file():
        raise FileNotFoundError(
            f"Prepare images, labels and data.yaml in {local / 'dataset'}, then run "
            "recycle6_5000_tools/run_when_ready.py --mark-ready."
        )
    return local


def check_ready(workspace):
    dataset = workspace / "dataset"
    info = read(dataset / "READY.json")
    counts = info["splits"]["train"]["positive_photos"]
    if (info["classes"] != CLASSES or len(counts) != 6 or min(counts) < 5000
            or hashlib.sha256((dataset / "data.yaml").read_bytes()).hexdigest() != info["yaml_sha256"]):
        raise ValueError("준비된 데이터의 클래스 순서, 사진 수 또는 data.yaml 체크섬이 맞지 않습니다.")
    print("학습 데이터  " + " / ".join(f"{name} {n:,}장" for name,n in zip(KOREAN,counts)), flush=True)
    print(f"서로 다른 학습 사진 {info['splits']['train']['images']:,}장  |  {dataset / 'data.yaml'}", flush=True)
    return info["dataset_sha256"]


def select_job(workspace, fingerprint):
    candidates = jobs(workspace)
    for job in candidates:
        plan = job / "plan.json"
        if active(job) and (not plan.exists() or read(plan)["dataset_sha256"] == fingerprint):
            return "watch", job
    for job in candidates:
        plan, status = job / "plan.json", job / "status.json"
        if plan.is_file() and read(plan)["dataset_sha256"] != fingerprint:
            continue
        if status.is_file():
            if read(status).get("stage") != "complete":
                return "resume", job
            break
    name = BASE_NAME if not candidates else BASE_NAME + datetime.now().strftime("_pycharm_%Y%m%d_%H%M%S_%f")
    return "start", workspace / "runs/jobs" / name


def starting_weights(workspace, project, fingerprint):
    """Choose the latest completed expansion block or the original six-class validation-selected model."""
    options = []
    portable = latest_import(workspace, fingerprint)
    if portable:
        receipt = read(portable[0].parent / "checkpoint.json")
        options.append((int(receipt["training_completed"]), receipt["source_time_ns"], *portable))
    for prev in jobs(workspace):
        out = workspace / "runs" / prev.name
        complete = out / "train_completed.json"
        if not complete.is_file() or read(complete).get("dataset_sha256") != fingerprint:
            continue
        report = read(out / "best_min_ap50.json")
        weights = out / "weights/best_min_ap50.pt"
        if [r["name"] for r in report["per_class"]] != CLASSES:
            raise ValueError(f"완료한 실험의 클래스 순서가 다릅니다. {prev.name}")
        with weights.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != report["weights_sha256"]:
                raise ValueError(f"완료한 실험과 체크포인트의 해시가 다릅니다. {weights}")
        options.append((1, complete.stat().st_mtime_ns, weights, int(report["epoch"]), "프로젝트 5,000장 실험"))
    if options:
        return max(options, key=lambda val: val[:2])[2:]
    prior = project / "runs/recycling6_20261129_141137_907dfd0b"
    if not (prior / "best_min_ap50.json").is_file():
        raise FileNotFoundError(
            "No previous six-class checkpoint found. Supply --initial-weights PATH "
            "to start a new run from an existing six-class YOLO26s checkpoint."
        )
    report = read(prior / "best_min_ap50.json")
    if [r["name"] for r in report["per_class"]] != CLASSES:
        raise ValueError("이전 6클래스 실험의 클래스 순서가 다릅니다.")
    return (prior/"weights/best_min_ap50.pt").resolve(strict=True), int(report["epoch"]), "최초 확장 전 6클래스 실험"


def restore_stopped_run(old, workspace, fingerprint):
    """Transfer an interrupted external run once, so its optimizer resumes against the physical local data."""
    if not old or jobs(workspace):
        return
    for job in jobs(old):
        out = old/"runs"/job.name
        if (out/"train_completed.json").is_file():
            return
        plan, last = job/"plan.json", out/"weights/last.pt"
        if not plan.is_file() or read(plan).get("dataset_sha256") != fingerprint or not last.is_file():
            continue
        try:
            guard = FileLock(str(job/"active.lock"),timeout=0)
            with guard:
                if (out/"train_completed.json").exists():
                    return
                target = workspace/"runs"/job.name
                if target.exists():
                    raise FileExistsError(f"기존 로컬 학습 폴더를 보존했습니다. {target}")
                with tempfile.TemporaryDirectory(prefix=".resume-",dir=workspace/"runs") as tmp:
                    stage = Path(tmp)
                    shutil.copytree(out,stage/"run")
                    jobdir = stage/"job"
                    jobdir.mkdir()
                    for filename in ("plan.json","status.json","console.log"):
                        if (job/filename).is_file():
                            shutil.copy2(job/filename, jobdir/filename)
                    if read(stage/"run/dataset_audit.json")["sha256"] != fingerprint:
                        raise ValueError("중단된 실험의 데이터 지문이 다릅니다.")
                    (stage/"run").rename(target)
                    try:
                        jobdir.rename(workspace/"runs/jobs"/job.name)
                    except BaseException:
                        target.rename(stage/"run")
                        raise
            print(f"중단된 실험을 프로젝트에 복사했습니다. {target}",flush=True)
        except Timeout:
            pass
        return


def verify_model(weights):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    config = model.model.yaml
    if (model.task != "detect" or config.get("scale") != "s" or Path(config.get("yaml_file", "")).stem != "yolo26s"
            or [model.names[i] for i in range(len(model.names))] != CLASSES):
        raise ValueError(f"검사한 가중치가 YOLO26s 6클래스 모델과 맞지 않습니다. {weights}")


def run():
    # Ultralytics uses Unicode progress bars; PyCharm and redirected output must use the same encoding.
    os.environ["PYTHONIOENCODING"] = "utf-8"
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8",errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--previous-workspace", type=Path, help="Optional external job to watch or transfer.")
    parser.add_argument("--initial-weights", type=Path, help="Six-class YOLO26s weights for a new run.")
    parser.add_argument("--once", action="store_true", help="Read the current log once without starting or resuming.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Maximum epochs for a new run.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    project = args.project.resolve(strict=True)
    workspace = choose_workspace(project,args.workspace)
    previous = args.previous_workspace.resolve() if args.previous_workspace else None
    if previous is not None and (previous == workspace or not (previous/"runs/jobs").is_dir()):
        previous = None
    fingerprint = check_ready(workspace)
    toolkit = project/"recycle6_5000_tools"
    if not (toolkit/"run_when_ready.py").is_file():
        toolkit = workspace
    def watch(job, once=False):
        observed = job.parent.parent.parent
        print(f"진행 기록  {job/'console.log'}", flush=True)
        cmd = [sys.executable, "-u", str(toolkit/"watch_progress.py"), "--workspace", str(observed), "--name", job.name]
        return subprocess.call(cmd + (["--once"] if once else []))
    if args.once:
        all_jobs = jobs(workspace) + (jobs(previous) if previous else [])
        existing = sorted((p for p in all_jobs if (p/"console.log").is_file()),
                          key=lambda p: (p/"console.log").stat().st_mtime_ns,reverse=True)
        if existing:
            return watch(existing[0], True)
        print("아직 시작한 학습이 없습니다.")
        return 0
    job_root = workspace / "runs/jobs"
    job_root.mkdir(parents=True, exist_ok=True)
    # All PyCharm runs for this dataset coordinate before picking a name or claiming an interrupted job.
    with FileLock(str(job_root/"pycharm_dispatch.lock")):
        action, job = select_job(workspace, fingerprint)
        if previous and action != "watch":
            old_action, old_job = select_job(previous, fingerprint)
            if old_action == "watch":
                action, job = "watch",old_job
            else:
                sync_checkpoint(previous,workspace,fingerprint)
                restore_stopped_run(previous,workspace,fingerprint)
                action, job = select_job(workspace, fingerprint)
        proc = None
        if action != "watch":
            plan_file = job/"plan.json"
            plan = read(plan_file) if plan_file.is_file() else {}
            cmd = [sys.executable,"-u",str(toolkit/"run_when_ready.py"),"--project",str(workspace/"runs"),
                   "--project-root",str(project),"--data",str(workspace/"dataset/data.yaml"),"--name",job.name,
                   "--epochs",str(plan.get("epochs",args.epochs)), "--patience",str(plan.get("patience",6)),
                   "--imgsz",str(plan.get("imgsz",640)), "--lr0",str(plan.get("lr0",.00045))]
            if action == "start":
                if args.initial_weights is None:
                    initial, epoch, origin = starting_weights(workspace,project,fingerprint)
                else:
                    initial, epoch, origin = args.initial_weights.resolve(strict=True), "?", "--initial-weights"
                verify_model(initial)
                print(f"이어학습의 시작 가중치  {initial}  ({origin} 검증 선택 에포크 {epoch})",flush=True)
                print("이 가중치에서 새 학습 구간을 시작합니다. 에포크와 옵티마이저는 새로 시작합니다.",flush=True)
                cmd += ["--initial-weights",str(initial)]
            else:
                checkpoint = workspace/"runs"/job.name/"weights/last.pt"
                if checkpoint.is_file() and not (checkpoint.parent.parent/"train_completed.json").is_file():
                    print(f"동일 실험을 이어갑니다. 가중치, 에포크, 옵티마이저 복원  {checkpoint}",flush=True)
                elif plan.get("start_weights"):
                    print(f"기존 구간의 시작 가중치  {plan['start_weights']}",flush=True)
                if plan.get("start_weights"):
                    cmd += ["--initial-weights",plan["start_weights"]]
            state = job/"status.json"
            old_mtime = state.stat().st_mtime_ns if state.is_file() else None
            print(f"{'학습 재개' if action=='resume' else '새 학습 시작'}  {job.name}  |  최대 {plan.get('epochs',args.epochs)}에포크",flush=True)
            proc = subprocess.Popen(cmd,cwd=workspace)
            # Only hand the decision to the next click after the underlying trainer has acquired its own job lock.
            while proc.poll() is None:
                if state.is_file() and state.stat().st_mtime_ns != old_mtime and active(job):
                    break
                time.sleep(.25)
    if action == "watch":
        print(f"실행 중인 학습에 연결합니다  {job.name}", flush=True)
        observed = job.parent.parent.parent
        experiment = observed/"runs"/job.name/"experiment.json"
        if experiment.is_file():
            print(f"이 구간의 시작 가중치  {read(experiment).get('start_weights')}",flush=True)
        result = watch(job)
        if previous and observed == previous:
            sync_checkpoint(previous, workspace, fingerprint)
        return result
    return proc.wait()


if __name__ == "__main__":
    sys.exit(run())
