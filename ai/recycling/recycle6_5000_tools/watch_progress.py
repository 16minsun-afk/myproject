"""Read the existing PyCharm training log. This program never starts a trainer."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, help="Existing six5000 folder containing runs/jobs.")
    parser.add_argument("--name", default="recycle6_5k")
    parser.add_argument("--once", action="store_true", help="Print the tail and status, then exit.")
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in ("", ".", ".."):
        parser.error("--name must be a run-folder name.")
    workspace = args.workspace or HERE.parent / "six5000"
    job = workspace / "runs/jobs" / args.name
    log = job / "console.log"
    if not log.is_file():
        parser.exit(2, f"Cannot find {log}. Use --workspace to select the active six5000 folder.\n")
    print(f"Watching {log}\n", flush=True)
    state_file = job / "status.json"
    last_stage = None
    with log.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size > 12000:
            stream.seek(size - 12000)
        while True:
            chunk = stream.read()
            if chunk:
                print(chunk.decode("utf-8", "replace"), end="", flush=True)
            try:
                stage = json.loads(state_file.read_text(encoding="utf-8")).get("stage")
            except (FileNotFoundError, json.JSONDecodeError):
                stage = None
            if stage and stage != last_stage:
                print(f"\n[{stage}]", flush=True)
                last_stage = stage
            if args.once or stage in {"complete", "failed", "interrupted"}:
                return
            time.sleep(2)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
