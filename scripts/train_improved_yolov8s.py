import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "best_snack_after_added.pt"
DEFAULT_DATA = ROOT / "configs" / "data.yaml"
CBAM_YAML = ROOT / "models" / "yolov8s_cbam.yaml"


def find_data_yaml():
    candidates = [
        DEFAULT_DATA,
        ROOT / "data.yaml",
        ROOT / "configs" / "snack_data.yaml",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    found = sorted(ROOT.rglob("data.yaml"))
    return found[0] if found else DEFAULT_DATA


def run_command(args, dry_run=False):
    printable = " ".join(str(x) for x in args)
    print(printable)
    if dry_run:
        return 0
    return subprocess.call(args, cwd=str(ROOT))


def train_baseline_improved(args):
    data_yaml = Path(args.data) if args.data else find_data_yaml()
    if not data_yaml.exists():
        print(f"data.yaml not found: {data_yaml}")
        print("Please place your dataset yaml at configs/data.yaml or pass --data path/to/data.yaml")
        if not args.dry_run:
            return 2

    if not Path(args.model).exists():
        print(f"Base model not found: {args.model}")
        return 2

    cmd = [
        "yolo", "detect", "train",
        f"model={args.model}",
        f"data={data_yaml}",
        f"epochs={args.epochs}",
        f"imgsz={args.imgsz}",
        f"batch={args.batch}",
        f"freeze={args.freeze}",
        f"lr0={args.lr0}",
        f"cls={args.cls}",
        f"box={args.box}",
        f"dfl={args.dfl}",
        f"close_mosaic={args.close_mosaic}",
        f"name={args.name}",
    ]
    return run_command(cmd, dry_run=args.dry_run)


def train_cbam(args):
    data_yaml = Path(args.data) if args.data else find_data_yaml()
    if not data_yaml.exists():
        print(f"data.yaml not found: {data_yaml}")
        print("Please place your dataset yaml at configs/data.yaml or pass --data path/to/data.yaml")
        if not args.dry_run:
            return 2

    if not CBAM_YAML.exists():
        print(f"CBAM yaml not found: {CBAM_YAML}")
        return 2

    print("CBAM is optional. Some Ultralytics versions cannot parse custom modules until CBAM is registered.")
    print("If this branch fails, use train_baseline_improved; it is the stable YOLOv8s-CAS training path.")

    cmd = [
        "yolo", "detect", "train",
        f"model={CBAM_YAML}",
        f"data={data_yaml}",
        f"epochs={args.epochs}",
        f"imgsz={args.imgsz}",
        f"batch={args.batch}",
        f"lr0={args.lr0}",
        f"cls={args.cls}",
        f"box={args.box}",
        f"dfl={args.dfl}",
        f"close_mosaic={args.close_mosaic}",
        f"name={args.name}",
    ]
    return run_command(cmd, dry_run=args.dry_run)


def main():
    parser = argparse.ArgumentParser(description="Train improved snack YOLOv8s variants.")
    parser.add_argument("--mode", choices=["train_baseline_improved", "train_cbam"], default="train_baseline_improved")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--data", default="")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--freeze", type=int, default=10)
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--cls", type=float, default=1.3)
    parser.add_argument("--box", type=float, default=7.5)
    parser.add_argument("--dfl", type=float, default=1.5)
    parser.add_argument("--close_mosaic", type=int, default=10)
    parser.add_argument("--name", default="")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    if args.name == "":
        args.name = "snack_yolov8s_cas" if args.mode == "train_baseline_improved" else "snack_yolov8s_cbam"

    if not args.dry_run and shutil.which("yolo") is None:
        print("Ultralytics yolo command was not found. Activate your venv or install ultralytics first.")
        return 2

    print("GPU reminder: training on CPU is very slow. Rent/enable GPU before running without --dry_run.")
    print("If GPU memory is insufficient, rerun with --batch 8.")

    if args.mode == "train_baseline_improved":
        return train_baseline_improved(args)
    return train_cbam(args)


if __name__ == "__main__":
    sys.exit(main())
