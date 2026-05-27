import argparse
from collections import Counter
from pathlib import Path
import sys

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import snack_app  # noqa: E402


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def str_to_bool(value):
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def iter_images(image_dir):
    for path in sorted(Path(image_dir).rglob("*")):
        if path.suffix.lower() in IMAGE_SUFFIXES:
            yield path


def evaluate_image(path, use_filter=True, imgsz=640):
    image = Image.open(path).convert("RGB")
    candidates = snack_app.run_snack_detection(
        image,
        exclude_list=[],
        include_list=[],
        imgsz=imgsz,
        use_filter=use_filter,
    )

    world_detections = []
    removed = []
    if use_filter:
        world_detections = snack_app.run_world_detection(image)
        detections, removed = snack_app.filter_snack_detections(
            candidates,
            world_detections,
            image.size,
            dynamic_conf=snack_app.ENABLE_DYNAMIC_CONF,
            area_filter=snack_app.ENABLE_AREA_FILTER,
            scene_filter=snack_app.ENABLE_SCENE_FILTER,
        )
    else:
        detections = candidates

    return detections, removed, world_detections


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate snack false positives on an unlabeled negative image folder."
    )
    parser.add_argument("--image_dir", required=True, help="Folder of negative samples, such as people/desks/clutter.")
    parser.add_argument("--use_filter", default="true", help="true for improved mode, false for original mode.")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    if not image_dir.exists():
        print(f"Image directory not found: {image_dir}")
        return 2

    if snack_app.model is None:
        print("Snack model is not loaded. Check models/best_snack_after_added.pt")
        return 2

    print(f"Evaluation snack model: {snack_app.MODEL_PATH}")

    use_filter = str_to_bool(args.use_filter)
    image_paths = list(iter_images(image_dir))

    class_counts = Counter()
    removed_counts = Counter()
    total_detections = 0
    total_removed = 0
    failed = []

    for path in image_paths:
        try:
            detections, removed, _ = evaluate_image(path, use_filter=use_filter, imgsz=args.imgsz)
        except Exception as exc:
            failed.append((path, str(exc)))
            continue

        total_detections += len(detections)
        total_removed += len(removed)

        for det in detections:
            class_counts[det.get("class", "unknown")] += 1
        for det in removed:
            removed_counts[det.get("filter_reason", "unknown")] += 1

    total_images = len(image_paths)
    fp_per_image = total_detections / total_images if total_images else 0.0

    print(f"Total images: {total_images}")
    print(f"Total snack detections: {total_detections}")
    print(f"FP/image: {fp_per_image:.2f}")
    print()
    print("Class FP counts:")
    if class_counts:
        for class_name, count in class_counts.most_common():
            print(f"{class_name}: {count}")
    else:
        print("none")

    if use_filter:
        print()
        print(f"Removed detections: {total_removed}")
        if removed_counts:
            for reason, count in removed_counts.most_common():
                print(f"{reason}: {count}")
        else:
            print("none")

    if failed:
        print()
        print(f"Failed images: {len(failed)}")
        for path, error in failed[:10]:
            print(f"{path}: {error}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
