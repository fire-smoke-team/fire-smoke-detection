import argparse
from collections import Counter
from pathlib import Path

import albumentations as A
import cv2
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "data" / "data.yaml"
SRC_DIR = ROOT / "datasets" / "clean" / "train"
OUT_DIR = ROOT / "datasets" / "augmented" / "train"
PREVIEW_DIR = ROOT / "datasets" / "augmented" / "preview"

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
COPIES = 1
SEED = 42


def load_names():
    with open(CONFIG) as f:
        names = yaml.safe_load(f)["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    fire_id = next(k for k, v in names.items() if v == "fire")
    return names, fire_id


def build_transform():
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0),
            A.Blur(blur_limit=(3, 5), p=0.3),
        ],
        bbox_params=A.BboxParams(format="albumentations", label_fields=["class_labels"]),
        seed=SEED,
    )


def clamp01(v):
    return min(max(v, 0.0), 1.0)


def read_labels(path):
    boxes, classes = [], []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls = int(float(parts[0]))
        x, y, w, h = map(float, parts[1:])
        x1, x2 = clamp01(x - w / 2), clamp01(x + w / 2)
        y1, y2 = clamp01(y - h / 2), clamp01(y + h / 2)
        if x2 - x1 <= 1e-6 or y2 - y1 <= 1e-6:
            continue
        boxes.append([clamp01(round(x1, 6)), clamp01(round(y1, 6)),
                      clamp01(round(x2, 6)), clamp01(round(y2, 6))])
        classes.append(cls)
    return boxes, classes


def to_yolo_line(cls, box):
    x1, y1, x2, y2 = (clamp01(float(v)) for v in box)
    return f"{int(cls)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def draw_boxes(image, boxes, classes, names, fire_id):
    out = image.copy()
    height, width = out.shape[:2]
    for (x1, y1, x2, y2), cls in zip(boxes, classes):
        cls = int(cls)
        color = (0, 0, 255) if cls == fire_id else (255, 128, 0)
        p1 = (int(x1 * width), int(y1 * height))
        p2 = (int(x2 * width), int(y2 * height))
        cv2.rectangle(out, p1, p2, color, 3)
        cv2.putText(out, str(names.get(cls, cls)), (p1[0], max(p1[1] - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="process only N images")
    parser.add_argument("--preview", type=int, default=0, help="save N before/after previews")
    args = parser.parse_args()

    if not SRC_DIR.exists():
        raise SystemExit(f"{SRC_DIR} not found. Run scripts/preprocessing.py first.")

    names, fire_id = load_names()
    transform = build_transform()

    images = {p.stem: p for p in (SRC_DIR / "images").iterdir() if p.suffix.lower() in IMAGE_EXTS}

    selected = []
    for lbl in sorted((SRC_DIR / "labels").glob("*.txt")):
        classes = {int(float(l.split()[0])) for l in lbl.read_text().splitlines() if l.strip()}
        if fire_id in classes and lbl.stem in images:
            selected.append(lbl.stem)
    if args.limit:
        selected = selected[:args.limit]

    (OUT_DIR / "images").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "labels").mkdir(parents=True, exist_ok=True)
    if args.preview:
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    saved, failed, previews = 0, [], 0
    box_count = Counter()

    for stem in tqdm(selected, desc="augmenting train"):
        image = cv2.imread(str(images[stem]))
        if image is None:
            failed.append((stem, "could not read image"))
            continue
        boxes, classes = read_labels(SRC_DIR / "labels" / (stem + ".txt"))
        if not boxes:
            continue

        for k in range(COPIES):
            try:
                result = transform(image=image, bboxes=boxes, class_labels=classes)
            except Exception as e:
                failed.append((stem, str(e)[:80]))
                continue
            if not result["bboxes"]:
                continue

            new_name = f"aug{k}_{stem}"
            cv2.imwrite(str(OUT_DIR / "images" / (new_name + ".jpg")), result["image"],
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            lines = [to_yolo_line(c, b) for b, c in zip(result["bboxes"], result["class_labels"])]
            (OUT_DIR / "labels" / (new_name + ".txt")).write_text("\n".join(lines) + "\n")
            box_count.update(int(c) for c in result["class_labels"])
            saved += 1

            if previews < args.preview:
                before = draw_boxes(image, boxes, classes, names, fire_id)
                after = draw_boxes(result["image"], result["bboxes"], result["class_labels"],
                                   names, fire_id)
                cv2.imwrite(str(PREVIEW_DIR / f"preview_{stem}.jpg"), cv2.hconcat([before, after]))
                previews += 1

    print("\n=== Augmentation summary ===")
    print("images with fire selected:", len(selected))
    print("augmented images saved:   ", saved)
    print("failed:                   ", len(failed))
    for stem, reason in failed[:5]:
        print("  ", stem, "|", reason)
    print("boxes in augmented labels:", {names[c]: n for c, n in sorted(box_count.items())})
    print("output:", OUT_DIR)
    if args.preview:
        print("previews:", PREVIEW_DIR)


if __name__ == "__main__":
    main()
