
"""
ERROR ANALYSIS - FIRE & SMOKE DETECTION

Counts TP, FP and FN for YOLOv8n and YOLOv8s on the original,
low lighting, blur and fog test sets.
Confidence threshold = 0.25, matching IoU = 0.50, NMS IoU = 0.45
"""

import csv
from pathlib import Path

import cv2
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "YOLOv8n": ROOT / "models" / "baseline_best.pt",
    "YOLOv8s": ROOT / "models" / "exp_yolov8s_best.pt"
}

FOLDERS = {
    "original": ROOT / "datasets" / "clean" / "test",
    "low_lighting": ROOT / "datasets" / "robustness" / "low_lighting",
    "blur": ROOT / "datasets" / "robustness" / "blur",
    "fog": ROOT / "datasets" / "robustness" / "fog"
}

DATASETS = {
    name: {"images": folder / "images", "labels": folder / "labels"}
    for name, folder in FOLDERS.items()
}

CLASS_NAMES = {0: "smoke", 1: "fire"}

IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25
IOU_MATCH_THRESHOLD = 0.50
DEVICE = "cpu"

OUTPUT_DIR = ROOT / "report" / "figures" / "task5_error_analysis"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_ground_truth(label_path, image_width, image_height):
    """Read a YOLO label file and convert boxes to pixel coordinates."""
    ground_truth = []

    for line in label_path.read_text(encoding="utf-8").splitlines():
        values = line.split()
        if len(values) != 5 or int(float(values[0])) not in CLASS_NAMES:
            continue

        x, y, w, h = map(float, values[1:])
        ground_truth.append({
            "class_id": int(float(values[0])),
            "box": [
                (x - w / 2) * image_width, (y - h / 2) * image_height,
                (x + w / 2) * image_width, (y + h / 2) * image_height
            ]
        })

    return ground_truth


def calculate_iou(box1, box2):
    width = max(0, min(box1[2], box2[2]) - max(box1[0], box2[0]))
    height = max(0, min(box1[3], box2[3]) - max(box1[1], box2[1]))
    intersection = width * height

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def match_detections(ground_truth, predictions):
    """Match boxes of the same class, highest IoU first."""
    candidates = []
    for g, gt in enumerate(ground_truth):
        for p, pred in enumerate(predictions):
            if gt["class_id"] != pred["class_id"]:
                continue
            iou = calculate_iou(gt["box"], pred["box"])
            if iou >= IOU_MATCH_THRESHOLD:
                candidates.append((iou, g, p))

    candidates.sort(key=lambda item: item[0], reverse=True)

    matched_gt, matched_pred, pairs = set(), set(), []
    for iou, g, p in candidates:
        if g not in matched_gt and p not in matched_pred:
            matched_gt.add(g)
            matched_pred.add(p)
            pairs.append((g, p, iou))

    false_positives = [p for p in range(len(predictions)) if p not in matched_pred]
    false_negatives = [g for g in range(len(ground_truth)) if g not in matched_gt]

    return pairs, false_positives, false_negatives


def count_errors(model, paths):
    """Count TP, FP and FN per class for one model on one test set."""
    counts = {c: {"TP": 0, "FP": 0, "FN": 0} for c in CLASS_NAMES}

    image_paths = sorted(
        p for p in paths["images"].iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"No images found in {paths['images']}")

    for number, image_path in enumerate(image_paths, start=1):
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")

        height, width = image.shape[:2]
        ground_truth = load_ground_truth(
            paths["labels"] / f"{image_path.stem}.txt", width, height
        )

        boxes = model.predict(
            source=str(image_path), imgsz=IMAGE_SIZE,
            conf=CONFIDENCE_THRESHOLD, iou=0.45,
            device=DEVICE, verbose=False
        )[0].boxes

        predictions = [
            {"class_id": int(c), "box": box}
            for box, c in zip(boxes.xyxy.tolist(), boxes.cls.tolist())
            if int(c) in CLASS_NAMES
        ]

        pairs, false_positives, false_negatives = match_detections(
            ground_truth, predictions
        )

        for g, _, _ in pairs:
            counts[ground_truth[g]["class_id"]]["TP"] += 1
        for p in false_positives:
            counts[predictions[p]["class_id"]]["FP"] += 1
        for g in false_negatives:
            counts[ground_truth[g]["class_id"]]["FN"] += 1

        if number % 500 == 0:
            print(f"Processed {number}/{len(image_paths)} images.")

    return counts


def main():
    rows = []

    for model_name, weights_path in MODELS.items():
        if not weights_path.exists():
            raise FileNotFoundError(f"Model weights not found: {weights_path}")

        model = YOLO(str(weights_path))

        for condition, paths in DATASETS.items():
            print(f"\n{model_name} - {condition}")

            for class_id, c in count_errors(model, paths).items():
                tp, fp, fn = c["TP"], c["FP"], c["FN"]
                rows.append({
                    "Model": model_name,
                    "Condition": condition,
                    "Class": CLASS_NAMES[class_id],
                    **c,
                    "Precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
                    "Recall": round(tp / (tp + fn), 4) if tp + fn else 0.0
                })
                print(rows[-1])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "error_analysis_summary.csv"

    with open(output_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()