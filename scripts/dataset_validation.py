import hashlib
import random
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "report" / "figures"
SPLITS = ["train", "val", "test"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
VALID_CLASSES = {0, 1}
TOL = 1e-3 
SEED = 42
COLORS = {0: "blue", 1: "red"}


def list_files(split):
    img_dir = DATA_DIR / split / "images"
    lbl_dir = DATA_DIR / split / "labels"

    if not img_dir.is_dir() or not lbl_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset folders are missing for split '{split}'. "
            f"Expected images: {img_dir} "
            f"and labels: {lbl_dir}"
        )

    images = {
        p.stem: p
        for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }

    labels = {
        p.stem: p
        for p in lbl_dir.glob("*.txt")
    }

    return images, labels


def check_label(path):
    problems, boxes = [], []
    text = path.read_text().strip()
    if not text:
        return problems, boxes
    for i, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if len(parts) != 5:
            problems.append(f"line {i}: expected 5 values, got {len(parts)}")
            continue
        try:
            cls = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:])
        except ValueError:
            problems.append(f"line {i}: non-numeric value")
            continue
        if cls not in VALID_CLASSES:
            problems.append(f"line {i}: unknown class id {cls}")
        if not (0 <= x <= 1 and 0 <= y <= 1) or w <= 0 or h <= 0 or w > 1 + TOL or h > 1 + TOL:
            problems.append(f"line {i}: bad coordinates")
        elif (x - w / 2 < -TOL or x + w / 2 > 1 + TOL
              or y - h / 2 < -TOL or y + h / 2 > 1 + TOL):
            problems.append(f"line {i}: box outside image")
        boxes.append((cls, x, y, w, h))
    return problems, boxes


def draw_boxes(img_path, boxes):
    img = Image.open(img_path).convert("RGB")
    width, height = img.size
    draw = ImageDraw.Draw(img)
    line = max(2, width // 200)
    for cls, x, y, w, h in boxes:
        x1, y1 = (x - w / 2) * width, (y - h / 2) * height
        x2, y2 = (x + w / 2) * width, (y + h / 2) * height
        color = COLORS.get(cls, "yellow")
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line)
        draw.text((x1 + 3, y1 + 3), f"class_{cls}", fill=color)
    return img


def save_samples(samples, cls, n=6):
    random.seed(SEED)
    chosen = random.sample(samples[cls], min(n, len(samples[cls])))
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (path, boxes) in zip(axes.ravel(), chosen):
        ax.imshow(draw_boxes(path, boxes))
        ax.set_title(path.name, fontsize=8)
    fig.suptitle(f"Images with ONLY class_{cls} boxes (blue = class_0, red = class_1)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"samples_only_class_{cls}.png", dpi=120)
    plt.close()


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    issues = []                   
    hashes = defaultdict(list)    
    samples = defaultdict(list)   

    for split in SPLITS:
        images, labels = list_files(split)

        for stem in sorted(set(images) - set(labels)):
            issues.append(("image without label", split, images[stem].name, ""))
        for stem in sorted(set(labels) - set(images)):
            issues.append(("label without image", split, labels[stem].name, ""))

        for stem, img_path in tqdm(sorted(images.items()), desc=f"checking {split}"):
            try:
                with Image.open(img_path) as im:
                    im.verify()
            except Exception as e:
                issues.append(("corrupted image", split, img_path.name, str(e)))
                continue

            digest = hashlib.md5(img_path.read_bytes()).hexdigest()
            hashes[digest].append((split, img_path.name))

            if stem in labels:
                problems, boxes = check_label(labels[stem])
                for p in problems:
                    issues.append(("bad label", split, labels[stem].name, p))
                classes = {b[0] for b in boxes}
                if len(classes) == 1:
                    samples[next(iter(classes))].append((img_path, boxes))

    dup_rows = []
    for digest, items in hashes.items():
        if len(items) > 1:
            splits = {s for s, _ in items}
            kind = "across splits (leakage)" if len(splits) > 1 else "within one split"
            for s, f in items:
                dup_rows.append({"hash": digest, "split": s, "file": f,
                                 "kind": kind, "group_size": len(items)})
    dups = pd.DataFrame(dup_rows, columns=["hash", "split", "file", "kind", "group_size"])
    issues_df = pd.DataFrame(issues, columns=["type", "split", "file", "detail"])

    print("\n=== Validation summary ===")
    if issues_df.empty:
        print("No corrupted images, missing pairs, or bad labels found.")
    else:
        print(issues_df["type"].value_counts())
        print(issues_df.head(10))
    print("(Empty label files are valid negative images, not errors.)")

    print("\n=== Exact duplicate images ===")
    if dups.empty:
        print("No exact duplicates found.")
    else:
        print(dups.groupby("kind")["hash"].nunique().rename("duplicate groups"))

    issues_df.to_csv(FIG_DIR / "validation_issues.csv", index=False)
    dups.to_csv(FIG_DIR / "duplicate_images.csv", index=False)

    for cls in (0, 1):
        if samples[cls]:
            save_samples(samples, cls)

    print(f"\nFigures and CSV files saved to: {FIG_DIR}")


if __name__ == "__main__":
    main()