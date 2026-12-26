import csv
import shutil
from pathlib import Path

import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "data" / "data.yaml"
SRC_DIR = ROOT / "datasets" / "data"
OUT_DIR = ROOT / "datasets" / "clean"
EXCLUDE_FILE = ROOT / "data" / "excluded_images.txt"
LOG_FILE = ROOT / "report" / "figures" / "preprocessing_changes.csv"

SPLITS = ["train", "val", "test"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
MIN_SIDE = 1e-3
EPS = 1e-6


def load_config():
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    names = cfg["names"]
    valid_classes = set(names.keys()) if isinstance(names, dict) else set(range(len(names)))
    return SRC_DIR, valid_classes


def load_excluded():
    if not EXCLUDE_FILE.exists():
        return set()
    names = {line.strip() for line in EXCLUDE_FILE.read_text().splitlines() if line.strip()}
    return {Path(n).stem for n in names}


def clean_line(line, valid_classes):
    parts = line.split()
    if len(parts) != 5:
        return None, "dropped (malformed)"
    try:
        cls = int(float(parts[0]))
        x, y, w, h = map(float, parts[1:])
    except ValueError:
        return None, "dropped (non-numeric)"
    if cls not in valid_classes:
        return None, "dropped (unknown class)"

    x1, x2 = max(0.0, x - w / 2), min(1.0, x + w / 2)
    y1, y2 = max(0.0, y - h / 2), min(1.0, y + h / 2)
    new_w, new_h = x2 - x1, y2 - y1
    if new_w < MIN_SIDE or new_h < MIN_SIDE:
        return None, "dropped (empty box)"

    new_vals = ((x1 + x2) / 2, (y1 + y2) / 2, new_w, new_h)
    if all(abs(a - b) < EPS for a, b in zip(new_vals, (x, y, w, h))):
        return line.strip(), "kept"
    return f"{cls} {new_vals[0]:.6f} {new_vals[1]:.6f} {new_vals[2]:.6f} {new_vals[3]:.6f}", "clipped"


def main():
    src_root, valid_classes = load_config()
    excluded = load_excluded()
    log_rows = []
    summary = {}

    for split in SPLITS:
        src_img = src_root / split / "images"
        src_lbl = src_root / split / "labels"
        dst_img = OUT_DIR / split / "images"
        dst_lbl = OUT_DIR / split / "labels"
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lbl.mkdir(parents=True, exist_ok=True)

        images = sorted(p for p in src_img.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        stats = {"images": 0, "excluded": 0, "files_changed": 0,
                 "clipped": 0, "dropped": 0, "missing_label": 0}

        for img in tqdm(images, desc=f"processing {split}"):
            if img.stem in excluded:
                stats["excluded"] += 1
                continue

            target = dst_img / img.name
            if not target.exists() or target.stat().st_size != img.stat().st_size:
                shutil.copy2(img, target)

            lbl = src_lbl / (img.stem + ".txt")
            if not lbl.exists():
                stats["missing_label"] += 1
                continue

            new_lines, changed = [], False
            for i, line in enumerate(lbl.read_text().splitlines(), start=1):
                if not line.strip():
                    continue
                new_line, action = clean_line(line, valid_classes)
                if action != "kept":
                    changed = True
                    stats["clipped" if action == "clipped" else "dropped"] += 1
                    log_rows.append([split, lbl.name, i, action, line.strip(), new_line or ""])
                if new_line is not None:
                    new_lines.append(new_line)

            (dst_lbl / lbl.name).write_text("\n".join(new_lines) + ("\n" if new_lines else ""))
            stats["files_changed"] += int(changed)
            stats["images"] += 1

        n_img = len([p for p in dst_img.iterdir() if p.suffix.lower() in IMAGE_EXTS])
        n_lbl = len(list(dst_lbl.glob("*.txt")))
        stats["images_in_output"], stats["labels_in_output"] = n_img, n_lbl
        summary[split] = stats

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "file", "line", "action", "original", "new"])
        writer.writerows(log_rows)

    print("\n=== Preprocessing summary ===")
    for split, s in summary.items():
        ok = s["images_in_output"] == s["labels_in_output"] == s["images"]
        print(f"{split}: images={s['images_in_output']} labels={s['labels_in_output']} "
              f"excluded={s['excluded']} files_changed={s['files_changed']} "
              f"lines_clipped={s['clipped']} lines_dropped={s['dropped']} "
              f"missing_label={s['missing_label']} -> {'OK' if ok else 'MISMATCH'}")
    print(f"\nClean dataset: {OUT_DIR}")
    print(f"Change log:    {LOG_FILE}")


if __name__ == "__main__":
    main()
