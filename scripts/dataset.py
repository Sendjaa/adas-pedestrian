import json
import shutil
import random
from pathlib import Path
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROBOFLOW_DIR = PROJECT_ROOT / "data" / "kitti-1"
RAW_LABEL_DIR = ROBOFLOW_DIR / "labels"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_RATIO = 0.8
# KITTI label mapping in data/kitti-1: 3=Pedestrian, 4=Person_sitting, 5=Cyclist
TARGET_CLASS = {"3", "4"}
RANDOM_SEED = 42

def parse_coco_split(split_dir: Path):
    coco_file = split_dir / "_annotations.coco.json"
    with open(coco_file, "r") as f:
        coco_data = json.load(f)

    ped_cat_ids = {
        cat["id"] for cat in coco_data.get("categories", [])
        if cat["name"].strip().lower() in TARGET_CLASS
    }
    if not ped_cat_ids:
        category_names = [cat["name"] for cat in coco_data.get("categories", [])]
        raise ValueError(
            f"No pedestrian category found in {coco_file}. "
            f"Available categories: {category_names}"
        )

    img_map = {img["id"]: img["file_name"] for img in coco_data.get("images", [])}
    grouped_box = {img_id: [] for img_id in img_map}

    for ann in coco_data.get("annotations", []):
        if ann["category_id"] in ped_cat_ids:
            x, y, w, h = ann["bbox"]
            if w > 0 and h > 0: 
                grouped_box[ann["image_id"]].append([x, y, x + w, y + h])
    samples = []
    for img_id, boxes in grouped_box.items():
        if boxes:
            samples.append({
                "image_id": img_id,
                "image": split_dir / img_map[img_id],
                "boxes": boxes,
                "labels": [1] * len(boxes)
            })
    return samples


def parse_kitti_label(label_path: Path):
    box = []
    labels = []

    if not label_path.exists():
        return box, labels
    with open(label_path, "r") as f:
        for line in f.readlines():
            parts = line.strip().split(" ")
            cls_name = parts[0]

            if cls_name in TARGET_CLASS:
                xmin, ymin, xmax, ymax = map(float, parts[4:8])
                if xmax > xmin and ymax > ymin:
                    box.append([xmin, ymin, xmax, ymax])
                    labels.append(cls_name)
    return box, labels

def prepare_dataset():
    if not ROBOFLOW_DIR.exists():
        raise FileNotFoundError(f"Roboflow directory not found: {ROBOFLOW_DIR}")

    split_mapping = {"train": "train"}
    if (ROBOFLOW_DIR / "valid").exists():
        split_mapping["valid"] = "val"
    elif (ROBOFLOW_DIR / "val").exists():
        split_mapping["val"] = "val"

    if (ROBOFLOW_DIR / "test").exists():
        split_mapping["test"] = "test"

    (OUTPUT_DIR / "annotations").mkdir(parents=True, exist_ok=True)

    for src_split, out_split in split_mapping.items():
        split_dir = ROBOFLOW_DIR / src_split
        out_img_dir = OUTPUT_DIR / "images" / out_split
        if out_img_dir.exists():
            shutil.rmtree(out_img_dir)
        out_img_dir.mkdir(parents=True, exist_ok=True)

        print(f"[INFO] Memproses split '{src_split}' -> '{out_split}'...")
        valid_samples = parse_coco_split(split_dir)
        print(f"[INFO] Ditemukan {len(valid_samples)} gambar dengan pejalan kaki di '{out_split}'.")

        annotations_list = []
        for sample in tqdm(valid_samples, desc=f"Menyalin {out_split}"):
            src_img = sample["image"]
            dst_img = OUTPUT_DIR / "images" / out_split / src_img.name
            shutil.copy2(src_img, dst_img)

            annotations_list.append({
                "file_name": src_img.name,
                "boxes": sample["boxes"],
                "labels": sample["labels"]
            })

        ann_file = OUTPUT_DIR / "annotations" / f"{out_split}_annotations.json"
        with open(ann_file, "w") as f:
            json.dump(annotations_list, f, indent=2)

    print("[SUCCESS] Semua split (train, val, test) berhasil diproses!")
    
if __name__ == "__main__":
    prepare_dataset()