from pathlib import Path
from typing import List, Tuple

from datasets import load_dataset
from tqdm import tqdm
import numpy as np


HF_DATASET = "pathikg/drone-detection-dataset"
OUT_ROOT = Path("data_hf")
SPLITS = ["train", "test"]  # dataset has train / test splits


def coco_xywh_to_yolo(
    bbox: List[float],
    img_w: int,
    img_h: int,

) -> Tuple[float, float, float, float]:
    
    # Convert COCO bbox in pixelsto YOLO normalized in [0,1].

    x, y, w, h = bbox
    cx = x + w / 2.0
    cy = y + h / 2.0

    # normalize
    cx /= img_w
    cy /= img_h
    w /= img_w
    h /= img_h

    return cx, cy, w, h



def ensure_dirs(split: str):
    img_dir = OUT_ROOT / "images" / split
    lbl_dir = OUT_ROOT / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    return img_dir, lbl_dir


def main():
    print(f" HuggingFace dataset: {HF_DATASET} ...")
    # auto downloads to ~/.cache/huggingface
    ds_train = load_dataset(HF_DATASET, split="train")
    ds_test = load_dataset(HF_DATASET, split="test")

    splits_data = {"train": ds_train, "test": ds_test}

    for split, ds in splits_data.items():
        print(f"\nProcessing split: {split}  (rows: {len(ds)})")
        img_dir, lbl_dir = ensure_dirs(split)

        for row in tqdm(ds, desc=f"{split} rows"):
            # Each row has: image, width, height, image_id, objects dict
            img = row["image"]
            img_w = int(row["width"])
            img_h = int(row["height"])
            image_id = int(row["image_id"])


            # creates name per split
            base_name = f"{image_id:06d}"

            # save image as JPG
            img_path = img_dir / f"{base_name}.jpg"
            img.save(img_path, format="JPEG")

            # objects: 
            obj = row["objects"]
            bboxes = obj["bbox"]
            categories = obj["category"]  # usually all 0 = drone

            label_lines = []

            for bbox, cat in zip(bboxes, categories):
                cx, cy, bw, bh = coco_xywh_to_yolo(bbox, img_w, img_h)

                # clips a little bit to avoid tiny issues
                cx = float(np.clip(cx, 0.0, 1.0))
                cy = float(np.clip(cy, 0.0, 1.0))
                bw = float(np.clip(bw, 0.0, 1.0))
                bh = float(np.clip(bh, 0.0, 1.0))

                cls_id = int(cat)  # 0 = drone
                label_lines.append(
                    f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
                )

            # Write YOLO label file
            label_path = lbl_dir / f"{base_name}.txt"
            with open(label_path, "w", encoding="utf-8") as f:
                f.write("\n".join(label_lines))

        print(f"✔ Finished split {split}. Images in {img_dir}, labels in {lbl_dir}")

    print("\n All done! Now you have YOLO-format data in 'data_hf/'.")




if __name__ == "__main__":
    main()
