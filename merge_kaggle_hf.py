import shutil
from pathlib import Path
import random

# Kaggle-converted dataset
KAGGLE_IMG_TRAIN = Path("data/images/train")
KAGGLE_LBL_TRAIN = Path("data/labels/train")
KAGGLE_IMG_VAL = Path("data/images/val")
KAGGLE_LBL_VAL = Path("data/labels/val")

# HuggingFace-converted dataset from convert_hf_drone_to_yolo.py
HF_IMG_TRAIN = Path("data_hf/images/train")
HF_LBL_TRAIN = Path("data_hf/labels/train")
HF_IMG_TEST = Path("data_hf/images/test")
HF_LBL_TEST = Path("data_hf/labels/test")

# output
OUT_IMG_TRAIN = Path("data_merged/images/train")
OUT_IMG_VAL = Path("data_merged/images/val")
OUT_LBL_TRAIN = Path("data_merged/labels/train")
OUT_LBL_VAL = Path("data_merged/labels/val")


def ensure_clean_dir( path: Path):
    path.mkdir(parents=True , exist_ok=True)
    for f in path.iterdir():
        if f.is_file():
            f.unlink()


def add_dataset_pair(img_dir: Path, lbl_dir: Path, out_img: Path, out_lbl: Path, prefix: str):
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    imgs = [p for p in img_dir.iterdir() if p.suffix.lower() in exts]

    for img in imgs:
        lbl = lbl_dir / (img.stem + ".txt")
        if not lbl.exists():
            print(f"⚠️ No label for {img}, skipping.")
            continue



        # adding name to distiguish images
        new_name = f"{prefix}_{img.stem}{img.suffix}"
        new_lbl_name = f"{prefix}_{img.stem}.txt"

        shutil.copy2(img, out_img / new_name)
        shutil.copy2(lbl, out_lbl / new_lbl_name)


def main():
    # Prepare output dirs
    ensure_clean_dir(OUT_IMG_TRAIN)
    ensure_clean_dir(OUT_IMG_VAL)
    ensure_clean_dir(OUT_LBL_TRAIN)
    ensure_clean_dir(OUT_LBL_VAL)



    print("Adding Kaggle train -> merged train")
    add_dataset_pair(KAGGLE_IMG_TRAIN, KAGGLE_LBL_TRAIN, OUT_IMG_TRAIN, OUT_LBL_TRAIN, "kag")

    print("Adding HF train -> merged train")
    add_dataset_pair(HF_IMG_TRAIN, HF_LBL_TRAIN, OUT_IMG_TRAIN, OUT_LBL_TRAIN, "hftr")

    print("Adding Kaggle val -> merged val")
    add_dataset_pair(KAGGLE_IMG_VAL, KAGGLE_LBL_VAL, OUT_IMG_VAL, OUT_LBL_VAL, "kagv")

    print("Adding HF test -> merged val")
    add_dataset_pair(HF_IMG_TEST, HF_LBL_TEST, OUT_IMG_VAL, OUT_LBL_VAL, "hfts")

    print("Done merging Kaggle + HF into data_merged")




if __name__ == "__main__":
    main()
