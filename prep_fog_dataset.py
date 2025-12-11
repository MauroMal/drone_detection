import os
from pathlib import Path
import shutil
import cv2
from fog_augment import add_fog

IMG_DIR = Path("data_merged/images/train")
LBL_DIR = Path("data_merged/labels/train")

def main():
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    imgs = [p for p in IMG_DIR.iterdir() if p.suffix.lower() in exts]

    for img_path in imgs:
        lbl_path = LBL_DIR / (img_path.stem + ".txt")
        if not lbl_path.exists():
            print(f"No label for {img_path}, skipping")
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Could not read {img_path}")
            continue

        foggy = add_fog(img, fog_intensity=0.6)

        fog_img_name = img_path.stem + "_fog" + img_path.suffix
        fog_lbl_name = img_path.stem + "_fog.txt"

        fog_img_path = IMG_DIR / fog_img_name
        fog_lbl_path = LBL_DIR / fog_lbl_name

        cv2.imwrite(str(fog_img_path), foggy)
        shutil.copy2(lbl_path, fog_lbl_path)

        print(f"Saved foggy {fog_img_path} and label {fog_lbl_path}")

if __name__ == "__main__":
    main()
