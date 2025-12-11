import shutil
import random
from pathlib import Path

# Path to Kaggle folder
KAGGLE_DIR = Path(__file__).parent / "drone_dataset_yolo"

OUT_IMG_TRAIN = Path("data/images/train")
OUT_IMG_VAL = Path("data/images/val")
OUT_LBL_TRAIN = Path("data/labels/train")
OUT_LBL_VAL = Path("data/labels/val")

TRAIN_RATIO = 0.8  # 80  percent train, 20 percent val

def main():
    print(f"KAGGLE_DIR resolved to: {KAGGLE_DIR.resolve()}")

    if not KAGGLE_DIR.exists():
        print("KAGGLE_DIR does NOT exist.")
        return


    # Make sure output dirs exist and is empty

    for d in [OUT_IMG_TRAIN, OUT_IMG_VAL, OUT_LBL_TRAIN, OUT_LBL_VAL]:
        d.mkdir(parents=True, exist_ok=True)
        # clear old files
        for f in d.iterdir():
            f.unlink()

    exts = {".jpg", ".jpeg", ".png", ".bmp"}

    #looks for images anywhere under the folder
    all_entries = list(KAGGLE_DIR.iterdir())
    print(f"Found {len(all_entries)} entries directly under drone_dataset_yolo")

    images = [p for p in KAGGLE_DIR.rglob("*") if p.suffix.lower() in exts]
    print(f"Found {len(images)} image files with valid extensions")

    # test
    if not images:
        print("No images found. Check that the file are inside drone_dataset_yolo.")
        return

    random.shuffle(images)
    split_index = int(len(images) * TRAIN_RATIO)

    train_imgs = images[:split_index]
    val_imgs = images[split_index:]



    def copy_pair(img: Path, dest_img_dir: Path, dest_lbl_dir: Path):
        # label go in folder as the image and has connection with  .txt
        label = img.with_suffix(".txt")
        if not label.exists():
            print(f"No label for {img.name} ---> skipping.")
            return
        shutil.copy2(img, dest_img_dir / img.name)
        shutil.copy2(label, dest_lbl_dir / label.name)

    for img in train_imgs:
        copy_pair(img, OUT_IMG_TRAIN, OUT_LBL_TRAIN)

    for img in val_imgs:
        copy_pair(img, OUT_IMG_VAL, OUT_LBL_VAL)

    print(f"Train images: {len(train_imgs)}")
    print(f"Val images:   {len(val_imgs)}")
    print("Done")




if __name__ == "__main__":
    main()
