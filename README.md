# 4K Drone Detection with Fog Robustness (YOLOv8)

This project implements a high resolution drone detection system capable of processing **4K video streams**, performing **tiling based inference**, and maintaining accuracy under **foggy or low visibility conditions**. It uses **YOLOv8**, optional **synthetic fog augmentation**, and allows training on datasets from **Kaggle** and **Hugging Face**.

The system supports:  
• Real time 4K detection on an RTX GPU  
• Small object detection using frame tiling  
• Drone detection in clear and fog augmented images  
• Custom dataset merging and preprocessing  
• Full training pipeline with YOLOv8

---

## Features

- 4K camera inference with tiling  
- YOLOv8 training and fine tuning  
- Fog augmentation pipeline  
- Dataset merging (Kaggle + Hugging Face)  
- High accuracy drone detection  
- Easy image testing and live camera streaming  
- GPU accelerated (CUDA)

---

## Project Structure

Everything below exists inside the `GradProject` folder:

GradProject/  
live_detect.py  
fog_augment.py  
make_fog_on_merged.py  
split_kaggle_flat.py  
merge_kaggle_hf.py  
convert_hf_drone_to_yolo.py  
train_yolo_merged.py  
train_yolo_fog.py  
drone_merged.yaml   
data_hf/
data_merged/
drone_dataset_yolo 
runs/  
yolov8_drone_kaggle/  
yolov8_drone_merged/  
yolov8_drone_fog/

---

## Installation

### 1. Create environment

conda create -n dronegpu python=3.12 -y
conda activate dronegpu


### 2. Install PyTorch + CUDA

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121


### 3. Install dependencies

pip install ultralytics opencv-python numpy pillow tqdm datasets


### 4. Verify GPU

python - <<EOF
import torch
print("CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
print("GPU:", torch.cuda.get_device_name(0))
EOF


---

## Dataset Setup

### 1. Kaggle Drone Dataset
Extract it inside `GradProject/`.

Then run:
python split_kaggle_flat.py


This creates:
data/images/train  
data/images/val  
data/labels/train  
data/labels/val

### YOLO config file (`drone_data.yaml`)

train: data/images/train
val: data/images/val
names: ["drone"]


---

## Hugging Face Dataset

Download the HF drone dataset and place it as `data_hf/`.

Convert to YOLO format:

python convert_hf_drone_to_yolo.py



---

## Merge Kaggle + HF

python merge_kaggle_hf.py


Creates:
data_merged/images  
data_merged/labels  
Uses: `drone_merged.yaml`

---

## Optional: Fog Augmentation

Add fog to training images:

python make_fog_on_merged.py

This strengthens the model in foggy conditions.

---

## Training

### 1. Train on Merged Dataset

python train_yolo_merged.py

Saved to:
`runs/yolov8_drone_merged/weights/best.pt`

### 2. Fog fine tune

python train_yolo_fog.py


## Testing on an Image

Edit in `live_detect.py`:

IMAGE_PATH = "path/to/image.jpg"
MODEL_PATH = "runs/yolov8_drone_kaggle/weights/best.pt"

Run:
python live_detect.py


---

## Real Time 4K Detection

Edit in `live_detect.py`:

CAMERA_INDEX = 0
MODEL_PATH = "runs/yolov8_drone_fog/weights/best.pt"

Start streaming:
python live_detect.py


The script will:  
- Capture 4K frames  
- Split them into tiles  
- Run YOLOv8 on each tile  
- Merge detections  
- Display bounding boxes and FPS  

---

## Performance Notes

- Kaggle dataset trains fast with good accuracy 
- Merged dataset = higher diversity but slower training  
- Fog fine tuning improves real world robustness
- Tiling is required for distant small drones in 4K

---

## Troubleshooting

**YOLO says GPU unavailable**  

Reinstall correct PyTorch CUDA wheel.

**Training slow?**  

Reduce:
imgsz: 1280 → 960
epochs: 80 → 20
batch: 8 → 4


**Fog too strong?**  

Adjust:
fog_intensity = 0.3



**Missed detections?**  
Increase tile count or use YOLOv8m instead of YOLOv8n

---

## Recommended Workflow

1. Install environment  
2. Prepare Kaggle dataset  
3. Convert Hugging Face dataset  
4. Merge datasets  
5. (Optional) Fog augmentation  
6. Train with desired config  
7. Test on static images  
8. Run live 4K detection   

---

## Summary

This project allows for **high resolution drone detection** with **fog resistant training** and **real time inference**.
