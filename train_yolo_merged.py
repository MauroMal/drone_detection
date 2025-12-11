from ultralytics import YOLO

def main():
    # start best model
    model = YOLO("runs/yolov8_drone_merged2/weights/best.pt")

    model.train(
        data="drone_merged.yaml",
        epochs=5,        # fewer epochs for time
        imgsz=1280,
        batch=4,
        device=0,         #RTX 3060
        project="runs",
        name="yolov8_drone_merged_fog",
        workers=4,
        patience=2,
        verbose=True,
    )

if __name__ == "__main__":
    main()
