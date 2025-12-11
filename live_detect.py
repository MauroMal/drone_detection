import cv2
import numpy as np
from typing import List, Tuple
from ultralytics import YOLO
import time
import torch

#test image
IMAGE_PATH = "data_merged/images/train/hftr_000123.jpg" 

MODEL_PATH = "runs/yolov8_drone_merged_fog/weights/best.pt"

TILE_ROWS = 2
TILE_COLS = 2

CONF_THRESHOLD = 0.4
IOU_THRESHOLD = 0.5


def tile_image(
    image: np.ndarray,
    rows: int,
    cols: int,
) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
    h, w = image.shape[:2]
    tile_h = h // rows
    tile_w = w // cols

    tiles = []
    offsets = []

    for r in range(rows):
        for c in range(cols):
            y0 = r * tile_h
            x0 = c * tile_w

            y1 = h if r == rows - 1 else y0 + tile_h
            x1 = w if c == cols - 1 else x0 + tile_w

            tile = image[y0:y1, x0:x1]
            tiles.append(tile)
            offsets.append((x0, y0))

    return tiles, offsets


def nms_boxes(
    boxes: List[Tuple[float, float, float, float]],
    scores: List[float],
    iou_thresh: float = 0.5,
) -> List[int]:
    if not boxes:
        return []

    boxes_np = np.array(boxes, dtype=np.float32)
    scores_np = np.array(scores, dtype=np.float32)

    x1 = boxes_np[:, 0]
    y1 = boxes_np[:, 1]
    x2 = boxes_np[:, 2]
    y2 = boxes_np[:, 3]

    areas = (x2 - x1) * (y2 - y1)
    order = scores_np.argsort()[::-1]

    keep = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h

        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]

    return keep

# create box
def draw_detections_on_frame(
    frame: np.ndarray,
    detections: List[Tuple[int, int, int, int, float, int]],
    class_names: List[str],
) -> None:
    for x1, y1, x2, y2, conf, cls in detections:
        color = (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label_name = class_names[int(cls)] if int(cls) in class_names else str(int(cls))
        label = f"{label_name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
        cv2.putText(
            frame,
            label,
            (x1, y1 - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )


def main():
    model = YOLO(MODEL_PATH)

    # Ultralytics handle device/AMP
    class_names = model.names

    frame = cv2.imread(IMAGE_PATH)
    if frame is None:
        print(f"Could not read image: {IMAGE_PATH}")
        return

    tiles, offsets = tile_image(frame, TILE_ROWS, TILE_COLS)

    results = model.predict(
        tiles,
        imgsz=1280,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        # device="cuda",
        verbose=False,
    )
    ...


    merged_boxes = []
    merged_scores = []
    merged_classes = []

    for res, (x_off, y_off) in zip(results, offsets):
        if res.boxes is None or len(res.boxes) == 0:
            continue

        boxes = res.boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy()

        for (x1, y1, x2, y2), conf, cls in zip(xyxy, confs, clss):
            full_x1 = int(x1 + x_off)
            full_y1 = int(y1 + y_off)
            full_x2 = int(x2 + x_off)
            full_y2 = int(y2 + y_off)

            merged_boxes.append([full_x1, full_y1, full_x2, full_y2])
            merged_scores.append(float(conf))
            merged_classes.append(int(cls))

    keep_idx = nms_boxes(merged_boxes, merged_scores, iou_thresh=IOU_THRESHOLD)

    final_detections = []
    for i in keep_idx:
        x1, y1, x2, y2 = merged_boxes[i]
        score = merged_scores[i]
        cls = merged_classes[i]
        final_detections.append((x1, y1, x2, y2, score, cls))

    draw_detections_on_frame(frame, final_detections, class_names)

    # Resize for display if huge
    display = frame
    max_display_width = 1920
    if display.shape[1] > max_display_width:
        scale = max_display_width / display.shape[1]
        display = cv2.resize(
            display,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_LINEAR,
        )

    cv2.imshow("Drone Detection - Single Image", display)
    cv2.waitKey(0)  # wait until any key is pressed
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
