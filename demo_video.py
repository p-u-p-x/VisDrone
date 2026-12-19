import sys
import time

import cv2
from ultralytics import YOLO

WEIGHTS = "best.pt"
SOURCE = 0
OUTPUT = "demo_detection.mp4"
SECONDS = 20
IMGSZ = 640
CONF = 0.25

if len(sys.argv) > 1:
    SOURCE = int(sys.argv[1]) if sys.argv[1].isdigit() else sys.argv[1]

model = YOLO(WEIGHTS)
cap = cv2.VideoCapture(SOURCE)
if not cap.isOpened():
    sys.exit("Could not open the source. Use a webcam index like 0 or a video file path.")

live = isinstance(SOURCE, int)
native = cap.get(cv2.CAP_PROP_FPS) or 30
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
writer, buffer, smooth = None, [], None
start = time.time()

while time.time() - start < SECONDS:
    ok, frame = cap.read()
    if not ok:
        break
    t0 = time.time()
    result = model.predict(frame, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
    out = result.plot()
    inst = 1.0 / max(time.time() - t0, 1e-6)
    smooth = inst if smooth is None else 0.9 * smooth + 0.1 * inst
    cv2.putText(out, f"FPS: {smooth:.1f}", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
    if writer is None:
        buffer.append(out)
        if not live or len(buffer) >= 15:
            fps = native if not live else len(buffer) / max(time.time() - start, 1e-6)
            writer = cv2.VideoWriter(OUTPUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            for b in buffer:
                writer.write(b)
    else:
        writer.write(out)
    try:
        cv2.imshow("YOLOv8 demo", out)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    except cv2.error:
        pass

cap.release()
if writer is None and buffer:
    writer = cv2.VideoWriter(OUTPUT, cv2.VideoWriter_fourcc(*"mp4v"), native, (width, height))
    for b in buffer:
        writer.write(b)
if writer is not None:
    writer.release()
    print("Saved", OUTPUT)
cv2.destroyAllWindows()
