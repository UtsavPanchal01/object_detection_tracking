import cv2
from ultralytics import YOLO

# 1. Load pre-trained YOLO model (auto-downloads on first run)
model = YOLO("yolo11n.pt")  # lightweight & fast for CPU/webcam

# 2. Set up video input:
#    Use 0 for your laptop webcam, or replace 0 with "sample.mp4" for a video file
VIDEO_SOURCE = 0
cap = cv2.VideoCapture(VIDEO_SOURCE)

if not cap.isOpened():
    raise RuntimeError(f"Could not open video source: {VIDEO_SOURCE}")

print("Press 'q' in the video window to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("End of video stream or failed to grab frame.")
        break

    # 3. Detect & track objects in each frame (persist=True keeps tracking IDs)
    results = model.track(frame, persist=True, conf=0.4, verbose=False)

    # 4. Draw bounding boxes, class labels, and tracking IDs on the frame
    annotated_frame = results[0].plot()

    # 5. Display the real-time output
    cv2.imshow("CodeAlpha - Object Detection & Tracking", annotated_frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()