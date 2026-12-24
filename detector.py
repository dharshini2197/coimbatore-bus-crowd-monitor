from datetime import datetime
import json
import time
import cv2
from ultralytics import YOLO

# Load lightweight YOLOv8 Nano model
model = YOLO("yolov8n.pt")

# Thresholds tuned for live stage/room demo (adjust as needed)
LOW_MAX = 3
MODERATE_MAX = 7


def classify_crowd(count):
    if count <= LOW_MAX:
        return "Low"
    elif count <= MODERATE_MAX:
        return "Moderate"
    return "High"


def run_detector(camera_index=0):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(
            "❌ Error: Could not access webcam. Check camera permissions or index."
        )
        return

    print("🎥 Live Edge Sensor started! Press 'q' in the video window to stop.")
    last_write = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect only class 0 ('person')
        results = model(frame, classes=[0], verbose=False)
        boxes = results[0].boxes
        person_count = len(boxes)
        status = classify_crowd(person_count)

        # Draw bounding boxes on local preview window
        annotated_frame = results[0].plot()
        cv2.putText(
            annotated_frame,
            f"Live Count: {person_count} | Status: {status}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0) if status == "Low" else (0, 0, 255),
            2,
        )
        cv2.imshow("Edge Vision Sensor (Privacy-First Local Feed)", annotated_frame)

        # Write anonymized integer metadata every 1 second
        if time.time() - last_write >= 1.0:
            payload = {
                "active_stop": "Gandhipuram Central",
                "stop_id": 0,
                "current_count": person_count,
                "status": status,
                "timestamp": datetime.now().strftime("%H:%M:%S"),
            }
            with open("live_state.json", "w") as f:
                json.dump(payload, f)
            last_write = time.time()

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_detector()