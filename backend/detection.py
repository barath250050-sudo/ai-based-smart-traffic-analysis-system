import cv2
from pathlib import Path
from ultralytics import YOLO

from backend.vehicle_classes import VEHICLE_TYPE_NAMES

# Load YOLO model
PROJECT_ROOT = Path(__file__).resolve().parents[1]
model = YOLO(str(PROJECT_ROOT / "yolov8n.pt"))

# Vehicle detection function
def detect_vehicles(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Error opening video")
        return

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # Detect objects
        results = model(frame)

        # Process detections
        for result in results:
            for box in result.boxes:

                cls = int(box.cls[0])
                name = model.names[cls]

                if name in VEHICLE_TYPE_NAMES.values():

                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    # Draw bounding box
                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    # Display vehicle name
                    cv2.putText(
                        frame,
                        name,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

        cv2.imshow("AI Vehicle Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    detect_vehicles(PROJECT_ROOT / "videos" / "camera1.mp4")