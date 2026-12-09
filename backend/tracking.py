import cv2
from ultralytics import YOLO

from backend.vehicle_classes import VEHICLE_CLASS_IDS

# Load YOLO model
model = YOLO("yolov8n.pt")


def track_vehicles(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error opening video:", video_path)
        return

    print("Starting vehicle tracking:", video_path)

    # Reset tracker for each video
    model.predictor = None

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        # Detect and track vehicles
        results = model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=VEHICLE_CLASS_IDS,
            conf=0.2,
            verbose=False
        )

        # Get current frame result
        result = results[0]

        # Draw bounding boxes
        annotated_frame = result.plot()

        # Display vehicle IDs
        if result.boxes is not None and result.boxes.id is not None:

            boxes = result.boxes
            track_ids = boxes.id.cpu().numpy().astype(int)
            classes = boxes.cls.cpu().numpy().astype(int)

            for track_id, cls in zip(track_ids, classes):

                vehicle_name = model.names[cls]

                print(
                    f"Vehicle ID: {track_id} | Type: {vehicle_name}"
                )

        else:
            print("No tracking IDs detected in this frame")

        cv2.imshow("AI Vehicle Tracking System", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":

    track_vehicles("videos/camera1.mp4")