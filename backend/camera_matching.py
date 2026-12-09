import cv2
import csv
from itertools import combinations
from pathlib import Path
from ultralytics import YOLO

from backend.video_input import discover_videos
from backend.vehicle_classes import VEHICLE_CLASS_IDS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MIN_SIMILARITY = 0.6
model = YOLO(str(PROJECT_ROOT / "yolov8n.pt"))


def get_vehicle_features(video_path):

    video_path = Path(video_path)
    if not video_path.is_absolute():
        video_path = PROJECT_ROOT / video_path

    print("Processing:", video_path)

    cap = cv2.VideoCapture(str(video_path))

    vehicles = {}

    if not cap.isOpened():
        print("Cannot open:", video_path)
        return vehicles

    model.predictor = None

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=VEHICLE_CLASS_IDS,
            conf=0.25,
            verbose=False
        )

        result = results[0]

        if result.boxes is None or result.boxes.id is None:
            continue

        boxes = result.boxes.xyxy.cpu().numpy()
        ids = result.boxes.id.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()

        for box, track_id, class_id in zip(boxes, ids, classes):

            track_id = int(track_id)
            class_id = int(class_id)

            x1, y1, x2, y2 = map(int, box)

            crop = frame[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

            hist = cv2.calcHist(
                [hsv],
                [0, 1],
                None,
                [50, 60],
                [0, 180, 0, 256]
            )

            if track_id not in vehicles:
                vehicles[track_id] = {
                    "hist": hist.copy(),
                    "class": class_id,
                    "observations": 1,
                }
            else:
                vehicles[track_id]["hist"] += hist
                vehicles[track_id]["observations"] += 1

    cap.release()

    for data in vehicles.values():
        data["hist"] /= data["observations"]
        cv2.normalize(data["hist"], data["hist"], alpha=1, norm_type=cv2.NORM_L1)

    return vehicles


def match_feature_sets(camera1, camera2, min_similarity=MIN_SIMILARITY):
    """Return confidence-gated, one-to-one matches for two camera feature sets."""
    candidate_pairs = []
    best_scores = {}

    for id1, data1 in camera1.items():
        best_scores[id1] = 0
        for id2, data2 in camera2.items():
            if data1["class"] != data2["class"]:
                continue

            score = cv2.compareHist(
                data1["hist"], data2["hist"], cv2.HISTCMP_CORREL
            )
            similarity = min(1.0, max(0.0, (score + 1) / 2))
            best_scores[id1] = max(best_scores[id1], similarity)
            if similarity >= min_similarity:
                candidate_pairs.append((similarity, id1, id2))

    candidate_pairs.sort(key=lambda pair: (-pair[0], str(pair[1]), str(pair[2])))
    assignments = {}
    used_camera2_ids = set()

    for similarity, id1, id2 in candidate_pairs:
        if id1 in assignments or id2 in used_camera2_ids:
            continue
        assignments[id1] = (id2, similarity)
        used_camera2_ids.add(id2)

    return [
        [id1, *assignments.get(id1, ("No candidate", best_scores[id1]))]
        for id1 in sorted(camera1, key=str)
    ]


def match_cameras(video_paths=None):
    video_paths = [
        Path(video_path)
        for video_path in (discover_videos() if video_paths is None else video_paths)
    ]
    if len(video_paths) < 2:
        raise ValueError("At least two input videos are required for camera matching.")

    features_by_video = {}
    for video_path in video_paths:
        features_by_video[video_path.name] = get_vehicle_features(video_path)

    results = []
    for video_a, video_b in combinations(video_paths, 2):
        video_a_name = video_a.name
        video_b_name = video_b.name
        pair_results = match_feature_sets(
            features_by_video[video_a_name],
            features_by_video[video_b_name],
        )
        print(f"\n{video_a_name} vs {video_b_name}")
        for vehicle_a_id, vehicle_b_id, similarity in pair_results:
            results.append([
                video_a_name,
                vehicle_a_id,
                video_b_name,
                vehicle_b_id,
                similarity,
            ])
            print(
                f"Vehicle {vehicle_a_id} -> {vehicle_b_id} | "
                f"Similarity: {similarity:.2f}"
            )

    csv_file = PROJECT_ROOT / "outputs" / "camera_matching_results.csv"
    csv_file.parent.mkdir(parents=True, exist_ok=True)

    with csv_file.open("w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Video A",
            "Vehicle A ID",
            "Video B",
            "Vehicle B ID",
            "Similarity",
        ])

        writer.writerows(results)

    print("\nMatching completed!")
    print("Results saved:", csv_file)


if __name__ == "__main__":

    match_cameras()