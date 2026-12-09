import csv
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

from backend.vehicle_classes import VEHICLE_CLASS_IDS, VEHICLE_TYPE_NAMES
from backend.vehicle_graph import tree_graph_edges


PROJECT_ROOT = Path(__file__).resolve().parents[1]
model = YOLO(str(PROJECT_ROOT / "yolov8n.pt"))


def convert_to_browser_mp4(raw_video, output_video):
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    converted_video = output_video.with_name(output_video.stem + "_h264_work.mp4")
    try:
        subprocess.run(
            [
                ffmpeg, "-y", "-i", str(raw_video), "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
                str(converted_video),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if not converted_video.is_file() or converted_video.stat().st_size == 0:
            raise RuntimeError("H.264 conversion produced an empty video.")

        subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(converted_video), "-f", "null", "-"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        converted_video.replace(output_video)
    except subprocess.CalledProcessError as exc:
        error_text = (exc.stderr or "").strip()
        raise RuntimeError(
            f"H.264 video conversion or validation failed: {error_text[-1500:]}"
        ) from exc


def map_trajectory(video_path, output_video):
    """Track vehicles, save annotated H.264 video, and export trajectory points."""
    video_path = Path(video_path)
    output_video = Path(output_video)
    if not video_path.is_absolute():
        video_path = PROJECT_ROOT / video_path
    if not output_video.is_absolute():
        output_video = PROJECT_ROOT / output_video
    output_video.parent.mkdir(parents=True, exist_ok=True)

    print("Processing:", video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    raw_video = output_video.with_name(output_video.stem + "_raw_work.mp4")
    writer = cv2.VideoWriter(
        str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create temporary video: {raw_video}")

    model.predictor = None  # Start a fresh tracker for this camera.
    trajectories = defaultdict(list)
    csv_path = output_video.with_suffix(".csv")
    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            result = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=VEHICLE_CLASS_IDS,
                conf=0.25,
                imgsz=640,
                verbose=False,
            )[0]

            vehicle_centers = {}
            vehicle_boxes = []
            if result.boxes is not None and result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().numpy().astype(int)
                track_ids = result.boxes.id.cpu().numpy().astype(int)
                class_ids = result.boxes.cls.cpu().numpy().astype(int)
                for (x1, y1, x2, y2), track_id, class_id in zip(
                    boxes, track_ids, class_ids
                ):
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    vehicle_type = VEHICLE_TYPE_NAMES[class_id]
                    trajectories[track_id].append(
                        (frame_count - 1, cx, cy, vehicle_type)
                    )
                    vehicle_centers[track_id] = (cx, cy)
                    vehicle_boxes.append(
                        (x1, y1, x2, y2, track_id, cx, cy, vehicle_type)
                    )

            for vehicle_a, vehicle_b in tree_graph_edges(vehicle_centers):
                cv2.line(
                    frame,
                    vehicle_centers[vehicle_a],
                    vehicle_centers[vehicle_b],
                    (255, 0, 0),
                    2,
                    cv2.LINE_AA,
                )

            for x1, y1, x2, y2, track_id, cx, cy, vehicle_type in vehicle_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"ID: {track_id} {vehicle_type}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                )
                cv2.circle(frame, (cx, cy), 4, (255, 0, 0), -1, cv2.LINE_AA)

            writer.write(frame)
            if frame_count % 50 == 0:
                print("Processed frames:", frame_count)
    finally:
        cap.release()
        writer.release()

    try:
        convert_to_browser_mp4(raw_video, output_video)
    except ImportError as exc:
        raise RuntimeError(
            "Install imageio-ffmpeg to create a browser-playable H.264 video: "
            "python -m pip install imageio-ffmpeg"
        ) from exc
    raw_video.unlink(missing_ok=True)

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        csv_writer = csv.writer(file)
        csv_writer.writerow([
            "Vehicle ID",
            "Vehicle Type",
            "Frame",
            "Timestamp (s)",
            "X Coordinate",
            "Y Coordinate",
        ])
        for track_id, points in trajectories.items():
            for frame_index, x, y, vehicle_type in points:
                csv_writer.writerow([
                    track_id,
                    vehicle_type,
                    frame_index,
                    round(frame_index / fps, 3),
                    x,
                    y,
                ])

    print(f"Saved browser-playable video: {output_video}")
    print(f"Saved trajectory data: {csv_path}")
