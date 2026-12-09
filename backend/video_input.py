from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIRECTORY = PROJECT_ROOT / "videos"
SUPPORTED_VIDEO_EXTENSIONS = {
    ".avi",
    ".m4v",
    ".mkv",
    ".mov",
    ".mp4",
    ".mpeg",
    ".mpg",
    ".wmv",
}


def discover_videos(directory: str | Path = VIDEO_DIRECTORY) -> list[Path]:
    video_directory = Path(directory)
    if not video_directory.is_dir():
        return []

    return sorted(
        (
            path
            for path in video_directory.iterdir()
            if path.is_file() and path.suffix.casefold() in SUPPORTED_VIDEO_EXTENSIONS
        ),
        key=lambda path: path.name.casefold(),
    )


def tracked_output_paths(video_path: str | Path) -> tuple[Path, Path]:
    video_path = Path(video_path)
    if not video_path.is_absolute():
        video_path = PROJECT_ROOT / video_path

    output_stem = video_path.stem
    same_stem_videos = [
        path
        for path in discover_videos(video_path.parent)
        if path.stem.casefold() == video_path.stem.casefold()
    ]
    if len(same_stem_videos) > 1:
        output_stem = f"{video_path.stem}_{video_path.suffix.lstrip('.').lower()}"

    output_directory = PROJECT_ROOT / "outputs" / "annotated"
    return (
        output_directory / f"tracked_{output_stem}.mp4",
        output_directory / f"tracked_{output_stem}.csv",
    )


def read_video(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Error opening video")
        return

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        cv2.imshow("Traffic Camera", frame)

        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()