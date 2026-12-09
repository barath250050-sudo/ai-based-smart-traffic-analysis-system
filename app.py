from backend.trajectory import map_trajectory
from backend.video_input import discover_videos, tracked_output_paths

print("================================")
print("AI TRAFFIC MONITORING SYSTEM")
print("================================")

video_paths = discover_videos()
if not video_paths:
    raise SystemExit("No supported videos found in the videos folder.")

for video_path in video_paths:
    tracked_video, _ = tracked_output_paths(video_path)
    print("Starting:", video_path.name)
    map_trajectory(video_path, tracked_video)

print(f"Trajectory mapping completed for {len(video_paths)} video(s)!")