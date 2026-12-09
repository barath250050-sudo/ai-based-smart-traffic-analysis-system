import tempfile
import unittest
from pathlib import Path

from backend.video_input import discover_videos, tracked_output_paths


class VideoInputTests(unittest.TestCase):
    def test_discovers_supported_video_files_in_name_order(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            for name in ("camera2.MP4", "tr 3.mp4", "camera1.avi", "notes.txt"):
                (directory / name).touch()

            videos = discover_videos(directory)

        self.assertEqual(
            [video.name for video in videos],
            ["camera1.avi", "camera2.MP4", "tr 3.mp4"],
        )

    def test_duplicate_stems_get_distinct_output_paths(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            mp4_video = directory / "camera.mp4"
            avi_video = directory / "camera.avi"
            mp4_video.touch()
            avi_video.touch()

            mp4_output, mp4_csv = tracked_output_paths(mp4_video)
            avi_output, avi_csv = tracked_output_paths(avi_video)

        self.assertNotEqual(mp4_output, avi_output)
        self.assertNotEqual(mp4_csv, avi_csv)


if __name__ == "__main__":
    unittest.main()
