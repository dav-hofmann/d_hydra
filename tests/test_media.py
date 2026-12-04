from analyze.media import describe_letterboxes, find_keyframe
import os
import shutil
import unittest
from unittest.mock import patch

SEGMENTS_TS = os.path.join(os.path.dirname(
    os.path.abspath(__file__)), "data", "segments.ts")


class TestFindKeyframe(unittest.TestCase):
    """segments.ts starts at 1.483333s and has a keyframe every 1.25s (see test_analyze_video)"""

    def setUp(self):
        self.assertTrue(shutil.which("ffprobe"), "FFmpeg not installed")

    def test_finds_next_keyframe(self):
        self.assertAlmostEqual(find_keyframe(
            SEGMENTS_TS, 3.0, None, None), 3.983333, places=5)

    def test_keyframe_at_target_is_included(self):
        self.assertAlmostEqual(find_keyframe(
            SEGMENTS_TS, 2.733333, None, None), 2.733333, places=5)

    def test_none_after_last_keyframe(self):
        self.assertIsNone(find_keyframe(SEGMENTS_TS, 9.0, None, None))


# Side names are translated, so the system locale must not affect the expected strings
@patch("analyze.media._", lambda text: text)
class TestDescribeLetterboxes(unittest.TestCase):
    def test_uneven_letterboxes(self):
        self.assertEqual(describe_letterboxes((3840, 1600, 0, 276), 3840, 2160),
                         "top 276 + bottom 284")

    def test_pillarboxes(self):
        self.assertEqual(describe_letterboxes((1440, 1080, 240, 0), 1920, 1080),
                         "left 240 + right 240")

    def test_single_side(self):
        self.assertEqual(describe_letterboxes((3840, 2000, 0, 0), 3840, 2160),
                         "bottom 160")

    def test_all_sides(self):
        self.assertEqual(describe_letterboxes((3600, 1600, 100, 280), 3840, 2160),
                         "top 280 + bottom 280 + left 100 + right 140")


if __name__ == "__main__":
    unittest.main()
