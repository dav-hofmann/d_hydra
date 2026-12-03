from analyze.media import describe_letterboxes
import unittest
from unittest.mock import patch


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
