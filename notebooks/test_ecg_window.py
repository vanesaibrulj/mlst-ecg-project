import unittest

from ecg_window import window_bounds


class WindowTests(unittest.TestCase):
    def test_normal_window(self):
        self.assertEqual(window_bounds(650000, 360, 300, 10), (108000, 111600))

    def test_last_window(self):
        # The sliders can request 30 seconds when only 5,600 samples remain.
        self.assertEqual(window_bounds(650000, 360, 1790, 30), (644400, 650000))
        for start in range(0, 1791, 5):
            for seconds in range(5, 31, 5):
                a, b = window_bounds(650000, 360, start, seconds)
                self.assertEqual(b - a, min(seconds * 360, 650000 - start * 360))

    def test_empty_or_invalid_window(self):
        for start, seconds in [(10, 1), (11, 5), (-1, 3), (0, 0)]:
            with self.subTest(start=start, seconds=seconds), self.assertRaises(ValueError):
                window_bounds(3600, 360, start, seconds)


if __name__ == "__main__":
    unittest.main()
