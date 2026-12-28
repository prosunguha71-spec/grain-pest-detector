"""Automatic checks. Run: python test_project.py"""
import unittest
import numpy as np
import alerts
from detector import Detector


class Tests(unittest.TestCase):
    def test_clean_grain(self):
        clean = np.full((200, 200, 3), 200, np.uint8)
        self.assertEqual(Detector().detect(clean), [])

    def test_one_insect(self):
        image = np.full((200, 200, 3), 200, np.uint8)
        image[50:60, 50:65] = 0
        self.assertEqual(len(Detector().detect(image)), 1)

    def test_alerts(self):
        self.assertTrue(alerts.should_alert(5, 4))
        self.assertTrue(alerts.should_alert(4, 1))
        self.assertFalse(alerts.should_alert(6, 6))


if __name__ == "__main__":
    unittest.main()
