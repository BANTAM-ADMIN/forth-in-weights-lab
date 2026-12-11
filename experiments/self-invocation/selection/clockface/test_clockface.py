import unittest
from clockface import hour_label


class ClockFace(unittest.TestCase):
    def test_labels(self):
        for hour, label in [(0, 12), (12, 12), (3, 3), (23, 11)]:
            with self.subTest(hour=hour):
                self.assertEqual(hour_label(hour), label)


if __name__ == '__main__':
    unittest.main()
