import unittest
from streaks import longest_on, on_runs


class Streaks(unittest.TestCase):
    def test_longest(self):
        self.assertEqual(longest_on([True, True, False, True]), 2)
        self.assertEqual(longest_on([]), 0)

    def test_count(self):
        self.assertEqual(on_runs([True, False, True, True]), 2)
        self.assertEqual(on_runs([False]), 0)


if __name__ == "__main__":
    unittest.main()
