import unittest
from stride import last_index, valid_index


class Indices(unittest.TestCase):
    def test_last(self):
        self.assertEqual(last_index(0), -1)
        self.assertEqual(last_index(3), 2)

    def test_bounds(self):
        for i, n, expected in [(2, 3, True), (3, 3, False), (-1, 2, False), (0, 0, False)]:
            self.assertIs(valid_index(i, n), expected)


if __name__ == '__main__':
    unittest.main()
