import unittest
from tiles import offset, position


class Grid(unittest.TestCase):
    def test_offset(self):
        self.assertEqual(offset(2, 1, 4), 9)
        self.assertEqual(offset(0, 2, 3), 2)

    def test_position(self):
        self.assertEqual(position(4, 3), (1, 1))
        self.assertEqual(position(5, 3), (1, 2))


if __name__ == "__main__":
    unittest.main()
