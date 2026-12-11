import unittest
import blocks


class Boundaries(unittest.TestCase):
    def test_blocks_needed(self):
        for a, b, expected in [(0, 5, 0), (1, 5, 1), (12, 5, 3), (20, 5, 4)]:
            with self.subTest(a=a, b=b):
                self.assertEqual(blocks.blocks_needed(a, b), expected)

    def test_padding_needed(self):
        for a, b, expected in [(0, 5, 0), (1, 5, 4), (9, 5, 1), (20, 5, 0)]:
            with self.subTest(a=a, b=b):
                self.assertEqual(blocks.padding_needed(a, b), expected)


if __name__ == '__main__':
    unittest.main()
