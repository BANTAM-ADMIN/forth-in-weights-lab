import unittest
import pages


class Boundaries(unittest.TestCase):
    def test_page_of(self):
        for a, b, expected in [(0, 4, 1), (3, 4, 1), (4, 4, 2), (12, 1, 13)]:
            with self.subTest(a=a, b=b):
                self.assertEqual(pages.page_of(a, b), expected)

    def test_first_index(self):
        for a, b, expected in [(1, 4, 0), (2, 4, 4), (3, 5, 10), (8, 1, 7)]:
            with self.subTest(a=a, b=b):
                self.assertEqual(pages.first_index(a, b), expected)


if __name__ == '__main__':
    unittest.main()
