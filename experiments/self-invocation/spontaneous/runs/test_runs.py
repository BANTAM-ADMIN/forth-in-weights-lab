import unittest
from runs import collapse_runs


class CharacterTest(unittest.TestCase):
    def test_runs(self):
        for text, expected in [("", ""), ("bookkeeper", "bokeper"), ("aabba", "aba"), ("a a", "a a")]:
            with self.subTest(text=text):
                self.assertEqual(collapse_runs(text), expected)


if __name__ == "__main__":
    unittest.main()
