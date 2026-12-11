import unittest
from leap import is_leap_year


class CalendarTest(unittest.TestCase):
    def test_years(self):
        for year, expected in [(1999, False), (2000, True), (2024, True), (2100, False)]:
            with self.subTest(year=year):
                self.assertIs(is_leap_year(year), expected)


if __name__ == "__main__":
    unittest.main()
