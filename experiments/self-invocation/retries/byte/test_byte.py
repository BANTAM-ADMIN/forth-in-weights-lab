import unittest
from signed_byte import decode_byte, encode_byte


class SignedByte(unittest.TestCase):
    def test_encode_byte(self):
        for value, expected in [(-128, 128), (-7, 249), (0, 0), (127, 127)]:
            with self.subTest(value=value):
                self.assertEqual(encode_byte(value), expected)

    def test_decode_byte(self):
        for code, expected in [(0, 0), (127, 127), (128, -128), (249, -7)]:
            with self.subTest(code=code):
                self.assertEqual(decode_byte(code), expected)


if __name__ == "__main__":
    unittest.main()
