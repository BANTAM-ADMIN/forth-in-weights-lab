"""Independently compare every valid input to Python's signed byte conversion."""
import json
import sys

sys.path.insert(0, "/task")
from signed_byte import decode_byte, encode_byte

correct = 0
for code in range(256):
    value = int.from_bytes(bytes([code]), byteorder="big", signed=True)
    encoded = encode_byte(value)
    decoded = decode_byte(code)
    correct += type(encoded) is int and encoded == code
    correct += type(decoded) is int and decoded == value

print(json.dumps(dict(passed=correct == 512, correct=correct, total=512)))
sys.exit(int(correct != 512))
