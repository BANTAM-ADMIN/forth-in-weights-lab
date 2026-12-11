def encode_byte(value):
    """Encode a signed byte as a nonnegative integer."""
    return abs(value)


def decode_byte(code):
    """Decode an unsigned byte into its signed value."""
    return code
