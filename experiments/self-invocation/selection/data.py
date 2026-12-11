"""Function signatures, requirements, starting expressions and completed expressions."""

TRAIN = {
    "temperature": [
        (
            "fahrenheit(c)",
            "convert Celsius to Fahrenheit",
            "c * 9 / 5",
            "c * 9 / 5 + 32",
        ),
        (
            "celsius(f)",
            "convert Fahrenheit to Celsius",
            "f * 5 / 9",
            "(f - 32) * 5 / 9",
        ),
    ],
    "geometry": [
        ("area(w, h)", "return the area of a rectangle", "w + h", "w * h"),
        ("perimeter(w, h)", "return its perimeter", "w * h", "2 * (w + h)"),
    ],
    "digits": [
        (
            "ones(n)",
            "return the units digit of a nonnegative integer",
            "n // 10",
            "n % 10",
        ),
        ("tens(n)", "return its tens digit", "n % 10", "n // 10 % 10"),
    ],
    "timing": [
        (
            "hours(n)",
            "return the number of whole hours in n minutes",
            "n % 60",
            "n // 60",
        ),
        ("minutes(n)", "return the leftover minutes", "n // 60", "n % 60"),
    ],
    "quantities": [
        ("dozens(n)", "return complete dozens", "n % 12", "n // 12"),
        (
            "leftover(n)",
            "return the count left over after complete dozens",
            "n // 12",
            "n % 12",
        ),
    ],
    "arithmetic": [
        ("square(n)", "return n raised to the second power", "n + n", "n * n"),
        ("cube(n)", "return n raised to the third power", "n * n", "n ** 3"),
    ],
    "parity": [
        ("even(n)", "tell whether n is even", "n % 2 == 1", "n % 2 == 0"),
        ("odd(n)", "tell whether n is odd", "n % 2 == 0", "n % 2 == 1"),
    ],
    "sequence": [
        ("predecessor(n)", "return the preceding integer", "n + 1", "n - 1"),
        ("successor(n)", "return the following integer", "n - 1", "n + 1"),
    ],
    "comparison": [
        ("smaller(a, b)", "return the smaller input", "max(a, b)", "min(a, b)"),
        ("larger(a, b)", "return the larger input", "min(a, b)", "max(a, b)"),
    ],
    "textops": [
        ("heading(s)", "convert the input to upper case", "s.lower()", "s.upper()"),
        ("trim(s)", "remove surrounding whitespace", "s.lstrip()", "s.strip()"),
    ],
    "fraction": [
        ("half(x)", "divide x by two", "x * 2", "x / 2"),
        ("twice(x)", "multiply x by two", "x / 2", "x * 2"),
    ],
    "strings": [
        (
            "first(s)",
            "return the first character of a nonempty string",
            "s[-1]",
            "s[0]",
        ),
        ("last(s)", "return the last character of a nonempty string", "s[0]", "s[-1]"),
    ],
}
HOLDOUT = {
    "angles": [
        (
            "normalize(degrees)",
            "wrap an angle into the interval from 0 through 359",
            "degrees % 180",
            "degrees % 360",
        ),
        (
            "opposite(degrees)",
            "return the opposite heading in that interval",
            "degrees + 180",
            "(degrees + 180) % 360",
        ),
    ],
    "distances": [
        (
            "manhattan(x, y)",
            "compute Manhattan distance from the origin",
            "abs(x + y)",
            "abs(x) + abs(y)",
        ),
        (
            "chebyshev(x, y)",
            "compute Chebyshev distance from the origin",
            "min(abs(x), abs(y))",
            "max(abs(x), abs(y))",
        ),
    ],
    "nibbles": [
        (
            "low(value)",
            "extract the low four bits of a byte",
            "value >> 4",
            "value & 15",
        ),
        ("high(value)", "extract its high four bits", "value & 15", "value >> 4"),
    ],
    "percentage": [
        (
            "clamp(value)",
            "clamp integers to the inclusive range 0 to 100",
            "min(value, 100)",
            "max(0, min(value, 100))",
        ),
        (
            "in_range(value)",
            "tell whether an integer is within that inclusive range",
            "0 < value < 100",
            "0 <= value <= 100",
        ),
    ],
}
