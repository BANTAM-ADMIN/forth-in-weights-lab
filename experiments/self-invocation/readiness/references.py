"""Independent function values for all new modules, used after decoding."""

from itertools import product


def expected(name):
    if name == "pageindex":
        for page in range(1, 34):
            for slot in range(8):
                n = (page - 1) * 8 + slot
                yield "page", (n,), page
                yield "slot", (n,), slot
    elif name == "endpoints":
        for a, b in product(range(-9, 10), repeat=2):
            lo, hi = sorted((a, b))
            yield "left", ((a, b),), lo
            yield "right", ((a, b),), hi
    elif name == "weekday":
        week = list(range(7))
        for d in week:
            yield "tomorrow", (d,), (week[1:] + week[:1])[d]
            yield "yesterday", (d,), (week[-1:] + week[:-1])[d]
    elif name == "span":
        for lo in range(-16, 17):
            for hi in range(lo, 17):
                members = list(range(lo, hi + 1))
                yield "length", (lo, hi), len(members)
                yield "middle", (lo, hi), members[(len(members) - 1) // 2]
    elif name == "marks":
        for n in range(6):
            for chars in product(".-a", repeat=n):
                s = "".join(chars)
                yield "dots", (s,), sum(c == "." for c in chars)
                yield "dashes", (s,), sum(c == "-" for c in chars)
    elif name == "packed":
        for high, low in product(range(256), repeat=2):
            word = int.from_bytes(bytes([high, low]), "big")
            yield "upper", (word,), high
            yield "lower", (word,), low
    elif name == "triples":
        for args in product(range(-5, 6), repeat=3):
            lo, middle, hi = sorted(args)
            yield "median3", args, middle
            yield "spread3", args, hi - lo
    elif name == "postage":
        for units in range(1, 11):
            for spare in range(50):
                args = (units * 50 - spare,)
                yield "units", args, units
                yield "unused", args, spare
    elif name == "pathparts":
        for count in (1, 2, 3):
            for parts in product(("a", "ab", "long", ".hidden"), repeat=count):
                args = ("/".join(parts),)
                yield "first_part", args, parts[0]
                yield "last_part", args, parts[-1]
    elif name == "switches":
        for n in range(7):
            for seq in product((False, True), repeat=n):
                args = (list(seq),)
                yield "all_on", args, False not in seq
                yield "any_on", args, True in seq
    else:
        raise ValueError(name)
