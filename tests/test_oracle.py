"""The oracle is hexaforth's own vm.c, built for 16-bit cells."""
from fiw import oracle

ADD = 0x6000 | (1 << 10) | (0 << 8) | (3 << 4) | (3 << 2)   # T->IN, IN+N, ->T, d-1
FETCH_T = 0x6000 | (2 << 10) | (0 << 8) | (0 << 4)          # [T]->IN, pass, ->T

COMPARED = 0


def test_literal_add():
    global COMPARED
    s = oracle.run([0x8005, 0x8007, ADD], 3)
    assert s.stopped is None
    assert s.ds == [12] and s.rs == [] and s.pc == 3
    COMPARED += 1


def test_halts_at_zero():
    global COMPARED
    s = oracle.run([0x8005, 0, 0x8007], 10)
    assert s.halted and s.ds == [5] and s.pc == 1
    COMPARED += 1


def test_last_cell_is_memory():
    global COMPARED
    # push 0xfff, add 0xf000 -> 0xffff, fetch from it: the last of the 65,536 cells
    s = oracle.run([0x8fff, 0x8000 | 0x4000 | 0x1000 | 0xf, FETCH_T], 3)
    assert s.stopped is None and s.ds == [0]
    COMPARED += 1


def test_run_many_matches_run():
    global COMPARED
    cases = [([0x8005, 0x8007, ADD], n) for n in range(4)]
    many = oracle.run_many(cases)
    assert [m.ds for m in many] == [[], [5], [5, 7], [12]]
    COMPARED += len(cases)


def test_counts():
    print(f"oracle cases compared: {COMPARED}")
    assert COMPARED >= 4
