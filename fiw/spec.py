"""Cells and tokens of the 16-bit Forth machine as a trace.

All machine state is one flat array of cells, each an unsigned 16-bit value.
The trace is a sequence of writes ``ADDR a`` ``VAL v`` grouped into records
that end in ``STEP``; one record is one instruction.  A cell never written
reads as zero.
"""

MASK = 0xFFFF
NUM_VALUES = 1 << 16

# --- cells ------------------------------------------------------------------
MEM = 0
MEM_CELLS = 1 << 16         # ADDR_BITS = 16 in the oracle's build: the real 16-bit machine
STACK_CELLS = 256
# Under each stack is one more cell, as in vm.h (DSTACK_park, RSTACK_park): the top
# of a stack is the cell at depth - 1, and that is where the top is when the stack
# is empty.  The kernel runs with empty stacks, so these are used.
DS = MEM + MEM_CELLS + 1    # data stack, bottom first; DS - 1 is its park cell
RS = DS + STACK_CELLS + 1   # return stack, bottom first; RS - 1 is its park cell
PC = RS + STACK_CELLS
SP = PC + 1                 # data stack depth
RSP = PC + 2                # return stack depth
OUTC = PC + 3               # a write here is a character put out (port 0xf1)
INP = PC + 4                # how many characters of the keyboard tape have been read
TAPE = PC + 5               # the keyboard: the text to be typed, written at boot
TAPE_CELLS = 1024           # a cell never written is 0, which is the end of the text
NUM_CELLS = TAPE + TAPE_CELLS

VAR_BASE = 0x4000 // 2      # vm_constants.h: 0x4000 / CELL_BYTES
PORT_EMIT = 0xF1
PORT_KEY = 0xE0             # read: the next character typed
PORT_KEYQ = 0xE1            # read: is there one?  Always true, as in vm.c
PORT_SP = 0xD0              # read: the data stack's depth.  Write: set it (only down or the same)
PORT_RSP = 0xD1             # the same for the return stack

# --- tokens -----------------------------------------------------------------
VAL_BASE = 0
ADDR_BASE = NUM_VALUES
STEP = ADDR_BASE + NUM_CELLS
BOOT = STEP + 1
HALT = STEP + 2
FAULT = STEP + 3
VOCAB_SIZE = STEP + 4


def val_token(v: int) -> int:
    assert 0 <= v <= MASK, v
    return VAL_BASE + v


def addr_token(a: int) -> int:
    assert 0 <= a < NUM_CELLS, a
    return ADDR_BASE + a


def is_val(t: int) -> bool:
    return VAL_BASE <= t < ADDR_BASE


def is_addr(t: int) -> bool:
    return ADDR_BASE <= t < STEP


def token_name(t: int) -> str:
    if is_val(t):
        return f"={t - VAL_BASE:#06x}"
    if is_addr(t):
        a = t - ADDR_BASE
        for name, base, n in (("pc", PC, 1), ("sp", SP, 1), ("rsp", RSP, 1), ("out", OUTC, 1),
                              ("inp", INP, 1), ("tape", TAPE, TAPE_CELLS),
                              ("ds", DS, STACK_CELLS), ("rs", RS, STACK_CELLS)):
            if base <= a < base + n:
                return f"@{name}" + (f"[{a - base}]" if n > 1 else "")
        return f"@{a:#06x}"
    return {STEP: "STEP", BOOT: "BOOT", HALT: "HALT", FAULT: "FAULT"}.get(t, f"?{t}")
