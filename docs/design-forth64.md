# Design: hexaforth-64 in the weights

2026-11-17. Started at the user's word, on CPU only. This note is the plan. The
circuit has since been built and checked: `results-forth64.md`.

## Why

The machine in the weights is hexaforth with 16-bit cells: `1000 dup * .` prints
16960. hexaforth is a 64-bit machine by nature; 16 was this project's choice, to keep
the first build small. A 64-bit machine makes ordinary `*` and `.` right, and is the
machine hexaforth's own desktop is written for.

## What is done (CPU, checked)

- **The real 64-bit kernel**, built by hexaforth's own toolchain with no display
  (`kernel/build64.sh`, `out/kernel/nuc64.hex`). It has the same 11,622 instructions
  as the 16-bit one, and because a 64-bit cell holds four instructions it is smaller in
  cells: 1,568 that are not zero, the last at `0xE57`, in 14 pages of 128. The 16-bit
  image has 4,267 in 40 pages.
- **The trace format** (`fiw/spec64.py`). A write is the address and then the value 16
  bits at a time, lowest first: four value tokens for a cell of memory or a stack, one
  for the program counter, a depth or a keyboard cell. So a value token is still one of
  65,536. Memory is 8,192 cells (`ADDR_BITS` 13), which is 32,768 instructions.
- **The reference machine** (`fiw/ref64.py`), the 16-bit one made wide: an instruction
  is fetched from a quarter of a cell, and the program counter counts instructions. On
  six sessions typed at the kernel (definitions, 64-bit products, shifts, hex, division,
  recursion, comparisons, an unknown word) it prints exactly what hexaforth's own `vm.c`
  prints (`tests/test_ref64.py`).

| | 16-bit | 64-bit |
|---|---|---|
| Boot to the first prompt | 2,604 instructions, 15,236 tokens | 2,583 instructions, 20,962 tokens |
| Tokens an instruction | 5.9 to 6.7 | 8.1 to 9.4 |
| `100000 dup * .` | 57600 (wrapped) | 10000000000 |

## The circuit: how it is meant to go

Settled on the `forth64` branch, after reading the 16-bit circuit again and counting what
the 64-bit kernel uses. It replaces an earlier sketch that worked a quarter of a value
at a time: the kernel has instructions that fetch from memory and add, compare or
multiply in one go (19 add, 5 multiply, and so on), so the operand from memory has to
be whole when the instruction starts, as the stack's are.

**Everything whole at the step, as now, four times as wide.** At `STEP` the circuit
reads the instruction, T, N, R and one cell of memory, each all 64 bits, and latches
them. The arithmetic is worked out from the latch at every token of the record, and
the token to say is the right 16 bits of the right value.

**A cell is four rows.** A head holds 128 rows of 16 bits. A page of 128 cells is four
heads, one for each quarter of a cell, all keyed by the cell's address; a write goes to
the head whose quarter is being written. So T, N and R are four heads each where they
are one, and a page of memory is four heads for the operand. The instruction is
fetched by the program counter: its top bits are the cell and its low two say which
of the four heads answers. About 32 pages of cells cover the kernel with room to
grow: some 190 memory heads where there are 120.

**Which address, and which quarter.** In the 16-bit trace a value follows its address
at once, and the write's key is taken from the token before. Here a value's last
quarter is four tokens after its address, further than a head can look back. So the
address named is kept in a register of its own, written at each `ADDR` token and read
at every token. Which quarter a `VAL` token is comes from how many `VAL` tokens are
straight before it, which a head can see.

**The sum.** Sixteen base-16 digits, each pair's sum, then every carry at once from
which digits make one and which pass one on, then the digits. No deeper than the
16-bit adder.

**Comparisons, shifts, zero.** The same as now over sixteen digits or 64 places.

**The product.** In base 4, not base 16: 32 digits a side, 528 digit products for the
low 64 bits, each one of nine cases. A column's sum is at most 158, inside the eight
bits a value may need. The columns are split into base-4 digits and summed again,
twice, which leaves two numbers to add, and those are added as the sum is. About
seven levels and 12,000 to 15,000 units, where carrying column to column would be 32
levels deep.

**Sizes that change.** `VAR_BASE` is cell `0x800`, so a variable's cell is its twelve
bits plus 2,048 and not the bits with one set above them. A literal may be shifted by
24 as well as 0 and 12. Addresses of memory are below 8,192 and everything else is
written as its distance from there.

## Stages, each checked against the reference before the next

1. Fetch, literals, the stacks, jumps and calls, and the logic that splits by quarter
   (add, AND, OR, XOR, invert, fetch, store). Programs that use nothing else.
2. Comparisons and the branch on zero.
3. Shifts.
4. Multiply.
5. The ports. Then the kernel's boot, token by token, then a session typed at it.
6. The stock model on the card, and a prompt like `./forth.sh`.

Each stage is tested as the 16-bit build was: the circuit evaluated on the CPU against
the reference's trace, with every value checked to be exact in bfloat16.

## What it will cost when it runs

About 9 tokens an instruction for 6.7, and a deeper model, so perhaps half the speed
or less. A wider multiply in one instruction, where the 16-bit machine's wide multiply
is a loop of thousands of tokens.

## Not decided

- How the display's cells would be held, if the desktop is the aim after this.
