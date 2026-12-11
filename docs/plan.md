# Forth in Weights Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Compile hexaforth's 16-bit machine into the weights of a plain transformer and show, against hexaforth's own `vm.c`, that running the model runs the machine exactly.

**Architecture:** A Python reference model of hexaforth-16 emits an execution trace of `ADDR`/`VAL` write tokens, one record per instruction. The same machine is written as a circuit graph (attention lookups plus exact integer feed-forward units) using qwenputer's machine-independent compiler, which turns the graph into transformer weights. Three comparisons chain the evidence: reference model against `vm.c`, circuit against reference model, compiled weights against circuit.

**Tech Stack:** Python 3.12, numpy, pytest; gcc for the oracle; Docker for everything that compiles or runs. Vendored: `chipformer/dsl`, `compile.py`, `dense.py` from qwenputer (MIT).

**Spec:** `docs/design.md`

## Global Constraints

- Nothing is compiled or executed on the host. Every build, test and run goes through `./run.sh`, which runs the project's container. The host does file edits, `git`, and `docker` only.
- The container runs with: no network, the invoking user's uid and gid, all capabilities dropped, `no-new-privileges`, a read-only root filesystem with a tmpfs `/tmp`, 16 GB memory, 8 CPUs, 512 processes. Mounts: the project at `/work` (read-write), the hexaforth clone at `/hexaforth` (read-only). Nothing else.
- The oracle is `vm.c` from the hexaforth clone, unmodified, built with `-DCELL_BITS=16 -DADDR_BITS=14 -DSTRICT_ALIGN`.
- Cells are 16 bits. Values in tokens are unsigned, 0 to 65535.
- Memory is 16,384 cells (`ADDR_BITS=14`). This replaces the design's 4,096: the variable form addresses cells 8192 to 12287 at 16 bits, so 4,096 cannot hold it.
- One wrong token is a failure. Every check prints how many cases it compared and fails if that number is zero.
- An out-of-scope instruction (multiply, shifts, port read, any port write except `0xf1`) makes the reference model raise `OutOfScope` and the circuit emit `FAULT`. It never passes silently.
- A state that `vm.c`'s strict build stops on (fetch or store outside memory) is not a test case; generators must not produce one.
- Large or downloaded files live under `/media/deveraux/STORAGE/forth-in-weights/`. The project folder holds code and documents only.

## Review Focus

1. **Stacks near empty or full.** `vm.c` reads garbage below depth 2. Generators keep both depths in 4 to 250; a test asserts the generator never emits a case outside that.
2. **Values with the top bit set** in the signed comparison (`N < IN`) and in add with carry out. A reader would expect signed 16-bit order. Pinned in Task 3's cases.
3. **A fetch whose address is a computed value at the edge of memory** (16383) and of the stacks' cells. Pinned in Task 3.
4. **Branches and calls from a page other than 0** (bit 12 of the target set means "this page"). Pinned in Task 3 and by a program in Task 6.
5. **A trace long enough that positions approach the lookup's exact range.** Task 4 asserts the position limit is enforced with a clear error, not a wrong token.

---

### Task 1: The sandbox

**Files:**
- Create: `Dockerfile`, `run.sh`, `.gitignore`, `tests/test_sandbox.py`

**Interfaces:**
- Produces: `./run.sh <command...>` runs a command in the container with `/work` as the working directory; exit status is the command's. `./run.sh --build` builds the image `forth-in-weights:1`.

- [ ] **Step 1:** Copy the hexaforth clone from the session scratchpad to `/media/deveraux/STORAGE/forth-in-weights/ref/hexaforth` (it is at commit `a3308d7`). `git init` the project folder.
- [ ] **Step 2:** Write `Dockerfile`: `python:3.12-slim`, install `gcc`, `libc6-dev`, `make`; `pip install numpy pytest`. No project files are copied in.
- [ ] **Step 3:** Write `run.sh` with exactly the flags in Global Constraints. `--build` is the only path that uses the network.
- [ ] **Step 4:** Write `tests/test_sandbox.py`:
  - `test_not_root`: `os.getuid() != 0`
  - `test_no_network`: connecting a socket to `1.1.1.1:53` with a 2 s timeout raises `OSError`
  - `test_root_read_only`: opening `/usr/x` for writing raises `OSError`
  - `test_hexaforth_read_only`: `/hexaforth/vm.c` exists and opening `/hexaforth/x` for writing raises `OSError`
- [ ] **Step 5:** Run `./run.sh --build`, then `./run.sh pytest tests/test_sandbox.py -v`. Expected: 4 passed.
- [ ] **Step 6:** Commit.

### Task 2: The oracle

**Files:**
- Create: `oracle/hf16.c`, `oracle/build.sh`, `fiw/oracle.py`, `tests/test_oracle.py`

**Interfaces:**
- Produces: `fiw.oracle.run(image: list[int], steps: int) -> State`, where `image` is up to 16,384 16-bit cells loaded from cell 0 and execution starts at cell 0. `State` is a dataclass: `pc: int`, `ds: list[int]`, `rs: list[int]` (bottom first, unsigned 16-bit, lengths are the depths), `mem: list[int]` (16,384 cells), `out: bytes`, `halted: bool`, `stopped: str | None` (the strict build's message if it exited with status 3).

`vm()` always starts from empty stacks and runs until it meets a zero instruction or the strict step limit, so a state after N instructions is obtained by running N steps from reset.

- [ ] **Step 1:** Write `tests/test_oracle.py::test_literal_add`: image `[0x8005, 0x8007, add]` where `add` is the ALU word "input next, add, output top, data stack -1"; after 3 steps `ds == [12]`, `pc == 3`. And `test_strict_stop`: a fetch from address `0xffff` gives `stopped` not None. And `test_counts`: the test module asserts it ran at least 2 cases.
- [ ] **Step 2:** Run; expected: fails, no `fiw.oracle`.
- [ ] **Step 3:** Write `oracle/hf16.c`: `#include` the clone's `vm.c` so the static `strict_steps` is reachable; read a binary image from a file, set `strict_steps` from `argv`, run `vm()`, print pc, both stacks, memory and captured output as one JSON line. `oracle/build.sh` compiles it to `/tmp/hf16` following the compile line at `rtl/Makefile:76-79` of the clone, without the test files.
- [ ] **Step 4:** Write `fiw/oracle.py`: builds the binary on first use, runs it with `subprocess`, parses the line.
- [ ] **Step 5:** Run `./run.sh pytest tests/test_oracle.py -v`. Expected: pass.
- [ ] **Step 6:** Commit.

### Task 3: Instruction encoding and the reference model

**Files:**
- Create: `fiw/spec.py`, `fiw/asm.py`, `fiw/ref.py`, `tests/test_ref.py`

**Interfaces:**
- `fiw/spec.py` produces the cell map and token ids:
  - `MEM = 0`, `MEM_CELLS = 16384`, `DS = 16384`, `RS = 16640`, `STACK_CELLS = 256`, `PC = 16896`, `SP = 16897`, `RSP = 16898`, `OUTC = 16899`, `NUM_CELLS = 16900`
  - `VAL_BASE = 0` (65,536 values), `ADDR_BASE = 65536`, then `STEP`, `BOOT`, `HALT`, `FAULT`; `VOCAB_SIZE`
  - `val_token(v)`, `addr_token(a)`, `is_val(t)`, `is_addr(t)`, `token_name(t)`
- `fiw/asm.py` produces `lit(v, shift=0, add=False)`, `var_fetch(i)`, `var_store(i)`, `jump(t)`, `jump0(t)`, `call(t)`, `alu(inp, op, out, d=0, r=0, ret=False)` each returning a 16-bit int, with constants `IN_N, IN_T, IN_MEM, IN_R`, `OUT_T, OUT_R, OUT_IO, OUT_MEM`, and `OP_*` for the sixteen operations. Bit positions: literal flag 15; literal add 14, shift 13-12, value 11-0; type 14-13 (0 jump, 1 jump-if-zero, 2 call, 3 ALU); target 12-0; return 12; input 11-10; output 9-8; operation 7-4; data movement 3-2; return movement 1-0; movement codes 0, 1 (+1), 3 (-1), 2 (-2).
- `fiw/ref.py` produces:
  - `class OutOfScope(Exception)`
  - `class Machine`: `__init__(image: list[int])`, `cells: list[int]` (the flat state, length `NUM_CELLS`), `tokens: list[int]` (the whole trace so far, starting with the boot record), `step() -> list[int]` (executes one instruction, appends and returns its record's tokens; returns `[HALT]` at a zero instruction), `halted: bool`
  - `replay(tokens) -> list[int]`: the cell array a trace produces
  - `state(cells) -> State` (the oracle's `State`, without `stopped`)

Semantics the builder must take from `vm.c` lines 289-496 of the clone, not from this plan. Two representation decisions are fixed here:
- The stacks are arrays only: top of data stack is `cells[DS + sp - 1]`, next is `cells[DS + sp - 2]`, top of return is `cells[RS + rsp - 1]`. There is no separate top register in the trace.
- Which cells a record writes depends only on the instruction's bits, never on values. Order within a record: data stack cells in ascending index, return stack cells ascending, the memory cell, `OUTC`, `SP`, `RSP`, `PC`, then `STEP`. The boot record is `BOOT`, a write for every non-zero image cell in ascending order, `SP`, `RSP`, `PC`, `STEP`.

- [ ] **Step 1:** Write `tests/test_ref.py`:
  - `test_every_in_scope_alu_encoding`: for each of the 8,192 ALU encodings that is in scope, from 3 random states each (seeded; depths 4 to 250; every stack cell a valid memory address so fetches and stores are in range; memory random), run the encoding as the last instruction of a program whose prefix builds the state with literals and to-return moves; assert `state(machine.cells)` equals `oracle.run(image, n)` on `pc`, `ds`, `rs`, `mem`, `out`. Skip a case the oracle stops on; assert fewer than 5% are skipped. Print the number compared; assert it exceeds 10,000.
  - `test_literals_variables_branches`: all four literal shift and add forms on values including `0xfff`; variable fetch and store at index 0 and 4095; jump, jump-if-zero taken and not taken, call, each with a kernel target and a this-page target from a program placed at cell `0x1000`.
  - `test_signed_and_edges`: `N < IN` with `0x8000` against `0x7fff` both ways; add `0xffff + 1`; fetch from address 16383.
  - `test_out_of_scope_raises`: multiply raises `OutOfScope`.
  - `test_replay_roundtrip`: `replay(machine.tokens) == machine.cells` after 200 steps of a loop program.
  - `test_generator_depths`: every generated case has both depths in 4 to 250.
- [ ] **Step 2:** Run; expected: fails on import.
- [ ] **Step 3:** Write `fiw/spec.py`, `fiw/asm.py`, `fiw/ref.py`.
- [ ] **Step 4:** Run `./run.sh pytest tests/test_ref.py -v`. Expected: pass, with the compared count printed.
- [ ] **Step 5:** Commit.

### Task 4: The circuit

**Files:**
- Create: `fiw/vendor/chipformer/` (copies of qwenputer's `dsl/graph.py`, `dsl/lib.py`, `dsl/evaluate.py`, `dsl/batch.py`, `compile.py`, `dense.py`, with its `LICENSE` and a `README` naming the source commit), `fiw/circuit.py`, `fiw/check.py`, `tests/test_circuit.py`
- Modify: the vendored `compile.py` only to remove its CHIP-8 imports (`vocab_size` becomes a required argument; `machine_spec` is dropped).

**Interfaces:**
- Consumes: `fiw.spec`, `fiw.ref.Machine`.
- Produces: `fiw.circuit.build() -> Circuit` with output `"next"` (the id of the next token); `fiw.check.check(graph, machine, steps) -> tuple[int, list[Mismatch]]`, which feeds the reference trace token by token through the vendored `Evaluator` and compares the graph's `"next"` at every position after the boot record with the token that actually follows.

Decisions fixed here:
- `MAX_POS = 1 << 20` in the vendored `lib.py`, so that the keyed lookup's largest score, with 16,900 keys, stays below 2^53. `check` raises `TraceTooLong` before position `MAX_POS`.
- A `VAL` token's embedding carries its 16 bits as 16 token features; lookups that read a cell return the value and those 16 bits, so logic operations and instruction decode use no bit-extraction units.
- The structure follows qwenputer's `chip8.py`: a context computed at each record start (`STEP` or `BOOT`), copied to every position of the record by one head, and a per-position step that picks which write of the record comes next and whether its `ADDR` or its `VAL` is being predicted.

- [ ] **Step 1:** Write `tests/test_circuit.py`:
  - `test_single_instructions`: the Task 3 generator at 1 state per in-scope ALU encoding plus the literal, variable and branch cases; `check` over the final record of each; zero mismatches; compared count printed and above 4,000.
  - `test_fault_token`: a multiply instruction makes the graph predict `FAULT`.
  - `test_halt_token`: a zero instruction makes it predict `HALT`.
  - `test_trace_too_long`: `check` with a position limit patched to 100 raises `TraceTooLong`.
- [ ] **Step 2:** Run; expected: fails on import.
- [ ] **Step 3:** Vendor the files; write `fiw/circuit.py` and `fiw/check.py`.
- [ ] **Step 4:** Run `./run.sh pytest tests/test_circuit.py -v`. Expected: pass.
- [ ] **Step 5:** Commit.

### Task 5: The compiled transformer

**Files:**
- Create: `fiw/build.py`, `tests/test_dense.py`

**Interfaces:**
- Consumes: `fiw.circuit.build`, vendored `compile_graph` and `dense.forward`.
- Produces: `python -m fiw.build --out /work/out/model` writes the weights and a `config.json`; prints layers, width, heads, feed-forward units, total and nonzero parameters. `out/` is git-ignored.

- [ ] **Step 1:** Write `tests/test_dense.py::test_dense_matches_trace`: for 20 short programs (boot record under 40 cells, 8 instructions each, drawn from the Task 3 generator), run the compiled weights through `dense.forward` over the whole trace; at every position after the boot record the argmax of the logits equals the next token. Print positions compared; assert above 500. And `test_attention_is_one_hot`: the largest attention weight in every head at every position exceeds `1 - 1e-9`.
- [ ] **Step 2:** Run; expected: fails on import.
- [ ] **Step 3:** Write `fiw/build.py`.
- [ ] **Step 4:** Run `./run.sh pytest tests/test_dense.py -v`, then `./run.sh python -m fiw.build --out out/model`. Expected: pass; statistics printed.
- [ ] **Step 5:** Commit.

### Task 6: Programs and the report

**Files:**
- Create: `fiw/programs.py`, `tests/test_programs.py`, `docs/results.md`

**Interfaces:**
- Consumes: `fiw.asm`, `fiw.ref.Machine`, `fiw.check.check`, `fiw.oracle.run`.
- Produces: `fiw.programs.PROGRAMS: dict[str, list[int]]` with `count_up` (a loop from -10 up to 0), `sum_1_to_100` (leaves 5050), `recursive` (a word that calls itself to depth 20), `store_and_return` (a called word ending in the single store, drop-two, return instruction, value `0x730B`), `hello` (prints `hello` through port `0xf1`), `far_call` (the routine at cell `0x1000`, called and returning across pages).

- [ ] **Step 1:** Write `tests/test_programs.py`: for each program, run the reference model to `HALT`; assert its final state equals the oracle's; assert `check` over the whole trace has zero mismatches; assert the program's stated result (`ds == [5050]`, `out == b"hello"`, and so on). `test_store_and_return_is_one_record` asserts that instruction produces exactly one record. Print total positions compared.
- [ ] **Step 2:** Run; expected: fails on import.
- [ ] **Step 3:** Write `fiw/programs.py`.
- [ ] **Step 4:** Run `./run.sh pytest -v`. Expected: every test in the project passes.
- [ ] **Step 5:** Write `docs/results.md` from the printed numbers only: scope covered, cases and positions compared at each of the three links, mismatches, model size, trace tokens per instruction (mean and maximum), what each left-out piece would need, and whether this makes the Qwen step look easier or harder than qwenputer's RISC-V.
- [ ] **Step 6:** Commit.
