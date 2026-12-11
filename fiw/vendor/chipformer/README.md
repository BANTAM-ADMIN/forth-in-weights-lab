Vendored from https://github.com/divagr18/qwenputer at commit 0cab570 (MIT; see LICENSE):
`dsl/graph.py`, `dsl/lib.py`, `dsl/evaluate.py`, `dsl/batch.py`, `compile.py`, `dense.py`.

Changes made here, and nothing else:
- `dsl/lib.py`: `MAX_POS` is `1 << 18` (was `1 << 22`), so that a keyed lookup over this
  machine's 67,077 cells (the full 65,536 of memory, the stacks and the keyboard tape)
  keeps every score below 2^53.
- `compile.py`: the CHIP-8 imports and `machine_spec` are removed; `vocab_size` is a
  required argument and the config carries no machine constants.
