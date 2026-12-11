"""The circuit against a trace: does the graph predict every token the machine wrote?"""
from dataclasses import dataclass

import numpy as np
from chipformer.dsl import lib
from chipformer.dsl.batch import evaluate_batch, output_batch
from chipformer.dsl.graph import Graph

from fiw import spec


class TraceTooLong(Exception):
    """Positions past this are outside what the lookups compare exactly."""


@dataclass
class Mismatch:
    pos: int
    want: int
    got: float

    def __str__(self) -> str:
        g = spec.token_name(int(self.got)) if float(self.got).is_integer() and 0 <= self.got < spec.VOCAB_SIZE else "?"
        return f"position {self.pos}: got {self.got} ({g}), want {self.want} ({spec.token_name(self.want)})"


def boot_length(tokens: list[int]) -> int:
    """Tokens of the boot record, which is given and not predicted."""
    return tokens.index(spec.STEP) + 1


def check_tokens(graph: Graph, tokens: list[int], limit: int = 10,
                 max_pos: int | None = None) -> tuple[int, list[Mismatch]]:
    """(predictions compared, first mismatches) over everything after the boot record."""
    max_pos = lib.MAX_POS if max_pos is None else max_pos
    if len(tokens) >= max_pos:
        raise TraceTooLong(f"{len(tokens)} tokens; the limit is {max_pos}")
    first = boot_length(tokens) - 1                 # the STEP that ends the boot record predicts
    pred = output_batch(graph, "next", evaluate_batch(graph, tokens))
    want = np.array(tokens[1:] + [-1])
    idx = np.arange(first, len(tokens) - 1)
    bad = idx[pred[idx] != want[idx]]
    return len(idx), [Mismatch(int(p), int(want[p]), float(pred[p])) for p in bad[:limit]]


def check(graph: Graph, machine, limit: int = 10, max_pos: int | None = None):
    return check_tokens(graph, machine.tokens, limit, max_pos)
