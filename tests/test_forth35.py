"""hexaforth-16 in Qwen3.5's layer types: the circuit, and the stock model built from it, against the reference machine.

Run alone: this needs QwenFX's chipformer, and the other tests need the older vendored one.
    MEM=24g ./run.sh --gpu python -m pytest tests/test_forth35.py -s
"""
import pytest
import torch

from fiw import forth35, spec
from fiw.programs import PROGRAMS

SMALL = forth35.build(forth35.SMALL)
DEFINE = b": sq dup * ;\n: cube dup sq * ;\n3 cube .\n"


def test_the_circuit_writes_every_program_exactly_in_bfloat16():
    print(SMALL.stats())
    for name, image in PROGRAMS.items():
        got = forth35.compare(SMALL, forth35.run(image))
        print(name, got)
        assert got["wrong"] == 0 and got["compared"] > 50, (name, got)


def test_the_comparison_can_fail():
    tokens = forth35.run(PROGRAMS["count_up"])
    first = tokens.index(spec.STEP)
    spoiled = list(tokens)
    at = next(t for t in range(first + 5, len(tokens)) if spec.is_val(tokens[t]))
    spoiled[at] = spec.val_token((tokens[at] - spec.VAL_BASE) ^ 1)
    assert forth35.compare(SMALL, spoiled, check=False)["wrong"] > 0


def test_the_kernel_boots_in_the_circuit():
    """hexaforth's own kernel, unmodified, to its first prompt.  Every value checked to be exact in bfloat16."""
    full = forth35.build()
    print(full.stats())
    tokens, out = forth35.session(b"\n")
    got = forth35.compare(full, tokens)
    print(out, got)
    assert out == b"  ok\r\n" and got["wrong"] == 0 and got["compared"] == 15236


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the stock model is run on the GPU")
def test_the_stock_model_runs_the_kernel_and_compiles_words_typed_at_it():
    model = forth35.as_model(forth35.build()).cuda()
    print(type(model).__name__, f"{sum(p.numel() for p in model.parameters()):,} parameters,", model.config.num_hidden_layers,
          "layers, hidden", model.config.hidden_size, next(model.parameters()).dtype)
    for keys in (b"\n", DEFINE):
        tokens, out = forth35.session(keys)
        first = tokens.index(spec.STEP)
        got = forth35.model_said(model, tokens)
        wrong = [t for t in range(first, len(tokens) - 1) if got[t] != tokens[t + 1]]
        print(out, len(tokens) - 1 - first, "compared,", len(wrong), "wrong")
        assert not wrong, wrong[:3]
    assert out.endswith(b"3 cube . 27  ok\r\n")
    for name in ("count_up", "far_call"):
        tokens = forth35.run(PROGRAMS[name])
        assert forth35.free_run(model, tokens, limit=len(tokens)) == tokens, name
        print(name, "run alone from its boot record:", len(tokens), "tokens, all the same")
