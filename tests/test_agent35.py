"""The agent's loop, on the machine in the model, with the language model's replies scripted.

Run alone, on the GPU (it builds the machine and has the kernel compile the loop: a few minutes):
    MEM=24g ./run.sh --gpu python -m pytest tests/test_agent35.py -s
"""
import torch

from fiw import agent35, forth35

GOOD, BAD, END = "ok\n```bash\ntrue\n```", "no command here", f"```bash\necho {agent35.DONE}\n```"


class Scripted:
    seconds = 0.0

    def __init__(self, replies):
        self.replies = list(replies)

    def reply(self, messages):
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def test_every_way_the_loop_can_end():
    chip = agent35.Chip(forth35.as_model(forth35.build()).cuda())
    chip.run()
    chip.type(agent35.WORD)
    assert "error" not in chip.run()
    where = agent35.scratch({}, "test")
    quiet = lambda *a: None
    go = lambda replies, limit: agent35.work(chip, Scripted(replies), [], where, limit, show=quiet)
    assert go([GOOD, GOOD, END], 8) == {"ended": "done", "model_calls": 3, "machine_tokens": go([GOOD, GOOD, END], 8)["machine_tokens"]}
    r = go([GOOD], 4)                                           # never finishes: the limit of model calls stops it
    assert (r["ended"], r["model_calls"]) == ("limit of model calls", 4)
    r = go([BAD], 8)                                            # three replies in the wrong form in a row
    assert (r["ended"], r["model_calls"]) == ("three replies in the wrong form", 3)
    r = go([BAD, BAD, GOOD, BAD, BAD, GOOD, END], 8)            # a good reply starts the count again
    assert (r["ended"], r["model_calls"]) == ("done", 7)
    r = go([END], 0)                                            # no calls allowed
    assert (r["ended"], r["model_calls"]) == ("limit of model calls", 0)
    print(f"{chip.checked:,} machine tokens, every one the model's own")
