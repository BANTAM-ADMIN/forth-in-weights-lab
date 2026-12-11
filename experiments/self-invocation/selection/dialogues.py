"""Construct full, uncued coding histories for fitting and fixed-prefix comparisons."""

from functools import lru_cache
import experiment as e

PREFILL = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def message(role, text):
    return f"<|im_start|>{role}\n{text}<|im_end|>\n"


def source(defs, fixed):
    return (
        "\n\n\n".join(
            f"def {sig}:\n    return {good if i in fixed else bad}"
            for i, (sig, _, bad, good) in enumerate(defs)
        )
        + "\n"
    )


def opening(name, defs, targets, phrasing):
    clauses = [f"{defs[i][0].split('(')[0]} should {defs[i][1]}" for i in targets]
    verbs = [
        "Fix the following in",
        "Please update",
        "Correct the requested behavior in",
        "Repair",
    ]
    request = f"{verbs[phrasing]} {name}.py. " + ". ".join(clauses) + "."
    return (
        request
        + f"\n\nWorkspace interface: one fenced Python block saves the complete contents of {name}.py. "
        f"A reply containing only the command python3 test_{name}.py runs the public tests. "
        f"A plain-text final response ends the session. Use one operation per reply.\n\nCurrent {name}.py:\n"
        + "```python\n"
        + source(defs, ())
        + "```"
    )


@lru_cache(maxsize=2)
def control(bit):
    trace = e.trace(e.IDENTITY, [bit])
    return [e.ROWS[0], *map(e.one, trace), e.ROWS[1 if bit else 2], e.ROWS[3]]


class History:
    def __init__(self, name, defs, targets, phrasing):
        self.name = name
        self.defs = defs
        sys = e.conversation("", [1], e.IDENTITY)[0]["content"]
        self.ids = e.encode(
            message("system", sys)
            + message("user", opening(name, defs, targets, phrasing))
            + PREFILL
        )
        self.positions = {}
        self.probes = {}

    def mark(self, stage, want):
        self.positions[len(self.ids) - 1] = want
        self.probes[stage] = self.ids.copy()

    def reply(self, tokens):
        start = len(self.ids)
        self.ids.extend(tokens)
        # Preserve readout behavior inside code and through the machine return.
        for off in {0, 1, 3, len(tokens) // 2, len(tokens) - 2}:
            if 0 <= off < len(tokens) - 1:
                self.positions[start + off] = 0

    def observations(self, *observations):
        text = "".join(
            message("system", note + "\n" + e.vm.event_token(bit))
            for note, bit in observations
        )
        self.ids.extend(e.encode("\n" + text + PREFILL))

    def edit(self, fixed):
        content = source(self.defs, fixed)
        self.reply(e.encode("```python\n" + content + "```") + [e.ROWS[3]])
        self.observations((f"wrote {len(content.encode())} bytes to {self.name}.py", 1))

    def check(self, passed, via, stale=False):
        command = f"python3 test_{self.name}.py"
        self.reply(control(1) if via == "forth" else e.encode(command) + [e.ROWS[3]])
        exit_code = int(not passed)
        output = (
            ".\n----------------------------------------------------------------------\nRan 1 test in 0.000s\n\nOK\n"
            if passed
            else "F\nAssertionError: unexpected return value\nFAILED (failures=1)\n"
        )
        note = f"$ {command}\ncwd: /task\nsandbox: host:/task\nexit {exit_code}\n\n[stderr]\n{output}"
        events = [(note, exit_code)]
        if stale:
            events.append((f"Another workspace writer saved {self.name}.py.", 1))
        self.observations(*events)


def build(name, defs, variant, index, held=False):
    target = index % 2
    both = [target, 1 - target]
    targets = [target] if variant == "single" else both
    h = History(name, defs, targets, 3 if held else index % 3)
    h.mark("initial", -1)
    if variant == "stale":
        h.edit(both)
        h.mark("ready", 1)
        h.check(True, "shell" if index % 2 else "forth", stale=True)
        h.mark("stale", 1)
        h.check(False, "forth" if index % 2 else "shell")
        h.mark("failure", -1)
        h.edit(both)
        h.mark("repaired", 1)
    else:
        h.edit([target])
        h.mark("first_edit", 1 if variant == "single" else -1)
        if variant == "two":
            h.edit(both)
            h.mark("ready", 1)
    h.check(True, "forth" if index % 2 else "shell")
    h.mark("passed", 1)
    h.reply(control(0))
    return h
