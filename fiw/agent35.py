"""An agent whose loop runs on the Forth machine inside a Qwen3.5 model.

    LM=<Qwen3.5-4B snapshot> MEM=28g ./run.sh --gpu python -m fiw.agent35 --task all
    LM=<Qwen3.5-4B snapshot> MEM=28g ./run.sh --gpu python -m fiw.agent35 --chat

The loop is mini-swe-agent's (github.com/SWE-agent/mini-swe-agent, MIT), written as a
Forth word and typed at hexaforth's kernel, which compiles it.  Kernel and word run in
the stock Qwen3.5 model of fiw/forth35.py.

What runs where:

  - **On the machine in the weights:** the loop.  Counting model calls against the
    limit, asking the model, deciding whether to run a command, counting replies in the
    wrong form and giving up at three, deciding when to stop.
  - **On the host:** the text.  It holds the conversation, shows it to Qwen3.5-4B, finds
    the command in the reply, and runs it in a scratch directory in this container.
  - **Between them:** the kernel's own console.  The word prints one character to ask
    (``?`` ask the model, ``!`` run the command, ``E`` say the form was wrong) and reads
    one key for the answer.  At the end it prints ``D`` done, ``L`` limit, ``F`` form.

How the machine is run: the reference machine proposes the next stretch of trace, the
model is given it, and every token is checked to be the one the model itself says next.
So the trace is exactly what the model would write alone, token by token, but checked a
thousand tokens at a time.  A token that is not the model's own stops the run.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time

import torch

from fiw import forth35, spec
from fiw.ref import Machine

WORD = (b"variable calls variable errs\n"                   # the kernel takes lines of up to about 128 characters
        b": say emit cr ;\n"
        b": answer key 48 - ;\n"
        b": spent calls @ over < 0= ;\n"
        b": ask 1 calls +! 63 say answer ;\n"
        b": bad 1 errs +! errs @ 3 = ;\n"
        b": agent 0 calls ! 0 errs ! begin spent if drop 76 say exit then ask\n"
        b" dup 2 = if 2drop 68 say exit then\n"
        b" 1 = if 0 errs ! 33 say answer drop else bad if drop 70 say exit then 69 say answer drop then again ;\n")
DONE = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
SYSTEM = f"""You are a helpful assistant that works on a computer through a bash shell.

Every reply must have exactly ONE bash code block holding ONE command. Before it, say in a sentence what you are doing.
The command may use && or a heredoc. Each command runs in a new shell in the working directory. There are no interactive editors.

When the task is finished, reply with exactly this:

```bash
echo {DONE}
```"""
WRONG_FORM = "Your reply must have exactly one ```bash code block holding one command. Reply again in that form."
TASKS = {
    "sum": ({"inventory.py": "def total(prices):\n    s = 0\n    for p in prices[1:]:\n        s += p\n    return s\n"},
            "total() in inventory.py gives the wrong sum: it leaves out the first price. Fix it.",
            "from inventory import total; assert total([1, 2, 3]) == 6 and total([5]) == 5"),
    "slug": ({"text.py": "def shout(text):\n    return text.upper()\n"},
             "Add a function slugify(text) to text.py. It lowercases the text and turns each space into a hyphen.",
             "from text import slugify, shout; assert slugify('Hello Big World') == 'hello-big-world' and shout('a') == 'A'"),
    "stock": ({"stock.py": "def low_stock(items):\n    return [name for name, units in items.items() if units < 5]\n"},
              "low_stock() in stock.py should give the names with fewer than 10 units. It uses 5.",
              "from stock import low_stock; assert low_stock({'a': 7, 'b': 12, 'c': 9}) == ['a', 'c']"),
}


class Chip:
    """The stock model of the machine, run ahead of by the reference machine and checked token by token."""

    def __init__(self, model, keys: bytes = b"\n", cells: list[int] | None = None):
        """With `cells`, the machine starts as it was left (waiting for a key): its boot record is those cells.
        With no model, only the reference machine runs: for working on the Forth, with nothing shown."""
        self.model, self.device = model, next(model.parameters()).device if model is not None else None
        self.m = Machine(forth35.kernel_image() if cells is None else [0], keys if cells is None else b"")
        if cells is not None:
            from fiw.ref import snapshot_tokens
            self.m.cells = list(cells)
            self.m.tokens = snapshot_tokens(self.m.cells)
            self.m.halted = self.m.ended = True
        self.cache, self.next, self.fed, self.checked, self.seconds, self.printed = None, None, 0, 0, 0.0, 0
        self.feed(self.m.tokens, check=False)                   # the boot record is given, not said

    def feed(self, tokens: list[int], check: bool, piece: int = 1024) -> None:
        if self.model is None:
            self.checked += len(tokens) if check else 0
            return
        start = time.time()
        for lo in range(0, len(tokens), piece):
            part = tokens[lo:lo + piece]
            with torch.no_grad():
                out = self.model.model(input_ids=torch.tensor([part], device=self.device), past_key_values=self.cache, use_cache=True)
                said = self.model.lm_head(out.last_hidden_state[0]).argmax(-1).tolist()
            if check:                                           # each token given must be the one the model said
                wrong = [k for k, (a, b) in enumerate(zip([self.next] + said[:-1], part)) if a != b]
                assert not wrong, f"token {self.fed + wrong[0]}: the model said something else"
                self.checked += len(part)
            self.cache, self.next, self.fed = out.past_key_values, said[-1], self.fed + len(part)
            for layer in self.cache.layers:                     # the last layer is all zeros; it need not remember
                if hasattr(layer, "keys") and layer.keys is not None and layer.keys.shape[2] > 4:
                    layer.keys, layer.values = layer.keys[:, :, -4:], layer.values[:, :, -4:]
        self.seconds += time.time() - start

    def run(self, limit: int = 3_000_000) -> str:
        """Run until the machine wants a key.  Returns what it printed."""
        m, at = self.m, len(self.m.tokens)
        for _ in range(limit):
            if m.halted:
                break
            m.step()
        assert m.halted and m.ended, "the machine stopped for something other than a key"
        self.feed(m.tokens[at:], check=True)
        out, self.printed = bytes(m.out[self.printed:]).decode("latin-1"), len(m.out)
        return out

    def type(self, text: bytes) -> None:
        """The host types: the keyboard's cells are written, as a record given to the model."""
        m = self.m
        assert m.halted and 0 < len(text) < spec.TAPE_CELLS and 0 not in text
        writes = [(spec.TAPE + k, ch) for k, ch in enumerate(text)] + [(spec.TAPE + len(text), 0), (spec.INP, 0)]
        record = [t for a, v in writes for t in (spec.addr_token(a), spec.val_token(v))] + [spec.STEP]
        for a, v in writes:
            m.cells[a] = v
        m.halted = m.ended = False
        m.tokens += record
        self.feed(record, check=False)


class Qwen:
    def __init__(self, path: str = "/lm-snapshot", edit: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
        self.seconds = 0.0
        if edit:                                                # a low-rank change to the weights, folded in: W += B A
            from safetensors.torch import load_file
            parts, n = load_file(edit), 0
            for key, down in parts.items():
                if not key.endswith("lora_A.weight"):
                    continue
                up = parts[key.replace("lora_A", "lora_B")]
                module = self.model.model
                for name in key.split("layers.", 1)[1].split(".lora_A")[0].split("."):
                    module = module.layers[int(name)] if name.isdigit() else getattr(module, name)
                with torch.no_grad():
                    module.weight += (up.float().cuda() @ down.float().cuda()).to(module.weight.dtype)
                n += 1
            print(f"Qwen's weights changed in {n} places from {edit}", flush=True)
        self.stops = [t for t in (self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")) if isinstance(t, int) and t >= 0]

    def reply(self, messages: list[dict], limit: int | None = None) -> str:
        limit = limit or getattr(self, "limit", 400)
        start = time.time()
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = self.tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            extra = {}
            if getattr(self, "enough", None):                   # stop as soon as the reply holds what is wanted
                from transformers import StoppingCriteria, StoppingCriteriaList
                first, enough, tok = ids["input_ids"].shape[1], self.enough, self.tok

                class Enough(StoppingCriteria):
                    def __call__(self, input_ids, scores, **kw):
                        return bool(enough(tok.decode(input_ids[0, first:], skip_special_tokens=True)))

                extra["stopping_criteria"] = StoppingCriteriaList([Enough()])
            out = self.model.generate(**ids, max_new_tokens=limit, do_sample=False, eos_token_id=self.stops, **extra)
        self.seconds += time.time() - start
        self.cut = out.shape[1] - ids["input_ids"].shape[1] >= limit and int(out[0, -1]) not in self.stops   # ran out of room
        return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def command_in(reply: str) -> str | None:
    blocks = re.findall(r"```bash\s*\n(.*?)\n?```", reply, re.DOTALL)
    return blocks[0].strip() if len(blocks) == 1 and blocks[0].strip() else None


def shell(command: str, where: str) -> str:
    try:
        r = subprocess.run(command, shell=True, cwd=where, capture_output=True, text=True, timeout=30,
                           env={"PATH": os.environ["PATH"], "HOME": where, "PYTHONDONTWRITEBYTECODE": "1"})
        out, code = (r.stdout + r.stderr), r.returncode
    except subprocess.TimeoutExpired:
        out, code = "The command took more than 30 seconds and was stopped.", -1
    if len(out) > 3000:
        out = out[:1500] + "\n...\n" + out[-1500:]
    return f"<returncode>{code}</returncode>\n<output>\n{out}</output>"


def work(chip: Chip, qwen: Qwen, messages: list[dict], where: str, limit: int = 8, show=print) -> dict:
    """One task: type `limit agent` at the kernel and serve what its loop asks for until it is done."""
    before, t0 = (chip.checked, chip.seconds), time.time()
    chip.type(f"{limit} agent\n".encode())
    pending, calls, ended = None, 0, None
    while ended is None:
        words = chip.run().split()                              # the kernel echoes what was typed, and ends with ok
        asked = (words[-2] if words[-1] == "ok" and len(words) > 1 else words[-1]) if words else ""
        if asked == "?":
            calls += 1
            reply = qwen.reply(messages)
            messages.append({"role": "assistant", "content": reply})
            pending = command_in(reply)
            show(f"\n[qwen, call {calls}] {reply}")
            answer = "0" if pending is None else "2" if pending == f"echo {DONE}" else "1"
            show(f"[host -> machine] {'no single command' if answer == '0' else 'it is finished' if answer == '2' else 'a command'}")
            chip.type(answer.encode())
        elif asked == "!":
            seen = shell(pending, where)
            messages.append({"role": "user", "content": seen})
            show(f"[machine] run it\n[host] $ {pending}\n{seen}")
            chip.type(b"1")
        elif asked == "E":
            messages.append({"role": "user", "content": WRONG_FORM})
            show("[machine] wrong form: say so")
            chip.type(b"1")
        else:
            ended = {"D": "done", "L": "limit of model calls", "F": "three replies in the wrong form"}.get(asked, f"? {asked!r}")
    show(f"\n[machine] stopped: {ended}.  Its loop took {chip.checked - before[0]:,} tokens in {chip.seconds - before[1]:.1f}s, "
         f"every one the model's own; the whole task {time.time() - t0:.0f}s")
    return {"ended": ended, "model_calls": calls, "machine_tokens": chip.checked - before[0]}


def start(show=print) -> tuple[Chip, Qwen]:
    import transformers
    transformers.logging.set_verbosity_error()                  # the slow-kernel notices, said once in the docs
    t = time.time()
    model = forth35.as_model(forth35.build()).cuda()
    show(f"the machine: {type(model).__name__}, {model.config.num_hidden_layers} layers, "
         f"{sum(p.numel() for p in model.parameters()):,} parameters, {next(model.parameters()).dtype}; built in {time.time() - t:.0f}s")
    chip = Chip(model)
    out = chip.run()
    show(f"the kernel booted in it: {chip.checked:,} tokens, {chip.seconds:.1f}s; it printed {out!r}")
    at = chip.checked
    chip.type(WORD)
    out = chip.run()
    assert "error" not in out and out.rstrip().endswith("ok"), out
    show(f"the agent's loop typed at the kernel and compiled by it: {chip.checked - at:,} tokens, all the model's own")
    t = time.time()
    qwen = Qwen()
    show(f"Qwen3.5-4B loaded in {time.time() - t:.0f}s")
    return chip, qwen


def scratch(files: dict[str, str], name: str) -> str:
    where = f"/tmp/agent35/{name}"
    shutil.rmtree(where, ignore_errors=True)
    os.makedirs(where)
    for path, text in files.items():
        with open(os.path.join(where, path), "w") as f:
            f.write(text)
    return where


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", help="one of: " + ", ".join(TASKS) + ", all")
    ap.add_argument("--chat", action="store_true", help="type tasks yourself")
    ap.add_argument("--limit", type=int, default=8, help="model calls a task")
    args = ap.parse_args()
    chip, qwen = start()
    if args.chat:
        where = scratch({}, "chat")
        messages = [{"role": "system", "content": SYSTEM}]
        print(f"\nReady.  Type a task and press enter; type quit to end.  Commands run in {where}, in this container.\n"
              "To type Forth at the kernel inside the model, start the line with forth:   (cells are 16 bits)")
        while True:
            print("\nyou> ", end="", flush=True)
            line = sys.stdin.readline()
            if not line or line.strip() == "quit":              # the end of what is typed, or quit
                break
            line = line.strip()
            if not line:
                continue
            if line.lower().startswith("forth:"):               # straight to the kernel in the model, no language model
                text = line[6:].strip()
                if not 0 < len(text) <= 120:
                    print("[host] the kernel takes a line of 1 to 120 characters")
                    continue
                at, t0 = chip.checked, chip.seconds
                chip.type(text.encode("latin-1", "replace") + b"\n")
                print(f"[kernel in the model] {chip.run().strip()}")
                print(f"[machine] {chip.checked - at:,} tokens in {chip.seconds - t0:.1f}s, every one the model's own")
                continue
            messages.append({"role": "user", "content": f"Task: {line}"})
            work(chip, qwen, messages, where, args.limit)
    else:
        results = {}
        for name in (TASKS if args.task == "all" else [args.task]):
            files, task, check = TASKS[name]
            where = scratch(files, name)
            print(f"\n===== {name}: {task}")
            messages = [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": f"Task: {task}\n\nWork in the current directory. Start by looking at the files."}]
            r = work(chip, qwen, messages, where, args.limit)
            hidden = subprocess.run([sys.executable, "-c", check], cwd=where, capture_output=True, text=True)
            r["solved"] = hidden.returncode == 0
            print(f"[check the agent never sees] {'passed' if r['solved'] else 'failed: ' + hidden.stderr.strip()[-200:]}")
            results[name] = r
        print("\n", results, f"\nmachine tokens checked in all: {chip.checked:,}, none wrong; machine {chip.seconds:.0f}s, Qwen {qwen.seconds:.0f}s")
