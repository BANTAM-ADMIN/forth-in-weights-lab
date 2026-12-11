# Results: an agent whose loop runs inside the model

2026-11-16. Code: `fiw/agent35.py`. Tests: `tests/test_agent35.py` (run alone, GPU).
To try it: `./chat.sh`. No design note was written first.

## In one paragraph

The control loop of a coding agent runs on the hexaforth machine inside a stock
Qwen3.5 model. The loop is mini-swe-agent's (MIT), written as six short Forth words.
They are typed at hexaforth's kernel, which compiles them, in the model. The loop
then drives Qwen3.5-4B: it decides when to ask the model, when to run the command,
when a reply was in the wrong form, and when to stop. On three small coding tasks it
finished all three and each passed a check the agent never saw.

## What runs where

| | |
|---|---|
| On the machine in the weights | The loop: counting model calls against the limit, asking, deciding to run a command, counting replies in the wrong form and giving up at three, stopping |
| On the host | The text: holding the conversation, showing it to Qwen3.5-4B, finding the command in the reply, running it in a scratch directory in the container |
| Between them | The kernel's console. The loop prints one character to ask (`?`, `!`, `E`) and reads one key for the answer |

Two models are in one process: the machine (2.5 billion parameters, 20 layers,
bfloat16, no weight trained) and Qwen3.5-4B (its own weights, unchanged).

## Numbers

| | |
|---|---|
| Kernel boot in the model | 15,236 tokens, 2.5 s |
| Kernel compiling the loop typed at it | 1,001,781 tokens, about 90 s |
| The loop, a task of five model calls | 30,579 tokens, 2.9 s |
| Machine tokens checked in the three-task run | 1,108,754, none wrong |

| Task | Model calls | Ended | Hidden check |
|---|---|---|---|
| a sum that leaves out the first price | 5 | done | passed |
| add a `slugify` function | 5 | done | passed |
| a threshold of 5 that should be 10 | 5 | done | passed |

One run, greedy. The tasks are one-line fixes in one-file programs, written by me.

With the model's replies scripted, every way the loop can end was checked: done; the
limit of model calls; three replies in the wrong form in a row; a good reply starting
that count again; a limit of nothing.

## How the machine is run

The reference machine proposes the next stretch of trace. The model is given it, and
every token is checked to be the one the model itself says next. So the trace is
exactly what the model would write alone, but checked a thousand tokens at a time.
That is about 10,000 tokens a second; plain `generate` was 65. A token that is not
the model's own stops the run. None did.

What the host types (the task line, each one-key answer) is written to the
keyboard's cells as a record given to the model, as the boot record is.

## What this does and does not show

**Shows:** a program that manages a language model can be written in Forth, compiled
by a Forth kernel running in a model's layers, and run there, exactly, at bfloat16.

**Does not show:**

- **Much of the agent inside.** The loop is small. The conversation, the parsing of
  replies and the shell are on the host.
- **One model.** The machine and Qwen3.5-4B are two sets of weights.
- **The join of `results-use.md`.** The loop reaches Qwen through the host and text,
  not through hidden states.
- **The model driving alone.** The reference machine runs ahead and the model
  checks it. Run truly alone, this model wrote the kernel's boot correctly
  (`results-forth35.md`), slowly.
- **Hard tasks.**
