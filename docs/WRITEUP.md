# Forth in weights: what was done, in depth

Written 2026-11-16, at the end of the second day, and brought up to date that
evening (the small Bantam's later rules, `calc`, the weight edit, the rules checked).
Sections 1–11 describe the original container runs on one RTX 4090. The November 30
closeout covers the later CPU runs on stock llama.cpp. [Read the internal harness closeout](#12-the-internal-harness-on-stock-llamacpp).

Contents:

1. The short version
2. Where it started
3. The machine as weights, first build
4. The organ: arithmetic a model can learn to use
5. The organ beside a real language model
6. The machine again, in Qwen3.5's own layers
7. An agent whose loop runs inside the model
8. What this shows and does not show
9. What went wrong along the way
10. What is not finished
11. How to run it, and where things are
12. [The internal harness on stock llama.cpp](#12-the-internal-harness-on-stock-llamacpp)

---

## 1. The short version

Hexaforth is a small Forth computer. This project put it inside transformer weights
and then asked what a language model can do with a computer inside it.

Six things now exist, each checked against hexaforth's own code:

- **The machine as weights.** Every weight computed, none trained. The transformer
  writes the machine's execution trace token by token, exactly. Hexaforth's real
  kernel boots in it and compiles Forth typed at it.
- **A piece of the machine that learned models can use.** The arithmetic was cut out
  as a small frozen block. Small models learned, from final answers alone, to send
  numbers through it and to chain it up to three operations deep.
- **A real language model steering that block.** Qwen3-0.6B reads a question in
  English, with the digits hidden from it, and chooses what the block computes. On
  wording it never saw it was right 99.2%, 100% and 100% of the time over three
  training runs. The result can be written back into the middle of the model, whose
  own layers then say it and work simple things out from it.
- **The whole machine at ordinary precision.** Rebuilt in the layer types of
  Qwen3.5, it runs as a stock `Qwen3_5ForCausalLM` in bfloat16. The first build
  needed 53 bits of exact arithmetic. This one needs 8. The unmodified kernel boots
  on it and compiles new words: 155,189 tokens, none wrong.
- **An agent whose control loop runs on that machine.** The loop of a coding agent,
  written in Forth, typed at the kernel and compiled by it inside the model, drives
  Qwen3.5-4B through small coding tasks. You can talk to it with `./chat.sh`. A
  second, larger one carries the rules of a real harness as 33 Forth words
  (`./bantam.sh`). Those rules were checked in every state they can reach, and the
  language model can send arithmetic to the computer that is running them.

- **The join.** One Qwen3.5-4B, reading a question with its digits visible, chooses
  from hidden states at layer 16 what the Forth machine computes, and the result is
  written back into its hidden state. No text passes between them. A gate decides
  whether there is anything the machine can compute; when there is not, the model
  answers exactly as it did before. In a last check whose pass marks were committed
  before it ran, a fresh start was right on 99.5% of 1,000 questions worded by a
  different model, against 13% untouched, and its gate stayed shut on all 800
  questions people wrote and all 230 sums the machine cannot do. It took five
  rounds; the fourth changed the design and the fifth fixed the gate.

**What it is for, said plainly.** Today it does nothing that ordinary code beside a
model could not do faster. Its worth is as a result: a real computer, exact, in
standard model weights; a model whose inner workings are known unit by unit, which
is rare and is what tools for looking inside models need to be tested against; and
a base for the one experiment that would make it more than that, the join below.

What has not been done: the two sets of weights are still two. The join passes
vectors and cell values between them; nothing is merged. And the agents still reach
the language model through text.

---

## 2. Where it started

**Hexaforth** (github.com/wbrown/hexaforth) is a Forth machine in the style of the
J1: 16-bit instructions, two stacks, and a kernel written in Forth that compiles
new words into its own memory. Natively its cells are 64 bits wide. Its repository
makes the cell width a build option, and everything here uses its own 16-bit build,
unmodified. That choice is deliberate:

- at 16 bits a word that reads one cell has 65,536 possible inputs, so what it does
  can be proved by trying all of them;
- a 16-bit multiply fits exactly in ordinary floating point.

Nothing here has been shown for 32-bit or 64-bit cells.

**The idea** came from Qwenputer, a project that compiles a computer into a
transformer's weights. The first request was an assessment of hexaforth
(`assessment/ASSESSMENT.md`, parts still pending). The second was to compile
hexaforth's machine into weights the same way.

**The rule of the project** was set early: nothing is compiled or run on the host.
Everything goes through a container with no network, a read-only root and no
privileges. The GPU was added to it later, and two things were added to its image
with the network on at build time only: PyTorch and the `transformers` library.

---

## 3. The machine as weights, first build

Full numbers: `results.md`, `results-kernel.md`, `results-gate.md`, `THOUGHTS.md`.

### How it works

All of the machine's state is one flat array of cells: memory, both stacks, the
program counter, the stack depths, a character port and a keyboard tape. One
instruction is one **record** in a token stream:

    ADDR a   VAL v   ADDR a   VAL v   ...   STEP

Each pair says "cell a now holds v". The record ends in `STEP`. A run starts with a
**boot record** that writes the program and the starting state the same way.

A transformer whose weights are computed by a compiler predicts each next token. To
predict, it has to know what cells hold, which means finding the latest write to an
address somewhere earlier in the stream. In this first build that is done by
attention heads that each look at exactly one earlier position.

### What was shown

| Step | Result |
|---|---|
| Reference model against hexaforth's own `vm.c` | 20,658 machine states, 0 mismatches |
| Circuit against the reference | 1,237,335 token predictions over all 6,144 in-scope ALU encodings and 112 other cases, 0 wrong |
| Compiled weights run as an ordinary transformer | 3,936 positions over 20 programs, 0 wrong |
| Six whole programs (a loop, a sum with variables, recursion 20 deep, a one-instruction word, "hello", a far call) | `vm.c`, reference and circuit all agree |

**The real kernel.** Hexaforth's unmodified 16-bit kernel boots in the circuit. Typed
at it:

    : sq dup * ;
    : cube dup sq * ;
    3 cube .

It printed `27`. `cube` is a word built on a word the machine had compiled a moment
before. 92,140 predictions compared, none wrong.

**The gate.** A word the kernel compiled is taken back out of memory and admitted to
a dictionary only on proof that it does what it is meant to, by running every input.
Five words were proved that way (`sq`, `cube`, and others), and two were refused for
stated reasons (one calls another word, one branches). The shorter instruction
sequences that hexaforth's own superoptimizer had found and tested on a million
states at 64 bits were proved at 16.

**A language model in the loop.** A 27B model asked to write Forth for twelve small
tasks got 1 of 12 through the machine. Asked to write a small Python that a compiler
turns into Forth, the same model got 12 of 12, against 11 of 12 answering from its
head. The machine was never at fault: 6.9 million token predictions were checked in
those runs with none wrong. The lesson was about layers of work: the model writes a
language it knows, the compiler does the stack bookkeeping, the kernel compiles, the
machine executes.

**The weights running free.** Given only the boot record and then left alone, each
token it wrote fed back as its next input, the compiled weights produced all 15,236
tokens of the kernel's boot correctly.

### The precision problem

This build only works in 64-bit floating point. Measured:

| Arithmetic | Tokens right, of 210 |
|---|---|
| 64-bit | 210 |
| 32-bit | 5 (wrong from the first token) |
| 16-bit | 2 |

The cause is one design choice. To find "the latest write to this address", each
position carries one number that packs the address match above the position. With
67,000 addresses and 262,000 positions that number needs about 53 bits. It is not a
property of hexaforth. Section 6 is where this was solved.

---

## 4. The organ: arithmetic a model can learn to use

Full numbers: `results-reflex.md`. Designs written before each test:
`design-reflex.md`, `design-compose.md`.

### The idea

A compiled machine and a learned model were two separate things. The next question
was whether learned layers could use exact computation that sits frozen inside the
same network, with no tokens in between. The user called this a reflex: the model
does not write a program, it routes numbers through something that already knows
how.

### The parts (no learning)

- **The organ.** The machine's arithmetic and nothing else: add, and, or, xor,
  multiply, equal, signed less-than, unsigned less-than. 71 gated units in 2 layers.
  It takes two operands, each as a value and its 16 bits, and gives eight results.
  Exact on 200,100 pairs including edge values, and equal to the reference machine
  instruction by instruction.
- **The adapter.** A result comes out as a value. To be the next operation's input
  it needs its bits again. The adapter does that: 298 units in 4 layers, exact on
  all 65,536 values. Organ, adapter, organ is exact for all 64 pairs of operations.
- **Precision.** Organ and adapter are exact in float64 and float32, and wrong in
  float16.

### One operation

A small transformer reads a question such as `Q 37 * 144 =`. At the `=` it chooses
which token is each operand and which of the eight results to read. Everything else
is frozen. It is trained on final answers only.

| Model | Training | Multiply | Other operations |
|---|---|---|---|
| Plain, 800,016 parameters | 325 s | 25.8% | 100% |
| Plain, 4,752,400 parameters | 997 s | 29.9% | 100% |
| With the organ, 115,400 learned parameters, 8 runs | 15–18 s | 99.9–100% | 99.2–100% |

Two findings came with it:

- **Passing the error back through the arithmetic was unreliable.** The method that
  works tries every choice on the exact organ and raises the chance of the choices
  that give the right answer. The organ only has to be exact, not smooth.
- **A model that can see the numbers cheats.** It worked out less-than itself in its
  own weights and used the organ's *equal* just to say yes or no. A right answer is
  not evidence the organ did the work. The route taken is.

### Two operations in a row

`Q ( 37 * 144 ) + 9 =`, in both bracketings, with all eight operations in each
place: 128 kinds of question, 16 never trained on. The model makes six choices at
once. The first result goes through the adapter into the second operation. Nothing
is written out between them.

- As designed, the model stalled at 92.3%. Every failure was a question whose outer
  operation is a yes/no: with one set of numbers, many wrong routes are right by
  luck. The fix was to ask each question with four sets of numbers and count a route
  only if it is right on all of them. That is a deviation from the design, recorded
  as one.
- With that: 99.995–100% on trained kinds over 5 runs, the second step using the
  first result 100% of the time, and 87–100% on the 16 kinds never trained on.
- A plain model: 82.0% overall, 34.5% on questions with a multiply.

### Three operations in a row

Four numbers, three operations, all five bracketings: 2,560 kinds, 256 never trained
on. Trying every route is about 130 million a question, so routes are found by
search, as a superoptimizer does it: run each candidate program on eight sets of
numbers and keep those right on all eight.

- **The search, fixed.** Timing a training step showed 87 ms of search and 134 ms
  pushing gradients through about 2 million kept programs. Programs that give the
  same results on all eight sets are now merged and their chances added. A test
  confirms the loss and gradients are identical to trying everything. 21% of the
  programs are run and a step went from 234 ms to 52 ms.
- **The last 1% was a trap.** With the faster search the score was still 98.9%.
  Every error was in one family, `a < (three numbers)`, where the model had settled
  early on a route that works only by luck. This kind of training strengthens a
  route in proportion to the chance the model already gives it, so a right route
  with almost no chance never grows. A known remedy (Guu et al. 2017) weights all
  working routes more evenly for the first half of training.
- **Result:** 99.85% on trained kinds, 99.9% on kinds never trained on, in 140 s.
  One run.

---

## 5. The organ beside a real language model

Full numbers: `results-lm.md`, `results-use.md`. Designs: `design-lm.md`,
`design-use.md`.

### The setup

- **The language model:** Qwen3-0.6B, 596 million parameters. It reads a question in
  English with up to two numbers that do not matter: "Ticket 513 is closed. What is
  40112 times 37?"
- **Reading the numbers:** fixed code. Qwen's tokenizer gives one token per digit,
  and the code turns each run of digit tokens into a value.
- **The learned part:** a small head on the model's hidden states at four depths. It
  points at two numbers and picks a result. It never computes.
- **The arithmetic:** adapter and organ, in float32, beside the model in float16.

### What it took to get it right

Same held-out phrasings throughout, 10,000 fresh questions each:

| | Trained phrasings | Phrasings never seen | Right answers by the spelled-out route |
|---|---|---|---|
| Frozen model, 5–6 phrasings an operation | 99.93% | 83.3% | 88.5% |
| Frozen, 12–15 phrasings | 99.87% | 89.5% | 87.5% |
| Model's layers learning, sees digits | 99.90% | 92.8% | 67.7% |
| Frozen, digits hidden | 100% | 80.3% | 100% |
| **Layers learning, digits hidden** | **100%** | **99.19%** | **100%** |
| The same, second and third runs | 100%, 100% | 100%, 100% | 100%, 100% |

Three things in that table matter:

- **It learned words before meanings.** With few phrasings and a frozen model, a new
  sentence around a familiar word worked, and a paraphrase with no familiar word did
  not ("Which bits differ between…" 2%).
- **It cheated, and cheated more when it could learn more.** With digits visible it
  answered "is equal" by working out yes or no itself. Once its layers could learn,
  it did the same for the comparisons.
- **Hiding the digits ends the cheating by construction.** The model sees `#` for
  every number. A test confirms its hidden states are then identical whatever the
  numbers are. Every right answer came from the organ.

"Layers learning" means a low-rank correction on all 28 layers, 1.1 million
parameters, with a 3.3 million parameter head. About four minutes of training.

**Mixed precision works.** The float32 organ was exact on every test question beside
the float16 model.

### Saying the answer, and two operations

- **Said answers.** A fixed circuit turns the value into decimal digits, and each
  digit is written into the model's last hidden state so that its own output layer
  produces the token. 5,000 questions in trained phrasings and 5,000 in held-out
  phrasings were all said exactly right. This write is engineered: the code is
  handed the token to write.
- **Two operations in English.** "Multiply 37 by 144, then add 9 to the result."
  Still blind, the model makes six choices and the organ runs both steps. 100% on
  3,000 wordings with 8 sets of numbers each, including 8 pairs of operations never
  trained on and a sentence frame never trained on. One run, a small grammar.

### The model using the result

The last test here asks whether the model's own layers can work with a computed
value, not just have it printed.

The value is written into the hidden state after layer 14 of 28, at one position,
through a learned map. The model sees `#` for every number, so the write is its only
source. Its later layers and its ordinary output layer then answer. Nothing is
forced.

| Asked | Right, trained / never-seen phrasings | Follows a swapped value | Right with nothing written |
|---|---|---|---|
| The result, in digits | 100% / 100% | 99.8% / 98.8% | 0% |
| Even or odd? | 100% / 100% | 100% | 58% |
| How many digits? | 100% / 100% | 100% | 10% |
| The last digit? | 100% / 100% | 100% | 15% |
| More than one hundred / thousand / ten thousand / thirty thousand? | 100% / 100% | 100% | 57% |

"Follows a swapped value" is the causal check: the value from a different question
is written in, and the answer matches that value. 2,000 questions each, one run.

This is the join the rest of the project has not yet used: learned layers choose an
exact computation from hidden states, and its result goes back into the middle of
the model with no token in between.

---

## 6. The machine again, in Qwen3.5's own layers

Full numbers: `results-forth35.md`. Code: `fiw/forth35.py`.

### What changed

The user pointed at **QwenFX** (github.com/divagr18/QwenFX, MIT), which runs a
RISC-V CPU, and on it a whole coding agent, in the layer types of Qwen3.5. Qwen3.5
differs from Qwen3 in one way that matters here: three layers in four are **Gated
DeltaNet** layers, whose heads keep a running state from token to token. A cell can
live in that state. Nothing has to look back over the trace, so the 53-bit number
is not needed.

QwenFX's compiler has exactly two building blocks: gated units, like the organ's,
and those state heads. It also has a checker that confirms every value a circuit
makes is one bfloat16 can hold. Hexaforth-16 was written again with it.

### How the new build works

The trace is the same as before, token for token.

- **A cell is a row.** Each head holds 128 rows. A row is a cell: 16 data bits beside
  a large constant that keeps the head's normalisation exact.
- **Writing.** Every `VAL` token writes one row. The key that picks the row is made
  from the `ADDR` token before it, as a one-hot pattern over the address's bits.
- **Reading.** A read asks with the bits of the address it wants. Only the row whose
  pattern matches every bit answers.
- **Memory is paged.** One head is one page of 128 cells. The 53 pages kept are the
  ones a kernel session reads, writes or runs, with room to grow. The data stack is
  kept twice, the second copy keyed one higher, so one question finds the top and the
  cell under it.
- **The latch.** At `STEP` the operands are read in order: the program counter and
  depths; then the instruction and the tops of both stacks; then one memory cell.
  They are written to one row, the latch. Every token of the record that follows is
  worked out from the latch and from which write was last named. This matters
  because a record's own writes change the cells while it is being written.
- **The arithmetic** is done four bits at a time so that no value exceeds what
  bfloat16 holds exactly: addition by digit sums and carries, comparison digit by
  digit, multiplication by digit products and columns.
- **The program is not in the weights.** It arrives as the boot record, as tokens.

### What was shown

| | The whole machine |
|---|---|
| Circuit | 19 layers, 124 state heads, 13,189 gated units |
| Stock model built from it | `Qwen3_5ForCausalLM`, 20 layers, hidden size 2,816, 2,501,103,840 parameters, bfloat16 |

| Run | Tokens compared | Wrong, circuit | Wrong, stock model |
|---|---|---|---|
| Six small programs | 7,822 | 0 | 0 |
| Kernel boot and one empty line (printed ` ok`) | 15,236 | 0 | 0 |
| Kernel compiling `sq` and `cube`, then `3 cube .` (printed `27`) | 155,189 | 0 | 0 |

- In the circuit, every value is checked to be exact in bfloat16.
- In the stock model on the GPU, with the true tokens fed in, the long session took
  17 seconds, about 9,000 tokens a second.
- Run alone, each token fed back in, the stock model wrote the kernel's whole boot
  (23,780 tokens) the same as the reference. That took 367 seconds, because plain
  `generate` with the container's slow fallback code for these layers manages about
  65 tokens a second.

So the same instruction set that needed 64-bit arithmetic in section 3 now runs in
a stock model at the precision models are normally run at.

### The routing test on Qwen3.5-4B

The frozen, digits-hidden test of section 5 was repeated on Qwen3.5-4B (4.2 billion
parameters): 100% on trained phrasings and 89.7% on never-seen ones, against 80.3%
for the smaller model. One run. Each distinct wording is run through the model once,
which a blind model allows: 1,548 wordings stand for 30,000 questions.

---

## 7. An agent whose loop runs inside the model

Full numbers: `results-agent35.md`. Code: `fiw/agent35.py`. To try it: `./chat.sh`.

### The loop

mini-swe-agent (github.com/SWE-agent/mini-swe-agent, MIT) is a coding agent whose
core is one loop: ask the model, find a shell command in the reply, run it, add the
output to the conversation, stop on a limit or a "done" signal. That loop was
written as six short Forth words:

    variable calls variable errs
    : say emit cr ;
    : answer key 48 - ;
    : spent calls @ over < 0= ;
    : ask 1 calls +! 63 say answer ;
    : bad 1 errs +! errs @ 3 = ;
    : agent 0 calls ! 0 errs ! begin spent if drop 76 say exit then ask
     dup 2 = if 2drop 68 say exit then
     1 = if 0 errs ! 33 say answer drop else bad if drop 70 say exit then 69 say answer drop then again ;

These are typed at the hexaforth kernel, which compiles them, inside the stock
Qwen3.5 model of section 6. Then `8 agent` is typed and the loop runs.

### What runs where

| | |
|---|---|
| On the machine in the weights | The loop: counting model calls against the limit, asking, deciding to run the command, counting replies in the wrong form and giving up at three, stopping |
| On the host | The text: holding the conversation, showing it to Qwen3.5-4B, finding the command in the reply, running it in a scratch directory in the container |
| Between them | The kernel's own console. The loop prints one character to ask (`?` ask the model, `!` run the command, `E` the form was wrong) and reads one key for the answer |

Two models are in one process: the machine (no weight trained) and Qwen3.5-4B (its
own weights, unchanged).

### How the machine is run fast enough

The reference machine proposes the next stretch of trace. The model is given it, and
every token is checked to be the one the model itself says next. If every token
matches, the stretch is exactly what the model would have written alone, by the same
argument that makes speculative decoding exact. A token that is not the model's own
stops the run. None did. This runs at about 10,000 tokens a second.

What the host types is written to the keyboard's cells as a record given to the
model, the way the boot record is.

### What happened

| | |
|---|---|
| Kernel boot in the model | 15,236 tokens, 2.5 s |
| Kernel compiling the loop | 1,001,781 tokens, about 90 s |
| The loop for a task of five model calls | about 30,000 tokens, 3 s |

| Task | Model calls | Ended | Check the agent never saw |
|---|---|---|---|
| a sum that leaves out the first price | 5 | done | passed |
| add a `slugify` function | 5 | done | passed |
| a threshold of 5 that should be 10 | 5 | done | passed |

1,108,754 machine tokens in that run, none wrong. One run, greedy.

With the model's replies scripted, every way the loop can end was tested: done; the
limit of model calls; three replies in the wrong form in a row; a good reply
starting that count again; a limit of nothing.

### A small Bantam

`results-bantam35.md`, `fiw/bantam35.py`, `./bantam.sh`. The same idea with a real
harness's rules. Bantam Factory is the user's own agent harness. A cut-down core of
it was written for Qwen3.5-4B: Bantam's typed actions, and Forth words for its
rules. There are 33 now:

| Rule | What the machine decides |
|---|---|
| Turns | A limit, then two closing turns in which only `done` or `respond` is taken |
| Form | A reply that is not one valid action is sent back; three in a row ends the task |
| Read before you change | An edit to a file that is there and has not been read is refused |
| The done guard | `done` is refused when nothing was changed and the task asked for work, when the last check failed, and once when code was changed and not run since. Each refusal has a budget, so a wrong one cannot trap the run |
| The same failure again | Three failing commands in a row bring a steer, and once more four later |
| Kept files | A file the task says must not be changed: an edit is refused, and a command that changes it has the change undone |
| Going in circles | The same action a third time in a row with no change between is refused |

The kernel compiled them in the model: 7,739,214 tokens, none wrong, done once and
kept. With scripted replies, 19 scenarios came out as expected. With the real model,
three coding tasks passed a hidden check and a question was answered; twice the
rules refused `done` until the change had been run. It is perhaps a twentieth of one
percent of Bantam.

The user ran it by hand, and those runs changed it. A whole file did not fit in a
reply, so every `write_file` was cut off (my limit). Told to pass a test "without
changing roman.py", the model changed it and was let through, which is why the
kept-file rule exists. And once the rules refused a reply that held two actions, the
second a `done` with a made-up answer, 5592 where the kernel then gave 5602. I first
took that refusal for a fault in my own code.

### The model using the computer inside it

Two actions were added. `forth` sends one line of Forth to a second kernel on the
machine in the weights. `calc` takes ordinary arithmetic, turns it into Forth with
fixed code, and runs that.

`calc` exists because the model's own Forth was the weak point. Asked how many
seconds are in 3 hours and 25 minutes, it wrote Forth that adds where it should
multiply, and the computer answered what it was given: 85. With `calc`, on eighteen
questions through the whole loop (one run): all 12 arithmetic questions in range
went to the computer and every answer read was right, 12,300 for the seconds
question among them; none of 5 other questions did. One answer was cut off before
its number and was not checked. A product out of the 16-bit range was refused
before it ran, because the kernel would have wrapped it silently.

This is the model using its computer **through text**: it writes an action, the host
passes it to the kernel, and the printed result comes back as a message.

### Changing the weights without training

`../heretic-lab`, kept apart because Heretic is AGPL. Heretic finds a direction in a
model's layers from two sets of prompts and edits the weights along it, with no
training. It was built to remove refusals. Here the two sets were arithmetic
questions as they are, and the same ones ending "use your forth computer".

The first thing it found was a fault of mine. With a prompt that only describes the
action, the untouched model sends arithmetic to the computer 82 times in 100. My
Bantam prompt had said "when asked", and was holding that down. The edit then took
it to 99 of 100 on held-out questions, with 0 of 100 on other questions. In the
agent it made no difference on twelve questions, because the corrected prompt had
already reached 7 of 7.

### The rules checked in every state

`fiw/bantam_check.py`. The rules were written a second time, in plain Python, from
their description. The compiled Forth was then run from every state the rules can
reach, with every action a model could send and every outcome an action could have,
and each letter it printed compared with the plain rules.

| Turn limit | States | Steps checked | Disagreements |
|---|---|---|---|
| 1 | 264 | 7,638 | 0 |
| 2 | 3,676 | 95,474 | 0 |
| 3 | 22,954 | 548,692 | 0 |

At each limit the states match one to one, nothing forbidden is ever allowed, and
saying `done` three times ends any task. A rule stated wrongly on purpose is caught.
It is exhaustive inside those bounds and is not a proof for every limit. It runs on
the reference machine; that the model does the same is the token-by-token check.

### By hand

The user's first runs were on the small agent: a self-description, fizzbuzz written
and run, and a multiplication, 857468 by 2397774, which Qwen got right by having the
shell do it. The machine in the weights ran the loop and the arithmetic went
outside, because the shell was the only tool that loop offers. The small agent is
kept as it was. The Bantam above is where the model was given the kernel.

### The join

`design-join.md`, `results-join.md`, `fiw/join.py`, `./join.sh`. Everything above
puts the computer beside the model, with text between. This is the test of whether
the model's own hidden state can direct the machine and take its result back.

One Qwen3.5-4B reads a question such as "What is 4321 times 17? Is the result even
or odd?". A small head reads its hidden states at layers 4 to 16 of 32 and picks two
of the numbers and one of eight operations. Fixed code reads the numbers off their
digit tokens and writes them into two memory cells of the machine, which is waiting
in three lines of Forth the kernel compiled. The result is written into Qwen's
hidden state after layer 16, and layers 17 to 32 say the answer. The criteria were
written first.

| | Needed | First attempt | Second | Third | Third, a second start |
|---|---|---|---|---|---|
| Right calculation chosen | 97% | 99.8% | 99.8% | 99.8% | 99.05% |
| Machine in the weights, every call | exact | exact | exact | exact | exact |
| Qwen's own output right | 95% | 93.0% | 99.7% | 99.65% | 99.1% |
| Follows a swapped value of any kind | 95% | 67.2% | 90.0% | 99.3% | 99.7% |
| Hard arithmetic, against untouched Qwen | +30 points | 44% / 3% | 100% / 3% | 99.5% / 3% | 100% / 3% |
| One live pass equals the batched path | 50 of 50 | yes | yes | yes | yes |

The first attempt could reason from the written value and not recite it (51%). The
second keeps the result written at each answer token, practises reciting more, and
sometimes trains on a deliberately different value. It still said "no" a third of
the time when a yes-or-no question was handed a number, where Forth's rule is that
anything but 0 is true. The third trains for that too. Each change was made after
seeing the results before it; the criteria were not changed.

The user suggested Bantam's way, pointing: the model says a mark where the result
goes and fixed code puts the exact value there. It passes all six from both starts
as well (99.6% and 99.05%), learns faster, and makes the recited number right by
construction.

Then two checks the criteria had not made. Every run had been scored on 18 phrasings
I wrote and tuned against. And nothing had measured what the corrections did to the
model's other answers: with them on, it gave the untouched model's reply to 3% of
ordinary questions.

So the design changed (the fourth round). The model's own stream is left alone below
layer 16. The choice is read from a second run of those layers beside it, which
carries the corrections, and which also decides whether there is anything to compute.
If not, nothing is written and nothing is corrected.

| The final design, two starts | Needed | Start 1 | Start 2 |
|---|---|---|---|
| My held-out wording, 2,000: output right | 95% | 99.6% | 99.05% |
| Wording the untouched model wrote, 1,000: right calculation chosen | 97% | 98.7% | 98.0% |
| The same: output right | 95% | 98.8% | 98.8% |
| The same: says a swapped value | 95% | 99.2% | 99.8% |
| The same: hard arithmetic, joined / untouched | +30 points | 99% / 3% | 98% / 3% |
| 474 ordinary askings: gate shut, reply identical to untouched | 95% | 474 | 474 |

A last check was then fixed in writing and committed before it was run: a third
start, trained once, measured once, on wording by a different model (Qwen3-4B) and on
questions people wrote. Development for it found one more fault first: asked in the
join's own form, the gate opened on arithmetic the machine cannot do (shut on 9% of
subtractions and divisions, 49% of people's word problems). The gate was trained
again with such questions.

| The last check, a third start | Needed | Result |
|---|---|---|
| Qwen3-4B's wording, 1,000: right calculation chosen | 97% | 99.5% |
| The same: output right | 95% | 99.5% (untouched: 13.4%) |
| The same: says a swapped value | 95% | 99.4% |
| My wording, 2,000, and Qwen3.5's, 1,000: output right | 95% | 99.55% and 98.9% |
| Gate shut on people's maths word problems, instructions, science questions | 95% | 800 of 800, each asked two ways |
| Gate shut on sums the machine does not do, by Qwen3-4B | 90% | 230 of 230, each asked two ways |
| Reply the same as untouched when shut | all checked | 674 of 674 |

Three limits to hold on to. It is two sets of weights with vectors between them, not
one model. The choice comes from a corrected copy of the model's first half, at the
cost of half a pass more. And it is 16-bit: asked 4321 times 17 it says 7921, the
machine's answer, where the untouched model says 73,457, which is right.

### After the join: more operations, and the merge

`results-calc.md`, `fiw/calc.py`, `./calc.sh`. The user asked why the join did only
eight operations. There was no reason but history: the machine's side is a table of
kernel words. It now has thirteen (subtract, divide, remainder, smaller and larger
added) and leaves its result in two cells, so answers are ordinary arithmetic: 4321
times 17 is 73,457. The number itself is pointed at, the user's suggestion. After a
second round, one start was right on 98.85% of 2,000 questions in my held-out wording
(untouched: 27%) and on 98.7% of 1,000 about the new operations in wording Phi-4-mini
wrote. One mark is still missed: on 53 short sums with small numbers that other
models had written, the gate stayed shut on nearly half and left them to the model.

`results-merge.md`, `fiw/merge35.py`. The user also asked why the two sets of weights
were not merged. QwenFX's method was sized for hexaforth and Qwen3.5-4B: 4,864 wide,
about 11 billion numbers, which does not fit a 24 GB card whole. Checked by parts:
the machine's layers are exact in the merged layout; Qwen's layers given nothing add
exactly nothing; and Qwen with the merged model's rescaled norms gives the same 24
tokens on 80% of askings, eight-bit gains being what they are. Working it through
showed that with text and machine tokens in separate sequences the merged model is
two blocks that never meet, and so computes what the two models already compute. The
merge that would add something puts the machine's steps in the same stream as the
text, and that was not built.

---

## 8. What this shows and does not show

**It shows:**

- A real machine, with its real kernel, can be compiled into transformer weights
  exactly, and can run at the precision models are normally run at.
- A learned model can be taught to use exact computation frozen inside it, from
  answers alone, and to chain it with no token written between steps.
- A pretrained language model can direct that computation from English, including
  wording it was not trained on, without doing the arithmetic itself, and can take
  the result back into its own layers.
- A pretrained model's hidden state, half way through its layers, can direct an
  exact machine built in the same kind of layers and take its result back, with no
  text between, and the result is what it then says.
- A program that manages a language model can be written in Forth, compiled by a
  Forth kernel running in a model's layers, and run there. Rules of that kind are
  small enough to check in every state they reach.
- Given an action for it and arithmetic in a notation it knows, a small model sends
  its sums to the computer and reports what comes back.

**It does not show:**

- **One model doing all of it.** The machine and the language model are separate
  sets of weights in every experiment. The join connects them by vectors, for one
  operation at a time. The agent's loop still talks to Qwen through text.
- **The model driving the machine alone at speed.** In the agent, the reference
  machine runs ahead and the model checks it. Alone, the model is correct but slow.
- **Hexaforth's own cell size.** Everything is at 16-bit cells.
- **Much about new wording.** With digits hidden, a model is right or wrong on a
  whole wording at once. The 10,000 held-out questions are 18 phrasings, written by
  the same hand as the training ones.
- **Reasoning with a computed result.** The model says the value and one-step
  properties of it.
- **Hard agent tasks, or a large agent inside.** The tasks are small. The larger
  loop is 33 words. The conversation and the shell are on the host.
- **Anything a plain harness could not do.** Rules in Python would be as checked,
  and faster. Being in the weights adds no safety.
- **Repeatability of most results.** Three runs for the best single-operation
  configuration and eight for the one-operation reflex test. One run for most of
  the rest.
- **Novelty of the training method.** Learning a short program from its answers by
  summing over the programs that work is an established idea, as is the remedy for
  its trap. What is particular here is what the program runs on.
- **Every instruction of the new build.** It is tested by whole programs and kernel
  sessions. The multiply ran 4 times in them and the depth ports not at all. The
  single-instruction cases that covered the first build were not run on it.

---

## 9. What went wrong along the way

Kept because it is part of the result, and in `ledger.md` as it happened.

- **The designed training method for the organ did not work.** Error passed back
  through the arithmetic was unreliable. The working method was found after.
- **One set of numbers per question was not enough,** and the design had said it
  would be.
- **Baselines with a foregone outcome wasted time.** The user said so. Later ones
  were skipped and said to be skipped.
- **A wrong diagnosis of where training time went.** I said one CPU core was busy
  making questions. Timing showed 3 ms a step there; the time was in the search.
- **Several runs died out of memory before memory was measured.** One cause was
  computing scores over the whole vocabulary that nothing used.
- **The first use-the-result run was fed the wrong text.** The router was given a
  question with an extra sentence it had never seen and chose wrongly 10% of the
  time. Found from the router's own score, fixed, rerun.
- **One criterion was missed and is reported as missed:** 98.8% where 99% was
  wanted, for digits under a swapped value on held-out phrasings.
- **The Qwen3.5 work had no design note,** and its tests were written after the
  code ran. The earlier tests were mostly written first.
- **The agent's first two runs were wrong on the host side.** The first read the
  kernel's echo and ended at once. The second let Qwen run past the end of its turn.
- **The chat launcher first hid its own output,** so it looked as if nothing
  happened.
- **A line of my own prompt held the model back** from its computer, and I looked
  for the cause in the model first.
- **I said a compile was running when it had died for memory,** and I took a correct
  refusal by the rules for a fault in my code.
- **I gave a growth rate from one data point** for the rules checker (14 times a
  turn). The next point was 6.
- **An earlier claim that outran the evidence.** I once said a free run had written
  20,000 tokens "correctly" when the count was of tokens written, not tokens right.

---

## 10. What is not finished

- **The join, past its first step.** Done for one operation on 16-bit numbers, with
  a gate that refuses ordinary questions and arithmetic the machine cannot do. Not
  done: more than one operation; in-scope questions as people word them, word
  problems among them; the choice read from the speaking stream itself; the agent's
  rules reached this way instead of through text.
- **Numbers past 16 bits** in `calc`. The kernel has double-width arithmetic; words
  to use and print it are not written.
- **The kept-file rule on the real model.** It has fired only on scripted replies.
- **One merged model.** QwenFX's sister project ships such a merge. It was not
  attempted here.
- **Speed alone.** The container lacks the fast code for Qwen3.5's layers, and there
  is no custom executor.
- **Four or more chained operations,** which need the search to work backward from
  the answer too.
- **Wider cells.** A 32-bit design exists on paper only.
- **A larger, independent test of new wording.**
- **The proof gate on the new machine.** It was built for the first build. The
  rules checker stops at a turn limit of 3.
- **The assessment of hexaforth** that the project began with has pending sections.
- **The first build's tests** (kernel, circuit, free run, compiler) were not rerun
  after the second day's changes. They do not import the files that changed.

---

## 11. How to run it, and where things are

Everything goes through the container:

    ./run.sh --build                                             # once
    ./run.sh python -m pytest -s                                 # the first build's tests
    ./run.sh --gpu python -m fiw.lm --seed 1 --wide --blind --rank 8
    MEM=24g ./run.sh --gpu python -m pytest tests/test_forth35.py -s
    MEM=24g ./run.sh --gpu python -m pytest tests/test_agent35.py -s
    ./chat.sh                                                    # talk to the small agent
    ./bantam.sh                                                  # talk to the small Bantam
    ./join.sh                                                    # ask the joined model
    ./run.sh python -m pytest tests/test_bantam_check.py -s      # the rules, every state

`tests/test_forth35.py` and `tests/test_agent35.py` each run in a process of their
own: they need QwenFX's compiler, and the other tests need an older one vendored in
`fiw/vendor`.

| | |
|---|---|
| First build: machine, circuit, weights | `fiw/ref.py`, `fiw/circuit.py`, `fiw/build.py`, `fiw/rollout.py` |
| The kernel, the gate, the Python-to-Forth compiler | `fiw/kernel.py`, `fiw/prove.py`, `fiw/py2forth.py` |
| Organ, adapter, decimal circuit | `fiw/organ.py` |
| One, two, three operations | `fiw/reflex.py`, `fiw/compose.py`, `fiw/compose3.py` |
| Language model: routing, saying, two operations, using the result | `fiw/lm.py`, `fiw/say.py`, `fiw/lm2.py`, `fiw/use.py` |
| The machine in Qwen3.5's layers | `fiw/forth35.py` |
| The join | `fiw/join.py`, `join.sh` |
| The wider calculator; the merge, by parts | `fiw/calc.py`, `calc.sh`; `fiw/merge35.py` |
| The agent | `fiw/agent35.py`, `chat.sh` |
| The small Bantam, and its rules checked | `fiw/bantam35.py`, `bantam.sh`, `fiw/bantam_check.py` |
| The weight edit, apart from this repository | `../heretic-lab` |
| Designs, written before most tests | `docs/design*.md` |
| Results | `docs/results*.md` |
| Rulings and slips, as they happened | `docs/ledger.md` |
| A longer reflection after the first day | `docs/THOUGHTS.md` |

Outside the repository, read-only: hexaforth and QwenFX under
`/media/deveraux/STORAGE/forth-in-weights/ref/`, and Qwen3-0.6B and Qwen3.5-4B in
the Hugging Face cache.

**Built on:** hexaforth (the machine and its kernel); Qwenputer and QwenFX by
Divyansh Agrawal (the idea of a computer in the weights, and the compiler for
Qwen3.5's layers); mini-swe-agent (the agent's loop); Bantam Factory, the user's
harness (the rules); Heretic by p-e-w (the weight edit); Qwen3 and Qwen3.5 (the
language models).

## 12. The internal harness on stock llama.cpp

**November 30, 2026.** We showed that Qwen can choose to run a small Forth program inside its weights and act on the answer during an ordinary reply. We could change its next command by replacing just the value Forth returned. In a live coding session, that mechanism helped Qwen catch a stale test result and repair the file again. The harder judgment was knowing when the user’s requested edits were complete enough to test.

### What runs inside the model

The earlier full Hexaforth machine used QwenFX’s compiler to build transformer layers that could boot a Forth kernel. For llama.cpp we built a smaller machine into a Qwen checkpoint. A specialized guard reads a flag in one forward pass. The programmable version executes a short Forth word over successive forward passes, carrying the instruction position and stack in generated tokens. The host supplies the program and records workspace events. It also writes files and runs the actual tests. Qwenputer had already demonstrated an internal CPU call. Our experiment asked whether Qwen could learn *when* to make such a call during a repair and whether the return value affected what it did. [Full machine](results-forth35.md) · [llama.cpp controller](../experiments/llama-harness/README.md) · [Compiler lineage and comparison](results-self-invocation.md#what-this-contributes-alongside-qwenfx-and-qwenputer).

### How we know the return value mattered

In the first handoff experiment, the assembler patch was already in the workspace. Qwen’s job was to decide whether to request a test or close the task. We fitted four rows of its output weights. In a single GGUF, the fitted model generated the exact Forth trace and correct command on 24/24 workspace cases, up from 0/24, and answered directly on 24/24 informational cases. Each set used 12 questions under two receipt histories. Then we replayed the same question, receipt, and generated tokens up to Forth’s return. Replacing only `run` with `done`, or the reverse, switched Qwen’s next command in all six trials. That gave us a point inside the reply where we could test cause and effect. [Handoff evidence and intervention](results-self-invocation.md) · [Two-reply replay](../experiments/self-invocation/replay.html).

### From a handoff question to a live repair

Bantam Factory provided a real editing loop. Qwen wrote patches, received failing test output, revised its code, and closed after a passing check. The handoff question itself mattered. On two fresh tasks without it, Qwen completed both repairs using the shell. Reintroducing the question on the four saved decision histories elicited the correct Forth command every time. [Captured Factory run](forth-replay.html) · [Retry results](../experiments/self-invocation/retries/README.md) · [Handoff-question control](../experiments/self-invocation/spontaneous/README.md).

We then fitted the output row for `Action`, the token that starts Forth. It called Forth on all 20 saved turns where verification was due, but sometimes emitted `Action` halfway through a Python function signature. We let the fit choose only the first token of each reply and let the earlier checkpoint finish it. All 20 due commands survived. Three interrupted functions came back token for token, and correct edits on the eight unfinished histories rose from 1/8 to 7/8. **This version uses a host wrapper to switch between two GGUFs at the token boundary.** [One-row fit](../experiments/self-invocation/selection/README.md) · [First-token comparison](../experiments/self-invocation/first-token/README.md).

The tile task shows what that bought us. Qwen initially wrote back the broken file unchanged. It requested a test through Forth, saw the swapped coordinates in the failure, repaired the file, and got a pass. The harness then restored the broken version. Qwen saw the newer receipt, retested immediately, repaired the file again, and closed on a fresh pass. The final file passed all 3,264 private comparisons. The first-token model finished both live tasks with verified files, compared with one for the parent and zero for the unrestricted fit. Each model got one run per task and eight turns. [Live transcripts, file grades, and token streams](../experiments/self-invocation/first-token/evidence.json).

### Where we stopped

On the remaining angles case, Qwen chose `Action` immediately even though a second function still needed work. A narrow correction to the first-token row recovered the edit, taking the original panel to 8/8 correct edits and preserving 20/20 due commands. It also recovered one repair on a held-out Boolean task. A broader fit on 72 examples lost that gain and missed a due test on a weekday task. We kept the narrow correction as the experimental reference. [Readiness comparison](../experiments/self-invocation/readiness/README.md).

Finally we asked Qwen to name the function that still needed repair. On `pageindex`, it correctly named `slot` after `page` had been fixed. We held the request identical and fixed `slot` instead. Qwen still said `slot`. Across 20 such pairs, neither the narrow checkpoint nor its parent correctly identified both versions of any pair. We also measured what happened when the next action received that self-review. [Reversal design and captured answers](../experiments/self-invocation/outstanding/README.md).

| Input to the next action on the same 60 histories | Correct repairs on 20 unfinished files | Correct test requests on 40 ready files | Correct next actions |
|---|---:|---:|---:|
| Original history | 11 | 37 | 48/60 |
| Review note containing `UNKNOWN` | 16 | 2 | 18/60 |
| Review note containing Qwen’s answer | 13 | 14 | 27/60 |

The masked note explains why the extra edits alone would have been misleading. Even `UNKNOWN` pushed Qwen toward writing code on files that were ready for a test. **Our stopping configuration is the narrow first-token checkpoint with the original action history and the host’s independent verification of the current file.** The self-review remains an offline experiment. The live tasks demonstrate a working internal decision inside an editing loop. The fixed-history trials show how easily that decision can be mistimed when the model must infer what work remains. [Final transcripts and grades](../experiments/self-invocation/outstanding/evidence.json).
