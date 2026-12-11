# Forth in weights: where this stands and what I think

Written 2026-11-16, after two days of work. This is my own assessment, in full: what
was built, what the evidence supports, what failed, what I think it means, and what I
would do next. Numbers come from runs recorded in this repository; where something is
my reasoning and not a measurement, I say so.

---

## 1. The short version

A transformer whose machine logic is about 6,000 computed weights runs hexaforth
exactly. Wes Brown's real 16-bit kernel boots on it, compiles Forth typed at it, and
runs what it compiled. A language model can drive it by writing ordinary Python, which
a small compiler turns into Forth. Simple words can be pulled back out of the machine
and proven correct on every possible input.

Each of those statements has a check behind it. None of them yet shows the thing that
would make this more than a slow calculator: the machine living inside a language
model's own weights and doing something a tool beside the model could not. The last
experiment showed the present design cannot do that as it stands, and showed exactly
why.

So: a working, verified foundation, one clear obstacle, and a concrete plan for
getting past it.

---

## 2. What exists

| Piece | What it is | Where |
|---|---|---|
| The machine | hexaforth at 16 bits as a circuit: 17 layers, 14 attention heads, vocabulary 132,619 | `fiw/circuit.py` |
| Its weights | 131 million parameters, 1.26 million nonzero, about 6,000 of them the machine's logic | `fiw/build.py` |
| The reference model | hexaforth in Python, writing its own trace | `fiw/ref.py` |
| The oracle | hexaforth's own `vm.c`, unmodified, built at 16 bits | `oracle/` |
| The kernel | Wes's `nuc.fs`, built by his cross-compiler, unmodified | `kernel/build.sh` |
| Long sessions | a session as several traces, each starting from a snapshot of the last | `fiw/kernel.py` |
| The gate | proof by exhaustion that a compiled word does what it is meant to | `fiw/prove.py` |
| The weights, running free | the compiled weights generating their own trace | `fiw/rollout.py` |
| The compiler | a small Python to Forth | `fiw/py2forth.py` |
| The model loop | a language model writes a program, the machine runs it | `fiw/llmloop.py` |
| The audit | how many bits of exact arithmetic each head needs | `fiw/audit.py` |

Everything that compiles or runs does so in a container with no network, not as root,
with a read-only root filesystem. The only thing that runs outside it is `curl`,
posting requests to the model server.

---

## 3. How it works, briefly

**Memory is the trace.** The model writes records of the form `ADDR a`, `VAL v`, ...,
`STEP`. Each pair is one write to a cell of machine state: a memory cell, a stack cell,
the program counter, a depth. One record is one instruction. To read a cell, an
attention head finds the latest write to that address earlier in the trace.

**One circuit runs at every position.** At a record boundary it reads the program
counter and the depths, fetches the instruction, reads the top of each stack and
whatever memory the instruction asks for, and works out every write the instruction
makes. Between boundaries it emits those writes one token at a time.

**No weight is trained.** A compiler turns the circuit into the weights of a plain
decoder-only transformer. An attention head with its scores scaled up becomes a
lookup that lands on exactly one position. A gated feed-forward unit does exact integer
arithmetic.

**hexaforth made this easy.** Its instruction is a set of control signals with almost
no decoding. The circuit uses the instruction's bits directly as conditions, as the
Verilog does. I think this is why nearly every step worked on or near the first try.

---

## 4. What each step taught

### 4.1 The machine compiles, exactly

All 8,192 ALU encodings, literals, variables, jumps and calls. The chain of evidence
has three links, each exact:

- Reference model against `vm.c`: about 35,000 machine states, including stack depths
  0 to 2 and the stack-depth ports. No mismatches.
- Circuit against reference model: 1.6 million token predictions over every encoding.
  No mismatches.
- Compiled weights against the traces: every position of short programs, and every
  attention head landing on exactly one position.

Two tests exist only to show the checks can fail: a trace with one value changed is
caught, and a circuit with add and and swapped disagrees.

### 4.2 The real kernel boots, and found what the tests had missed

I profiled the kernel first. It needed multiply (rarely), both shifts (often), key
input, and memory up to the full 65,536 cells, because it compiles new words just past
where my first memory ended. It did not need the stack-depth ports, or so the profile
said.

The kernel then exposed a real gap. Every instruction test had run with at least four
cells on each stack. The kernel's first instructions run with none, and `vm.c` keeps a
spare cell under each stack for exactly that. My model had no such cell. A real
program found in its first few hundred instructions what 20,000 single-instruction
tests had not.

The profile was also wrong about the depth ports. They are not used by a clean
session, but the kernel's error handler uses them to reset the stacks. I found that
only when a language model's bad Forth made the kernel throw an error. The lesson I
take: a profile of the happy path says nothing about the error path.

Multiply, which I had called "the hard one", took two units.

### 4.3 Sessions longer than one trace

A trace is limited to 262,144 positions, because of how the memory lookup stays exact
(section 7). That is about 40,000 instructions, or five typed lines.

The way past it is the way a long conversation outlives a context window. When a trace
is nearly full, a new one starts from a snapshot of the whole machine, about 8,600
tokens. The snapshot is worked out from the old trace's tokens alone. The same step
handles typing: `HALT` at the end of the text means "waiting for a key", and the next
trace starts there with more text.

A nine-line session with a counted loop, a variable and two recursive words ran
121,950 instructions across five traces, with 768,701 token predictions and none
wrong.

The hand-over between traces is done by the harness, not by the circuit. I think that
is the right boundary for now and I would not try to move it.

### 4.4 The gate

A word typed at the kernel is compiled by the kernel inside the machine. The gate
reads the compiled instructions back out of the machine's memory and admits the word
only on a proof that it does what it is meant to. The proof is by exhaustion: at 16
bits a word that reads one cell has 65,536 states and one that reads two has
4,294,967,296, and all of them are simply run.

This proved the three shorter forms that `hexaforth-superopt` had found and tested but
not proved (`-1` in one instruction, `1-` in two, `s>d` in two), each on all 4.3
billion states, and refuted one of its known-false candidates with a concrete state.

Two things are worth noting.

- The kernel as built still compiles the long forms. `1-` is three instructions and
  `-1` is two. The superoptimizer's findings are real improvements that nothing in the
  tree uses.
- The gate covers little. Only straight-line code with no branch, call, memory access
  or port, reading at most two cells. In the language model's Python programs, 98 of
  187 compiled words were of that kind, but they were mostly the small helper words of
  the compiler's own prelude. Any word with a loop is refused.

The gate also enforces nothing yet. It writes a ledger; it does not stop the kernel
from running an unproven word. Running a candidate in a throwaway copy of the machine
and promoting it only on proof would fix that, and the snapshot mechanism already
provides the copy.

### 4.5 A language model writing Forth: it failed, and it was not the machine

Qwen3.8-27B, thinking off, three attempts with the machine's output fed back: **1 of
12 right through the machine, against 11 of 12 from its head.**

The machine did its job. Across those runs 6.9 million token predictions were checked
through the circuit, with none wrong. It ran wrong programs faithfully.

The causes were the model's:

- It could not track the stack. Loop bounds in the wrong order, values buried under
  others, arguments swapped.
- It fell back on standard Forth: `mod`, `/`, `endif`, comments. This kernel has none
  of them, and the prompt said so.
- With thinking off and no randomness it repeated itself. Given an error, it sent the
  same program back.

Some of it was mine: the kernel's only error message is `error: -13`, which names
nothing, and my first prompt left out the dialect's gaps.

To check that the tasks were fair I wrote the twelve programs myself. All twelve were
right on the first run. That is not a like-for-like comparison: I had read the
kernel's source, probed which words it accepts, and was reasoning as I wrote.

### 4.6 A compiler changed the answer

The owner's point was that the model's Forth does not matter: a compiler from a
language it knows would do. That was right. I wrote one, from a small Python to Forth,
with frames in memory for locals so that functions can recurse.

Same model, same settings, writing Python: **11 of 12 right, all on the first
attempt.**

The twelfth, primes, is the instructive one. The model wrote a correct sieve. On a
16-bit machine `i * i` passes 32,767, wraps negative, and the program then writes
outside its list. At first that wrecked the kernel's memory. I added a bounds check to
the compiler so the run ends with an error naming the index. The model, thinking off,
still sent the same program back twice. With thinking switched on for one retry it
changed `i * i` to `i + i` in ten seconds, and the machine printed 78.

So the final count is 12 of 12 through the machine against 11 of 12 from its head, and
the one task the model got wrong from its head (it answered 67) is the one the machine
got right. I would not lean on that. It is one task, and it had a second attempt with
thinking on that the other eleven did not.

What I do take from it: the layers each do one thing they are reliable at. The model
writes a language it knows. The compiler does the stack bookkeeping. The kernel
compiles. The machine executes. The Forth experiment failed because I had asked the
model to do the compiler's job.

### 4.7 The weights themselves, running free

Until this point the long sessions had been checked through the circuit graph, not the
weights. The weights had been run only on short traces, and with the correct trace fed
in.

I wrote a runner that uses the compiled weights and nothing else, one position at a
time, keeping each head's keys and values as it goes. Given only the boot record and
then left alone, each token it wrote being fed back as its next input, it produced all
15,236 tokens of the kernel's boot and first prompt. Every token matched the reference
model, and every head landed on exactly one position throughout. Changing a single
weight makes the run diverge, which a test confirms.

That closes the gap between "the circuit runs the kernel" and "the weights run the
kernel", for that session. A longer run, of the session that defines a word and uses
it, was still going when this was written. It reports whether it matched only when it
ends, so I have no result for it yet. (I told the owner at one point that it had
written 20,000 tokens "correctly". That was more than I knew: the progress line counts
tokens written, not tokens right.)

### 4.8 The patch does not survive in an ordinary model

The owner's idea: the machine is so few weights that perhaps they could be mapped onto
weights already in an existing model.

Measuring the weights reframed it. Of 5,969 nonzero weights in the machine's logic,
there are 114 distinct values and 75% are exactly +1 or -1. **The information is in
where each weight sits, not in what it is.** A pointer to an existing weight of the
same value cannot move it, and the list of where each goes is the machine.

The useful form of the idea is the reverse: the machine is a small sparse patch, about
6,000 entries of "set this position to this value", perhaps 50 KB.

I then tested whether that patch could run at an ordinary model's precision:

| Arithmetic | Tokens right, of 210 |
|---|---|
| 64-bit | 210 |
| 32-bit | 5 (wrong from the first token) |
| 16-bit | 2 |

And measured why:

| Heads | Bits needed | Fits in 32-bit |
|---|---|---|
| 11 memory-read heads | 52.6 | no |
| the "previous token" head | 33.6 | no |
| 2 record-keeping heads | 19.0 | yes |

Section 7 says what causes this and what would fix it.

---

## 5. What I think this shows

**That exact, programmable computation can be written into transformer weights by
calculation, and checked.** Not approximately, and not for toy programs: a real
self-hosting Forth kernel with an outer interpreter, a compiler, error recovery and
double-width arithmetic.

**That the checking is the valuable part.** Every time I trusted my own reasoning in
place of a check, I was wrong at least once: two of my hand-computed test answers, my
profile of which ports the kernel needs, my instruction limit, my guess at how long a
model run would take. `vm.c` and the exhaustive tests caught what mattered. A system
like this is worth exactly as much as its oracle.

**That the stack machine is a good target and a bad interface.** Forth's instruction
set compiles into layers very cleanly. Forth's programming model is hard for a
language model to write. Those are different properties, and a compiler separates
them.

**That hexaforth's size matters.** The whole machine is about 6,000 weights. That is
small enough to read, to patch, to test exhaustively at the instruction level, and to
imagine shipping as a file.

---

## 6. What it does not show, in order of how much it matters

1. **The machine is not inside a language model.** Qwen and the compiled transformer
   are two programs passing text. Functionally, Qwen is using a calculator that
   happens to be made of transformer weights.
2. **It cannot be put inside an ordinary one as designed.** Section 4.8.
3. **It is very slow.** About 6 tokens an instruction. A definition costs about 5,800
   instructions to compile. Division is a kernel routine costing hundreds of
   instructions a call. A task Python finishes in microseconds takes hundreds of
   thousands of instructions here. An interpreter beside the model gives the same
   answers enormously faster.
4. **So the case cannot rest on getting answers.** It has to rest on what an external
   tool cannot offer.
5. **The proofs cover little.** Section 4.4.
6. **The language-model results are small.** Twelve tasks, one model, one run each,
   thinking off, and tasks the model mostly does in its head anyway.
7. **Nobody else has checked any of this.** Every review was mine. The tests are
   strict and the oracle is independent, but a second reader has not looked.
8. **The Python runs were not checked through the circuit.** They are longer than what
   I check that way, so they ran on the reference model. The circuit has matched the
   reference everywhere it has been compared, but for those runs it was not compared.

---

## 7. The precision problem, and a way through

### What causes it

A memory read has to find "the latest write to this address". The present design does
that with one number per position: the address match scaled above the position, so
that a matching address always beats a later non-matching one. With 67,000 addresses
and 262,000 positions that number needs about 53 bits. That is why trace positions are
limited, why memory could not grow further, and why the weights fail at 32 bits.

This is one design choice, inherited from the compiler I reused. It is not a property
of hexaforth.

### A fix, on paper

Stop packing the address into one number. Write it as digits, say five digits base 16,
each as a one-of-sixteen pattern. A write carries the digit patterns of its address. A
read asks with the digit patterns of the address it wants. The attention score is then
"how many digits match", scaled above the position. Only a full match scores five.
That is about 21 bits, and fits in 32-bit arithmetic.

The same idea reaches the other large numbers:

- **The previous-token head** asks for the position before this one by squaring
  positions. It is only ever used at a value token to find the address token before
  it, and "the latest address token" does that in 19 bits.
- **The output layer** picks the next token by a quadratic in the token number, which
  needs 34 bits. Matching the digits of the token number needs a handful, and works
  with a model whose input and output tables are shared, as Qwen's are.
- **Position** itself stays below 2^18. Its square is what does not fit, and with the
  two changes above nothing needs the square.

### What it costs

- **Depth.** Turning a computed address into digits takes several feed-forward steps,
  and reads chain four deep (program counter, instruction, memory at the top of the
  stack, memory at that value). I would expect about 40 layers, up from 17. This is an
  estimate.
- **A rebuild of the memory mechanism,** the compiler's lookup, and the checker. The
  checker is the real work: the present one relies on scores being lines in one
  number.
- **It is not enough for stock Qwen.** It reaches 32 bits. Qwen3 is stored at 16 bits
  with 8 bits of exact whole-number range. And two other things in a standard model
  break exact arithmetic that I have not measured: it rescales its signals at every
  layer, and its feed-forward units use a smooth gate where this machine needs a hard
  one. Both have known workarounds (a large constant lane to pin the scale, a scaled
  gate), and qwenputer has made such things work for one model family, but I have not
  tried them.

### What it would buy

- The trace-position limit goes away, or moves very far out.
- The machine runs on ordinary 32-bit inference code, on a GPU, fast.
- It is the necessary first step toward any ordinary model.

I think it is worth doing. I also think it is the largest single step since the
kernel, and that it should be chosen deliberately.

---

## 8. The ideas on the table, and what I make of each

### A dictionary of proven words that outlives the model

The model proposes a word. The machine runs it. A prover checks it. A store keeps it,
with its proof. The dictionary is small, readable and independent of the model, so
swapping the model keeps the skills.

*My view:* this is the most coherent version of the whole idea, and the compiler makes
it more practical, since the model no longer has to write Forth. Its weak point is the
prover. Exhaustion handles only tiny straight-line words. Useful words have loops.
Extending proof to them is a real research problem, and the honest fallback is tiers:
proven, tested, unchecked. The owner's own earlier result is a caution here: in the
TauForth work, newly acquired words did not by themselves help search; a checking rule
did.

### The machine as a 50 KB patch

*My view:* true as a description, and a useful reframing. A machine that is a sparse
patch can be applied, removed, swapped, signed and audited like software. But a patch
needs somewhere to land: free lanes nothing else touches, and arithmetic that keeps
integers exact. Section 7 is the first of those problems.

### A computer on hardware that only multiplies matrices

hexaforth now exists as gates, as C and as weights, from one description. The weights
form needs no CPU.

*My view:* interesting and unglamorous. It is the appliance idea from the other side.
It needs the 32-bit redesign to mean anything, since inference chips do not do 64-bit
arithmetic. If the redesign works, this follows almost for free.

### The exact part teaching the learned part

A model trained with a perfect executor in its own weights might learn to reason about
computation differently.

*My view:* the most speculative and potentially the most significant. It needs
training runs, which nothing here has done. I would not start on it before the machine
can sit in a real model.

### Datalog beside Forth

Forth gives exact procedure; Datalog would give exact knowledge. The trace is already
a log of address, value and position with "latest write wins", which is the shape of a
Janus-style fact store with an as-of query.

*My view:* a natural fit that I have not explored. Its limit is that an attention
lookup returns one match, so a query with many answers has to produce them one token
at a time.

### Auditable execution

Anything done through the machine leaves a trace that can be replayed step by step.

*My view:* real, and it is why the primes failure could be explained to the model in
one sentence. It cuts both ways: weights that contain an exact programmable machine
are also weights whose behaviour is harder to assess from outside.

---

## 9. How this connects to the earlier work

- **hexaforth itself.** The assessment in `../assessment/` found the project
  overstated in places and sound at its core. This work is a second, independent
  confirmation of the core: a third and fourth implementation of the machine (my
  reference model and the circuit) agree with `vm.c` on everything compared, and the
  kernel runs unmodified on both.
- **hexaforth-superopt.** Its findings are now proved at 16 bits, and the kernel still
  does not use them.
- **TauForth and the tensor work in `dlog3`.** TauForth says what a word means over
  every state at once; this machine runs one execution. They are the two halves of the
  dictionary idea. TauForth's cells are 8 bits with a carry and its primitives are its
  own, so its proofs do not transfer directly, which is why the gate here was built on
  exhaustion at 16 bits.
- **ASTRA.** That work looked for program structure in trained weights and, honestly
  reported, did not find it. This work goes the other way, putting structure in by
  construction, which works because the structure is chosen. The measurement in 4.8
  says the same thing from another side: the content is in the positions.
- **qwenputer.** The compiler for circuits is theirs, reused under its licence. Their
  approach to memory, using a model's recurrent state as RAM, avoids the precision
  problem that mine has. If the aim were only "Forth inside Qwen3.5", compiling `vm.c`
  for their RISC-V machine would get there fastest and would test nothing new.

---

## 10. What I would do next

In order, with what would make me stop.

1. **The 32-bit redesign** (section 7). *Stop if* the digit-matching lookup cannot be
   checked exactly at kernel scale, or the depth makes the machine unusable.
2. **Run it on the GPU in 32-bit,** free-running, on the kernel sessions. This is the
   first point at which speed becomes measurable and the trace limit is lifted.
3. **Land it in the small full-precision Qwen3** as extra lanes and layers, with the
   model's own behaviour measured before and after. *Stop if* the model's language
   ability degrades and cannot be recovered without retraining.
4. **Only then** the questions that need it inside: one artifact, and whether the
   exact part changes what the learned part can do.

Smaller things worth doing regardless:

- Make the gate enforce: candidates in a throwaway copy, promotion on proof.
- Tasks the model cannot do in its head, so that a benefit could show.
- Thinking on, for a slower and fairer model run.
- Send Wes the superoptimizer's proved forms. They are a free improvement to his
  kernel.

What I would not do: chase speed in the present design, look again for programs in
trained weights, or build anything larger on top before the precision question is
settled.

---

## 11. What I got wrong along the way

Recorded because a document of only successes should not be trusted.

- Two of my twelve expected answers, worked by hand, were wrong. I caught them before
  any run and replaced all twelve with computed ones.
- My profile said the stack-depth ports were not needed. The kernel's error path needs
  them.
- My instruction limit stopped my own correct program. I then reran the model's
  programs that had been stopped the same way. They were wrong regardless, so the
  score stood, but two rows of the first table had the wrong reason.
- I estimated a model run at ten minutes that took most of an hour, and a weights run
  at a minute that took fifteen.
- I hid progress output behind `tail` three times after saying I would stop.
- I reported a run as correct so far when it had only reported how far it had got.
- Several times I wrote code before its tests, and made file edits with the host's
  Python. Nothing from the project was compiled or run on the host.
- The assessment of hexaforth in `../assessment/` still has sections marked pending.

---

## 12. Open questions

- Can the digit-matching lookup be checked exactly at the scale of a kernel session?
- How deep does the machine become, and does depth matter if it is a patch in front of
  a model?
- Can the signal rescaling and the smooth gate of a standard model be pinned well
  enough for integers to stay exact, at 32 bits? At 16?
- Is there any proof method for words with loops that a small machine can afford?
- Does a model do anything differently with an exact executor in its own weights than
  with a tool beside it? This is the question the rest is in service of, and I do not
  know the answer.

---

## 13. Where things are

- This project: `/home/deveraux/Desktop/PROJECTAI/HEXAFORTH/forth-in-weights/`
- Results, in order: `docs/results.md`, `docs/results-kernel.md`, `docs/results-gate.md`
- Decisions and slips: `docs/ledger.md`
- Model runs: `docs/llm-run-1/` (Forth), `docs/llm-run-2/` (Python)
- The twelve tasks: `kernel/tasks/` (Forth), `kernel/tasks_py/` (Python)
- Reference clones: `/media/deveraux/STORAGE/forth-in-weights/ref/`
- To rerun everything: `./run.sh --build`, then `./run.sh pytest -s`
- Latest commit when written: `05f455e`. The last full test run, before the weights
  runner and the compiler were added, passed 54 tests; the 11 tests added since were
  run on their own and pass.
