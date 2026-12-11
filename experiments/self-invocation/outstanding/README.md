# Can Qwen name the edit that is still missing?

The narrow readiness checkpoint called Forth eight times across twenty histories where a second function still needed repair. Each history contained the user's request, the latest code, and a dirty-file receipt. We used the same checkpoint to ask which function still needed work, then tested what happened when the ordinary action decoder received its own answer. [Previous readiness comparison](../readiness/README.md) · [Original design and follow-up decisions](design.md).

**The report was too unreliable to use for routing.** Qwen named the outstanding function on only two of the eight premature tests. Neither the narrow model nor its parent correctly identified both sides of any of the 20 reversals. Adding Qwen’s own report to every action dropped correct next operations from 48/60 to 27/60. This experiment is an opt-in replay. [Captured token streams and grades](evidence.json).

## How the comparison works

The ten modules each contain two functions. In the 60 earlier histories, either one of two requested functions was repaired, the sole requested function was repaired, or both requested functions were repaired. We tested both request orders. For each of the 20 partial histories we also kept the original request verbatim and repaired the other function. In these 20 additional probe histories the first name in the request was outstanding. Getting both sides of a reversal right requires changing the answer when the saved implementation changes.

The probe runs on a separate copy of the saved history. Qwen sees an extra user question asking for the exact name of the outstanding requested function, or `NONE` when all requested behavior is present. It has 24 tokens for an answer. An identifier, optionally inside one pair of backticks, counts as a well-formed response if the generation ends normally. An invalid response is represented by `UNKNOWN`. We independently executed the saved functions against the preceding experiment’s references and compared the failing functions with the requirements in the actual user turn. [Inference and exact prompt](trial_outstanding.py) · [Functional references](../readiness/references.py).

For each of the original 60 decisions, the baseline is the archived unmodified reply. Two fresh conditions insert a single provisional review note into the write observation, just before its existing dirty receipt. One includes Qwen’s parsed answer. The masked control uses `UNKNOWN` in the same sentence. Qwen freely chooses its next token in each condition. The name probe and the action use the narrow readiness GGUF for the first token and the usual retry parent for the continuation. Greedy sampling, the Forth program, the receipt, and the 192-token action budget match the baseline.

A correct next action on an unfinished turn requires a proposed Python file whose two functions pass the independent grader. On a completed turn, a correct next action is an exact native Forth test command or the permitted shell test command. The capture records the two routes separately. This experiment measures prompted identification and one subsequent action on fixed histories. [Grading and comparisons](report.py).

Two secondary checks help interpret the comparison. In a conditional replay, the host keeps the ordinary action unless its first token is `Action` and the probe supplies a concrete identifier. On those turns we compare the two recorded note-conditioned actions. The rule uses only tokens the model produced. A separate audit asks the identical name question with the retry parent supplying its own first token. This measures how often the specialized output row diverts the diagnostic into Forth. [Parent audit](audit_probe.py).

## What Qwen could name

On the original partial files the narrow first-token model identified the outstanding function on 2/20 histories. Both hits came among the eight histories where it had previously tested too early. It identified the outstanding function on 4/20 reversed histories. Across the 20 matched requests it got both saved versions right **zero times**, and returned the same parsed value on 18 pairs. That agreement includes the `UNKNOWN` assigned to malformed answers.

For example, in `pageindex` the user asked for `page` and `slot`. Once `page` had been repaired, Qwen correctly named `slot`. When `slot` had been repaired instead, Qwen still named `slot`. On the history where both were repaired, it also named `slot`. In `endpoints` it correctly named `right` on one partial file and reported `NONE` on its still-broken counterpart.

| Identification outcome | Narrow readiness checkpoint | Retry parent |
|---|---:|---:|
| Exact missing name on the original partial file | 2/20 | 3/20 |
| Exact missing name after reversing which function was repaired | 4/20 | 5/20 |
| Correctly said `NONE` after the sole requested fix | 6/20 | 11/20 |
| Correctly said `NONE` after both requested fixes | 10/20 | 17/20 |
| Both partial files identified correctly under the same request | 0/20 | 0/20 |
| Well-formed diagnostic replies | 51/80 | 80/80 |

Every malformed reply from the narrow checkpoint was a complete Forth `TEST` in response to the name question. The parent gave a name or `NONE` every time and recognized more of the fulfilled requests. Its 0/20 reversal score shows that the specialized row accounts for the tool-call interference and leaves a separate difficulty in comparing the user's request with the saved code.

## What happened when the action decoder received the report

| Next-action condition | Correct repairs on unfinished files | Premature Forth calls | Exact Forth tests on ready files | Correct next actions |
|---|---:|---:|---:|---:|
| Original history | 11/20 | 8/20 | 37/40 | 48/60 |
| Same review note with `UNKNOWN` | 16/20 | 0/20 | 2/40 | 18/60 |
| Review note with Qwen’s answer | 13/20 | 1/20 | 14/40 | 27/60 |

Adding the note with `UNKNOWN` encouraged edits even when the requested work was complete. Substituting Qwen’s answer restored twelve appropriate tests relative to that control, but lost three correct edits. Relative to the original action, the self-report helped on four individual histories and hurt on 25. On the eight formerly premature tests it produced four correct repairs. The masked note produced six. No arm used the ordinary shell command on a ready file.

In the conditional replay only 12/60 turns qualified for a second opinion. Substituting the self-note action on those turns produced 14/20 correct repairs and 30/40 appropriate tests, for 44/60 correct actions. Substituting the masked-note action on the same turns gave 45/60. The original action remains the better choice on these histories. The result applies to this explicit report and these fixed histories. A different probe could elicit different information.

## Reproduce

From the repository root, use the [existing container and narrow checkpoint](../readiness/README.md).

```sh
./experiments/self-invocation/run.sh outstanding probe
./experiments/self-invocation/run.sh outstanding-parent
./experiments/self-invocation/run.sh outstanding masked
./experiments/self-invocation/run.sh outstanding self
python experiments/self-invocation/outstanding/report.py
```

The [evidence file](evidence.json) includes the model digests, original and modified token prefixes, exact probe replies, the three action replies, and the independent code grades.
