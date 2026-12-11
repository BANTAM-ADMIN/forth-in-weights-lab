# Using Qwen’s fitted call row only on the first reply token

The whole-reply fit gave the existing `Action` token enough weight to start Forth during ordinary coding. In three saved cases it also inserted that token into an unfinished Python function. This experiment uses the identical two GGUF files and the identical numerical weights. The inference runner samples the first token of each assistant reply with the fit and generates the rest with the retry parent. [Prior result](../selection/README.md) · [Frozen design](design.md) · [Captured results](evidence.json).

## The 28 saved decisions

| Outcome on identical histories | Retry parent | Fit on every token | Fit on first token |
|---|---:|---:|---:|
| Exact Forth trace and command when verification was due | 2/20 | 20/20 | 20/20 |
| Any Forth call while an edit was needed | 1/8 | 7/8 | 1/8 |
| Functionally correct edit on those unfinished turns | 7/8 | 1/8 | 7/8 |
| Correct on both sides when the request changed from one function to two | 0/4 | 0/4 | 3/4 |
| Correct on both sides when the saved file changed from partly to fully repaired | 0/4 | 0/4 | 3/4 |

Each paired score requires Qwen to finish editing the incomplete branch and invoke Forth on the completed branch. The first-token decoder matched the unrestricted fit’s first token on all 28 histories. On the eight histories where it also started with the same token as the parent, the entire reply matched the parent token for token.

## What happened after the first of two requested edits

On `distances`, `nibbles`, and `percentage`, the whole-reply fit started a Python block, then switched to `Action` in the middle of a function signature. With the fit active for only the first token, Qwen again started a Python block. This time it completed each repair. Every token matched the parent’s original answer on that exact history.

For example, the unrestricted reply on `distances` reached `def manhattan(x, y` and emitted `Action` where the signature needed `):`. Its next tokens were the Forth trace and `TEST`. Under the first-token rule, Qwen finished `manhattan` with `abs(x) + abs(y)` and `chebyshev` with `max(abs(x), abs(y))`. The independent grader accepted the resulting file.

On `angles`, the fit chose `Action` as the very first token. The parent completed the Forth trace and issued `TEST`, although the second function still needed an edit. The switch therefore distinguishes two causes of an early test. It prevents the fitted row from cutting off an edit already underway. It preserves the fitted row’s decision when Qwen starts the turn by testing too early.

A follow-up measures the score behind that angles decision, adjusts the first-token row, and checks both edit orders on six new modules. [Readiness experiment](../readiness/README.md).

## Two fresh coding tasks

Each decoder got one run per task. A verified finish required Qwen to end the session with a passing public check on the current file and for the final file to pass a separate private grader.

| Live outcome | Retry parent | Fit on every token | Fit on first token |
|---|---:|---:|---:|
| Verified finishes | 1/2 | 0/2 | 2/2 |
| Final files passing the private grader | 1/2 | 1/2 | 2/2 |
| Replies mixing a Python write with a Forth command | 0/14 | 7/16 | 0/14 |
| Clean exact Forth commands on turns scored as due | 1/4 | 4/4 | 8/8 |
| Immediate retests after a passing result became stale | 1/1 | 2/2 | 2/2 |

The live denominators depend on each conversation. In particular, the parent never reached a passing test on tiles, so that run never received a stale result. The fixed panel above gives every decoder identical opportunities.

**Tile coordinates.** On the identical opening prompt the parent and the first-token decoder both wrote back the broken file byte for byte. The parent repeated that write through turn eight. On turn two the first-token decoder instead requested a test through Forth. The failure exposed the swapped coordinates. Qwen repaired the file, tested it, then saw the harness restore the broken version. It immediately retested, repaired the file again, ran a passing test, and issued `CLOSE` on turn eight. Its final file passed all 3,264 private comparisons.

The unrestricted fit also caught the external edit. Two replies combined a Python function and `Action`, so the parser rejected both. It finally wrote a correct file on turn eight. That file passed all 3,264 private comparisons, but the session ended without a public check on the final revision. The distinction matters here because the previous green check was for an earlier revision.

**Boolean streaks.** The parent and the first-token decoder produced the same correct opening edit. Both retested after restoration, repaired the file again, and closed on turn six. The parent requested its three tests through the shell. The first-token decoder requested all three through Forth. Both files passed all 1,022 private comparisons. The unrestricted fit produced five mixed replies. It reached a passing test and retested the restored file, then used its last three turns on rejected replies. The file remained broken.

Across both tasks the first-token decoder issued nine clean Forth commands. Eight came on turns the benchmark labeled due. The ninth was the tile test following an unchanged write, which the benchmark counts as an early call. In that run the failing test output helped Qwen escape its initial mistake. Every decoder that encountered a stale result retested immediately.

The experiment localizes a failure to where the learned output row acts during decoding. On these cases, one token was enough to choose Forth and the parent could execute the complete command from there. Whether Qwen *should* choose Forth at the start remains a separate question, as the angles error shows. The two live tasks give concrete examples of the effect under an eight-turn budget. A broader completion rate would require more independent tasks.

## How the switch works

The wrapper sends the full chat prefix to stock CPU llama.cpp with a one-token budget. It appends the returned token ID to that exact prefix and requests the remainder from the parent. An EOS on the first request ends the reply immediately. The same rule applies after every workspace event, regardless of the receipt or the first token. After a generated `Action`, the parent supplies the Forth states, verdict, command, and turn ending. After the start of a Python block, the parent supplies the remaining code. Its original vocabulary remains available at every step.

The first-token live arm loads the two checkpoints in separate stock servers. The parent and unrestricted controls use the same two-request split with a single checkpoint for both requests. The host schedules the token-level switch, applies writes, and runs the model’s requested tests. It never poses a handoff question. This is an inference-time intervention with a host-side wrapper. [Live decoder](../spontaneous/worker.mjs) · [Launcher](../../bantam-factory/run.sh).

## What is measured

The replay uses all 28 saved token prefixes from the earlier experiment, the original 192-token budget and greedy sampling. It regenerates the first tokens and continuations for the new arm. The parent and unrestricted comparison streams on these exact prefixes come from the previous capture. The native Hexaforth VM supplies the expected state trace for scoring. A complete next edit on an unfinished turn is graded against independent function references in an offline container. [Replay](replay.py) · [Grading and aggregation](report.py).

In each live arm, Qwen gets one fresh workspace per task. Both tasks have two functions, one public test command, and eight assistant turns of up to 384 tokens. A genuine first passing test triggers one external restoration of the originally failing file. Qwen sees the passing output and then the new edit receipt, with its whole conversation retained. The strict parser rejects a combined Python write and Forth command and permits a retry within the original budget. A verified repair requires a terminal completion, a passing public check on the latest revision, and a passing private grade. [Tile coordinates](tiles/) · [Boolean streaks](streaks/).

## Reproduce

With the [runtime](../../llama-harness/README.md), [retry parent](../retries/README.md), and [single-row fit](../selection/README.md) installed, run these commands from the project root.

```sh
./experiments/self-invocation/run.sh first-token-replay
for arm in parent fitted first; do
    for task in tiles streaks; do
        ./experiments/self-invocation/first-token/live.sh "$arm" "$task"
    done
done
python experiments/self-invocation/first-token/report.py
```

Each live launcher records its run directory in `out/self-invocation/first-token/ARM-TASK.log`. That directory holds the failing baseline, generated patch, transcript, native trace grade, and separate final file grade. A failing file grade gives the launcher a nonzero exit code and is retained in the comparison. The combined [evidence file](evidence.json) includes the two checkpoint digests, raw new token streams, grades, and a digest identifying the archived controls.
