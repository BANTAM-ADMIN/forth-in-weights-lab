# A Forth dispatcher for a coding agent

[Play the assembler repair](https://bantam-admin.github.io/forth-in-weights-lab/docs/forth-replay.html). Each turn shows which tool class Forth selects, what Qwen writes, and what the host returns. The final patch and independent grade are available in the replay.

The [task fixtures](checked-branches/task.json), [recorded session](checked-branches/native-run.jsonl) and [grader](checked-branches/grade.py) let you inspect the outcome. The grader checks every valid branch address, checks invalid addresses, and verifies the behavior with Python assertions disabled.

To reproduce the host loop from source, set `BANTAM_FACTORY` to a Bantam Factory checkout with its Node dependencies installed and the revision named in [run.sh](run.sh). Prepare the controller with the [runtime setup](../llama-harness/setup.sh) and [4B build](build-4b.sh). Then run:

```sh
FIW_ARTIFACTS="$PWD/out/artifacts/bantam-4b" FIW_EDIT_MODE=native \
  ./experiments/bantam-factory/run.sh experiments/bantam-factory/checked-branches
```
