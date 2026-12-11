# Qwen chooses when to call Forth

Compare the [recorded replies](https://bantam-admin.github.io/forth-in-weights-lab/experiments/self-invocation/replay.html) or [ask the checkpoint a fresh question](https://huggingface.co/DevParker/Forth-in-Weights-Qwen3-4B-GGUF). The edited and checked cases use the same question. Inverting the resident word flips the verdict while leaving the event fixed.

Four fitted output rows help Qwen choose the call and turn its result into a command. On 12 held-out handoff questions under two event histories, the checkpoint emitted the expected trace and command in all 24 cases. It answered directly in all 24 informational cases. The prompts use a two-command workspace protocol.

[Experiment](experiment.py) · [Questions](questions.py) · [Recorded replies and interventions](evidence.json) · [How the controller works](../../docs/WRITEUP.md)
