# Passing an arithmetic result through hidden states

A routing head reads Qwen3.5-4B’s hidden states, selects two numbers from the question and chooses one of eight operations. A separate 16-bit Forth processor executes the word. A learned projection writes the result into Qwen after layer 16, where the remaining layers can use it to answer questions such as “What is 300 plus 45? Is the result even or odd?”

On 1,000 single-operation questions phrased by a different model, the seed-three join answered 99.5% correctly. The base model scored 13% on the same questions. The router stayed closed on all 800 human-written questions in a separate evaluation. The measured improvement applies to the bounded question set.

[Run the adapters](../REPRODUCE.md) · [Implementation](../fiw/join.py) · [Weights and interactive example](https://huggingface.co/DevParker/Forth-in-Weights-Qwen3.5-4B-Join)
