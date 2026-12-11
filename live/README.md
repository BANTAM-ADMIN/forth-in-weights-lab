# Run the 4B web demo locally

A small browser UI around stock llama.cpp. Type a question or supply a different Forth word and inspect the raw model-generated state tokens. The CPU service downloads the published 4B GGUF on first use. Run from the repository root:

```sh
docker build -f live/Dockerfile -t forth-in-weights-live .
docker run --rm -p 127.0.0.1:7860:7860 -v forth-hf-cache:/home/user/.cache/huggingface forth-in-weights-live
```

Open `http://127.0.0.1:7860` in your browser. Allow about 10 GB for the checkpoint and additional RAM for inference. To use an existing download, bind it read-only to `/weights.gguf` and set `-e FIW_MODEL=/weights.gguf` on the Docker run command. The UI displays the commands Qwen emits and keeps file and shell tools disconnected.

[Public interactive exhibit](https://huggingface.co/spaces/DevParker/forth-in-weights) · [4B checkpoint](https://huggingface.co/DevParker/Forth-in-Weights-Qwen3-4B-GGUF)
