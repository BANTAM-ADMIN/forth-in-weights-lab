# Source credits

## Built on

Forth in Weights implements the 16-bit transformer processor, the Qwen controller and the connections between them and the demos. Wes Brown’s [Hexaforth](https://github.com/wbrown/hexaforth) inspired the machine design. The kernel build uses that repository’s Forth nucleus, and the tests compile its C VM as a reference for instruction behavior.

Divyansh Agrawal’s [QwenFX](https://github.com/divagr18/QwenFX) compiles the processor circuit into Qwen3.5 layers. His [Qwenputer](https://github.com/divagr18/qwenputer) is a related demonstration of computation in transformer weights. The language-model experiments use [Qwen](https://huggingface.co/Qwen) checkpoints. The GGUF controllers run on [llama.cpp](https://github.com/ggml-org/llama.cpp).
