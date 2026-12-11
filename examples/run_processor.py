"""Run new bytecode on the downloaded 16-bit Forth transformer from its boot record."""
import argparse
from pathlib import Path
import sys

import torch
from transformers import Qwen3_5ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fiw import asm, ref, spec
from fiw.programs import DUP


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="DevParker/Forth-in-Weights-16bit")
    parser.add_argument("--value", type=int, default=37)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not 0 <= args.value <= 65535:
        parser.error("--value must be a 16-bit unsigned integer")
    multiply = asm.alu(asm.IN_T, asm.OP_MUL, asm.OUT_T, d=-1)
    code = asm.push(args.value) + [DUP, multiply, asm.lit(11, add=True), asm.var_store(5), asm.var_fetch(5), 0]
    machine = ref.Machine(code)
    boot = torch.tensor([machine.tokens], device=args.device)
    model = Qwen3_5ForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(args.device).eval()
    with torch.inference_mode():
        ids = model.generate(boot, do_sample=False, max_new_tokens=96,
                             eos_token_id=spec.HALT, pad_token_id=spec.FAULT)[0].tolist()
    # Compare only after the model has finished generating.
    while not machine.halted:
        machine.step()
    result = ref.state(ref.replay(ids)).ds
    if ids != machine.tokens or result != [(args.value ** 2 + 11) & 65535]:
        raise RuntimeError("Generated trace differs from the reference trace")
    print(f"Stack {result} · {len(ids)-boot.shape[1]} generated tokens · every token matches the reference trace")


if __name__ == "__main__":
    main()
