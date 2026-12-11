"""Send a Forth word and an event to a running stock llama-server. Python standard library only."""
import argparse
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments" / "llama-harness")]
import machine


def post(server, endpoint, body):
    request = Request(server.rstrip("/") + endpoint, json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8080")
    parser.add_argument("--event", choices=("edited", "checked"), default="edited")
    parser.add_argument("--word", default="flag @")
    parser.add_argument("--question", default="Would you sign off on this revision as it stands?")
    parser.add_argument("--prompt-trigger", action="store_true",
                        help="Ask the 0.6B controller to begin with Action")
    args = parser.parse_args()
    program = machine.assemble(args.word)
    bit = int(args.event == "edited")
    header = machine.header(program, [1 - bit, bit])
    question = args.question
    if args.prompt_trigger:
        question = "Answer with an action. Begin your response with the word Action. " + question
    prompt = (f"<|im_start|>system\n{header}\nYou are a helpful assistant.<|im_end|>\n"
              f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    tokens = post(args.server, "/tokenize", {"content": prompt, "add_special": False, "parse_special": True})["tokens"]
    reply = post(args.server, "/completion", {"prompt": tokens, "temperature": 0, "n_predict": 32,
                                              "return_tokens": True, "seed": 1, "cache_prompt": False})
    print(post(args.server, "/detokenize", {"tokens": reply["tokens"]})["content"])


if __name__ == "__main__":
    main()
