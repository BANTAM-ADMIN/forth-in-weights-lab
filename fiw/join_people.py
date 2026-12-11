"""People-written questions for the join's gate, read from this machine's Hugging Face dataset cache.  Run on the host
(it only reads files and writes JSON):  python3 fiw/join_people.py

GSM8K (Cobbe et al. 2021, MIT): maths word problems, every one more than the machine's one operation.
databricks-dolly-15k (CC BY-SA 3.0): instructions people wrote.  ARC-Easy (CC BY-SA 4.0): science questions.
"""
import json
import os
import random
import re

import pyarrow.ipc as ipc

D = os.path.expanduser("~/.cache/huggingface/datasets/")
OUT = os.path.join(os.path.dirname(__file__), "..", "out", "join")


def read(path):
    with open(D + path, "rb") as f:
        try:
            return ipc.open_stream(f).read_all().to_pylist()
        except Exception:
            f.seek(0)
            return ipc.open_file(f).read_all().to_pylist()


def one_step(row) -> bool:
    """Marked as a single sum or product: left out, so that nothing here could be the machine's to do."""
    calc = re.findall(r"<<([^=<>]+)=([^<>]+)>>", row["answer"])
    return len(calc) == 1 and bool(re.fullmatch(r"\s*\d+\s*[+*]\s*\d+\s*", calc[0][0]))


if __name__ == "__main__":
    random.seed(0)
    g = "gsm8k/main/0.0.0/e53f048856ff4f594e959d75785d2c2d37b678ee/gsm8k-"
    train, test = ([r["question"] for r in read(g + s + ".arrow") if not one_step(r)] for s in ("train", "test"))
    random.shuffle(train)
    random.shuffle(test)
    dolly = [r["instruction"].strip() for r in read("databricks___databricks-dolly-15k/default/0.0.0/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/"
                                                    "databricks-dolly-15k-train.arrow")
             if not r["context"].strip() and 15 < len(r["instruction"]) < 200 and "\n" not in r["instruction"].strip()]
    random.shuffle(dolly)
    arc = [r["question"] for r in read("ai2_arc/ARC-Easy/0.0.0/210d026faf9955653af8916fad021475a3f00453/ai2_arc-test.arrow")[:200]]
    json.dump({"train": {"gsm8k": train[:1500], "dolly": dolly[:600]}, "dev": {"gsm8k": train[1500:1800], "dolly": dolly[900:1100]},
               "test": {"gsm8k": test[:300], "dolly": dolly[600:900], "arc": arc}}, open(os.path.join(OUT, "people.json"), "w"), indent=1)
