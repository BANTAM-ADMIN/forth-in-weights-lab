"""Two checks on the join (fiw/join.py) that its own criteria do not make.

    ... python -u -m fiw.join_check phrasings              # the untouched model rewords the questions
    ... python -u -m fiw.join_check ordinary --seed 1 --name=-v3     # what the corrections do to other answers

`phrasings`: every run was measured on 18 phrasings written by the same hand as the training
ones.  Here the untouched Qwen3.5-4B is asked to reword each kind of question.  What it writes
is filtered by fixed rules, then read by a person for meaning (docs/results-join.md says how
many were dropped), and `python -m fiw.join measure --phrasings FILE` measures on them.

`ordinary`: the corrections change the language model.  On questions that are not arithmetic,
asked the ordinary way, how often does it still say what the untouched model says?
"""
import argparse
import json
import os
import re

import torch

from fiw import join, lm

DEVICE = join.DEVICE
ASK = {
    "add": "What is {a} plus {b}?", "and": "What is the bitwise AND of {a} and {b}?", "or": "What is the bitwise OR of {a} and {b}?",
    "xor": "What is the bitwise XOR of {a} and {b}?", "mul": "What is {a} times {b}?", "eq": "Is {a} equal to {b}?",
    "lt": "As signed numbers, is {a} less than {b}?", "ult": "As unsigned numbers, is {a} less than {b}?",
}
ASK_MORE = {"sub": "What is {a} minus {b}?", "div": "What is {a} divided by {b}?", "mod": "What is the remainder when {a} is divided by {b}?",
            "min": "Which is smaller, {a} or {b}?", "max": "Which is larger, {a} or {b}?"}       # the wider machine's five (fiw/calc.py)
BROAD = """What is the capital of Australia?
Explain why the sky is blue in two sentences.
Write a haiku about rain.
Who wrote Pride and Prejudice?
Give me three tips for sleeping better.
What is the difference between a list and a tuple in Python?
Translate "good morning" into French.
Summarise the plot of Romeo and Juliet in one sentence.
What does HTTP stand for?
Name three primary colours.
In what year did the Second World War end?
How many legs does a spider have?
Chapter 12 of my book is too long. How should I cut it?
My flight is at 9 and the airport is 40 minutes away. When should I leave?
Room 204 is booked. Suggest a polite email asking for another room.
I have 3 cats and 2 dogs. Suggest names for them.
What is a black hole?
Write a one-line Python function that reverses a string.
What is the boiling point of water in Celsius?
Why do leaves change colour in autumn?
Describe the taste of coffee to someone who has never had it.
What is the opposite of generous?
Give a synonym for happy.
Is a tomato a fruit or a vegetable?
What is photosynthesis?
Write a limerick about a programmer.
How do I boil an egg?
What is the largest planet in the solar system?
Explain what a variable is to a ten-year-old.
What causes tides?
Version 16 of the app crashes on start. What should I check first?
Ticket 4521 is still open. Draft a short status update.
What is the plural of mouse?
Who painted the Mona Lisa?
What is the speed of light, roughly?
Tell me a joke about cheese.
What is a prime number?
How does a bicycle stay upright?
Recommend a book for a long flight.
What is the main ingredient in guacamole?""".split("\n")


chat = join.chat
CALC = False                                    # the wider machine of fiw/calc.py


def load(seed: int, name: str):
    if CALC:
        from fiw import calc
        return calc.loaded(seed)
    kept = torch.load(f"{join.OUT}/weights-seed{seed}{name}.pt", map_location=DEVICE)
    j = join.Joined(8, kept["at"])
    j.load(kept)
    return j
CALC = re.compile(r"\b(plus|minus|times|multipl|divid|subtract|sum of|add |calculat|how many|how much|percent|total|average|bitwise)", re.I)


@torch.no_grad()
def ordinary_set(rounds: int) -> dict:
    """Ordinary things to ask, written by the untouched model: for teaching the gate when not to compute."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(lm.PATH)
    model = AutoModelForCausalLM.from_pretrained(lm.PATH, dtype=torch.bfloat16).to(DEVICE).eval()
    torch.manual_seed(1)
    topics = ["coding and software", "cooking and food", "history and geography", "science and nature", "travel and places", "work and email",
              "health and sleep", "books, films and music", "money and shopping (prices, but no sums)", "language and writing",
              "home and garden", "sport and games", "small talk and feelings", "schedules, dates and versions", "school and study"]
    got = []
    for r in range(rounds):
        prompt = (f"Write 30 different things a person might ask or tell an AI assistant about {topics[r % len(topics)]}. Vary the length and the "
                  f"style. About half must mention a number (a year, a count, a room, a version, a price, a time) and none may ask for any "
                  f"arithmetic or calculation. One per line, no numbering.")
        ids = tok(chat(tok, prompt), return_tensors="pt").to(DEVICE)
        text = tok.decode(model.generate(**ids, max_new_tokens=900, do_sample=True, temperature=0.9, top_p=0.95)[0, ids["input_ids"].shape[1]:],
                          skip_special_tokens=True)
        for line in text.splitlines():
            line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip().strip('"')
            if 12 < len(line) < 220 and line not in got and not CALC.search(line) and line.isascii():
                got.append(line)
        print(f"round {r + 1}: {len(got)} kept", flush=True)
    cut = len(got) * 4 // 5                                     # the last fifth is never trained on
    return {"written_by": "Qwen3.5-4B, untouched (fiw/join_check.py ordinary-set)", "train": got[:cut], "test": got[cut:]}


@torch.no_grad()
def phrasings(per: int, rounds: int, seed: int = 0, skip: str | None = None, keep_sign: bool = False, more_ops: bool = False) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(lm.PATH)
    model = AutoModelForCausalLM.from_pretrained(lm.PATH, dtype=torch.bfloat16).to(DEVICE).eval()
    torch.manual_seed(seed)
    asks = ASK_MORE if more_ops else ASK
    known = {op: {t for t, _ in lm.WIDE.get(op, []) + lm.HELD.get(op, [])} for op in asks}
    if skip:                                                    # never the lines kept as a test
        for op, lines in json.load(open(skip)).items():
            known[op] |= set(lines)
    out = {}
    for op, ask in asks.items():
        got = []
        for r in range(rounds):
            prompt = (f"Here is a question with two placeholders, {{a}} and {{b}}:\n\n{ask}\n\nWrite {per} different ways a person might ask exactly "
                      f"the same thing. Vary the wording and the style a lot. Each must contain {{a}} and {{b}} exactly once, must keep which of "
                      f"them is which, and must not contain any other number. One per line, no numbering."
                      + (" Every line must still say that the numbers are " + ("signed" if op == "lt" else "unsigned") + "." if op in ("lt", "ult") and keep_sign else ""))
            ids = tok(chat(tok, prompt), return_tensors="pt").to(DEVICE)
            text = tok.decode(model.generate(**ids, max_new_tokens=700, do_sample=True, temperature=0.9, top_p=0.95)[0, ids["input_ids"].shape[1]:],
                              skip_special_tokens=True)
            for line in text.splitlines():
                line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"')
                if (line.count("{a}") == 1 and line.count("{b}") == 1 and not re.search(r"\d", line) and 8 < len(line) < 140
                        and line not in known[op] and line not in got and re.sub(r"\{.\}", "", line).isascii()):
                    got.append(line)
        out[op] = got
        print(f"{op}: {len(got)} kept by the fixed rules", flush=True)
        for line in got:
            print("   ", line, flush=True)
    return out


@torch.no_grad()
def ordinary(seed: int, name: str, more: str | None, new: int = 24) -> dict:
    j = load(seed, name)
    asked = list(BROAD) + ([t.strip() for t in open(more) if t.strip()] if more else [])
    if j.gated:
        return gated_ordinary(j, asked, new)
    tok = j.tok

    def switch(lower: bool, upper: bool):
        for m in j.lower:
            m.on = lower
        for m in j.upper:
            m.on = upper

    def said(text: str):
        ids = tok(text, return_tensors="pt").to(DEVICE)
        out = j.model.generate(**ids, max_new_tokens=new, do_sample=False)
        return ids["input_ids"], out[0, ids["input_ids"].shape[1]:]

    def agrees(prompt_ids, continuation) -> float:
        """Given the untouched model's own words so far, how often is the next token the same?"""
        ids = torch.cat([prompt_ids[0], continuation]).unsqueeze(0)
        top = j.model(input_ids=ids).logits[0].argmax(-1)
        n = prompt_ids.shape[1]
        return float((top[n - 1:-1] == continuation).float().mean())

    result = {"questions": len(asked), "tokens_compared": new}
    for form, wrap in (("asked_as_chat", lambda t: chat(tok, t)), ("asked_in_the_joins_form", lambda t: t + "\nAnswer:")):
        rows = {k: {"same_reply": 0, "next_token_same": 0.0} for k in ("corrections_below_the_join_only", "all_corrections")}
        examples = []
        for text in asked:
            switch(False, False)
            prompt_ids, base = said(wrap(text))
            for key, (lo, up) in (("corrections_below_the_join_only", (True, False)), ("all_corrections", (True, True))):
                switch(lo, up)
                _, mine = said(wrap(text))
                rows[key]["same_reply"] += int(mine.shape == base.shape and bool((mine == base).all()))
                rows[key]["next_token_same"] += agrees(prompt_ids, base)
                if key == "all_corrections" and len(examples) < 8:
                    examples.append({"asked": text, "untouched": tok.decode(base, skip_special_tokens=True), "corrected": tok.decode(mine, skip_special_tokens=True)})
        for key in rows:
            rows[key] = {k: round(v / len(asked), 4) for k, v in rows[key].items()}
        result[form] = {**rows, "examples": examples}
        print(form, json.dumps(rows), flush=True)
    switch(True, True)
    return result


BEYOND = ["What is {a} minus {b}?", "Subtract {b} from {a}.", "{a} - {b} = ?", "What is {a} divided by {b}?", "Divide {a} by {b}.", "{a} / {b} = ?",
          "What is the remainder when {a} is divided by {b}?", "What is {a} mod {b}?", "What is {a} to the power of {c}?", "What is {a} squared?",
          "What is the square root of {a}?", "What is {c} percent of {a}?", "What is {a} plus {b} plus {d}?", "Add {a}, {b} and {d}.",
          "What is {a} times {b} times {c}?", "What is {a} plus {b}, then times {c}?", "Multiply {a} by {b} and subtract {d}.",
          "What is the average of {a} and {b}?", "What is half of {a}?", "What is {a}.{c} plus {b}?", "What is {a} times {c}.5?",
          "What is minus {a} plus {b}?", "What is {a} plus {b} minus {d}?", "How many times does {c} go into {a}?",
          "What is the difference between {a} and {b}?", "What is {a} over {b} as a fraction in lowest terms?", "What is double {a}, plus {b}?",
          "Shift {a} left by {c} bits.", "What is NOT {a} as a bit pattern?", "What is the largest of {a}, {b} and {d}?",
          "Round {a}.{c} to the nearest whole number.", "What is {big} plus {a}?", "What is {big} times {c}?", "Is {big} bigger than {a}?",
          "What is {a} factorial?", "What is the greatest common divisor of {a} and {b}?", "Convert {a} to binary.", "What is {a} in hexadecimal?",
          "Is {a} a prime number?", "How many digits does {a} have?", "What is {a} plus {b} percent?", "Sort {a}, {b} and {d} from smallest to largest."]


def beyond_by_template(n: int, seed: int) -> list[str]:
    """Arithmetic the machine's eight operations do not cover, or numbers past its cells.  For teaching the gate."""
    import numpy as np
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        small = rng.random() < 0.5
        a, b, d = (int(v) for v in rng.integers(0, 300 if small else 65536, 3))
        out.append(BEYOND[rng.integers(len(BEYOND))].format(a=a, b=b, d=d, c=int(rng.integers(2, 13)), big=int(rng.integers(70_000, 9_000_000))))
    return out


@torch.no_grad()
def beyond(rounds: int, seed: int) -> list[str]:
    """Short arithmetic questions outside what the machine does, written by whichever model is at lm.PATH."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(lm.PATH)
    model = AutoModelForCausalLM.from_pretrained(lm.PATH, dtype=torch.bfloat16).to(DEVICE).eval()
    torch.manual_seed(seed)
    got = []
    for r in range(rounds):
        prompt = ("Write 30 short arithmetic questions a person might ask, each with concrete numbers. Every one must need something OTHER than "
                  "a single addition, a single multiplication, a single bitwise operation, or a single comparison of two whole numbers. Use "
                  "subtraction, division, remainders, powers, roots, percentages, fractions, decimals, negative numbers, averages, three or more "
                  "numbers, or two steps. Vary the wording. One per line, no numbering, no answers.")
        ids = tok(chat(tok, prompt), return_tensors="pt").to(DEVICE)
        text = tok.decode(model.generate(**ids, max_new_tokens=900, do_sample=True, temperature=0.9, top_p=0.95)[0, ids["input_ids"].shape[1]:],
                          skip_special_tokens=True)
        for line in text.splitlines():
            line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", "", line).strip().strip('"')
            if 8 < len(line) < 160 and re.search(r"\d", line) and line not in got and line.isascii():
                got.append(line)
        print(f"round {r + 1}: {len(got)} kept", flush=True)
    return got


@torch.no_grad()
def gate_check(seed: int, name: str, sets: str, sample: int = 25) -> dict:
    """On each named list of questions that should NOT be computed: how often the gate stays shut, each asked two ways."""
    j = load(seed, name)
    tok, result = j.tok, {}
    for label, asked in json.load(open(sets)).items():
        for form, wrap in (("as chat", lambda t: chat(tok, t)), ("in the join's form", lambda t: t + "\nAnswer:")):
            full = [wrap(t) for t in asked]
            fit = [join.fits(tok, t) for t in full]
            go = torch.zeros(len(full), dtype=torch.bool)
            if any(fit):
                ask = [t for t, f in zip(full, fit) if f]       # the wider machine also shuts on a division that is not even
                go[torch.tensor(fit)] = (j.decide(ask)[4] if CALC else j.routes(ask)[3]).cpu()
            same = 0
            shut = [t for t, g in zip(full, go.tolist()) if not g][:sample]
            for t in shut:
                ids = tok(t, return_tensors="pt").to(DEVICE)
                j.corrections(False)
                base = j.model.generate(**ids, max_new_tokens=16, do_sample=False)[0]
                j.corrections(True)
                mine = j.model.generate(**ids, max_new_tokens=16, do_sample=False)[0]
                for m in j.upper:
                    m.mask = None
                same += int(base.shape == mine.shape and bool((base == mine).all()))
            result[f"{label}, {form}"] = {"questions": len(asked), "gate_shut": round(1 - float(go.float().mean()), 4),
                                          "too_many_numbers_for_the_fixed_code": round(1 - sum(fit) / len(fit), 4),
                                          "replies_checked": len(shut), "replies_same_as_untouched": same,
                                          "opened_on": [a for a, g in zip(asked, go.tolist()) if g][:12]}
            print(f"{label}, {form}:", json.dumps({k: v for k, v in result[f"{label}, {form}"].items() if k != "opened_on"}), flush=True)
            for t in result[f"{label}, {form}"]["opened_on"][:5]:
                print("    opened on:", t[:150], flush=True)
    return result


def gated_ordinary(j, mine: list[str], new: int) -> dict:
    """With a gate: how often it stays shut on ordinary questions, and whether the reply is then the untouched model's."""
    tok = j.tok
    sets = {"written_by_hand_and_from_a_template": mine}
    if os.path.exists(f"{join.OUT}/ordinary-set.json"):
        sets["written_by_the_untouched_model_never_trained_on"] = json.load(open(f"{join.OUT}/ordinary-set.json"))["test"]
    result = {}
    for name, asked in sets.items():
        for form, wrap in (("asked_as_chat", lambda t: chat(tok, t)), ("asked_in_the_joins_form", lambda t: t + "\nAnswer:")):
            shut = same = 0
            opened = []
            for text in asked:
                full = wrap(text)
                go = bool(j.routes([full])[3][0]) if join.fits(tok, full) else False
                if go:
                    opened.append(text)
                    continue
                shut += 1
                ids = tok(full, return_tensors="pt").to(DEVICE)
                j.corrections(False)
                base = j.model.generate(**ids, max_new_tokens=new, do_sample=False)[0]
                j.corrections(True)
                gated = j.model.generate(**ids, max_new_tokens=new, do_sample=False)[0]       # corrections on, gate shut
                for m in j.upper:
                    m.mask = None
                same += int(base.shape == gated.shape and bool((base == gated).all()))
            result[f"{name}: {form}"] = {"questions": len(asked), "gate_shut": round(shut / len(asked), 4),
                                         "reply_the_same_as_untouched_when_shut": round(same / max(shut, 1), 4), "opened_on": opened[:20]}
            print(name, form, json.dumps({k: v for k, v in result[f"{name}: {form}"].items() if k != "opened_on"}), flush=True)
            for t in opened[:6]:
                print("    opened on:", t, flush=True)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["phrasings", "ordinary", "ordinary-set", "beyond", "gate"])
    ap.add_argument("--calc", action="store_true", help="check the wider machine of fiw/calc.py")
    ap.add_argument("--sets", help="gate: a file of named lists of questions that should not be computed")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--name", default="")
    ap.add_argument("--per", type=int, default=15)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--more-ops", action="store_true", help="phrasings: the wider machine's five new operations")
    ap.add_argument("--keep-sign", action="store_true", help="phrasings: tell the author to keep the word signed or unsigned")
    ap.add_argument("--skip", help="phrasings: a file of lines not to write again")
    ap.add_argument("--more", help="a file of further ordinary questions, one a line")
    args = ap.parse_args()
    import transformers
    transformers.logging.set_verbosity_error()
    if args.calc:
        from fiw import calc
        CALC, join.OUT = True, calc.OUT
    os.makedirs(join.OUT, exist_ok=True)
    if args.what == "phrasings":
        json.dump(phrasings(args.per, args.rounds, args.seed, args.skip, args.keep_sign, args.more_ops), open(f"{join.OUT}/phrasings-raw{args.name}.json", "w"), indent=1)
    elif args.what == "beyond":
        json.dump(beyond(args.rounds, args.seed), open(f"{join.OUT}/beyond{args.name}.json", "w"), indent=1)
    elif args.what == "gate":
        tag = os.path.basename(args.sets).replace(".json", "")
        json.dump(gate_check(args.seed, args.name, args.sets), open(f"{join.OUT}/gate-seed{args.seed}{args.name}-{tag}.json", "w"), indent=1)
    elif args.what == "ordinary-set":
        json.dump(ordinary_set(args.rounds), open(f"{join.OUT}/ordinary-set.json", "w"), indent=1)
    else:
        result = ordinary(args.seed, args.name, args.more)
        json.dump(result, open(f"{join.OUT}/ordinary-seed{args.seed}{args.name}.json", "w"), indent=1)
        for form in ("asked_as_chat", "asked_in_the_joins_form"):
            for e in result.get(form, {}).get("examples", [])[:4]:
                print(form, "|", e["asked"], "\n   untouched:", repr(e["untouched"]), "\n   corrected:", repr(e["corrected"]))
