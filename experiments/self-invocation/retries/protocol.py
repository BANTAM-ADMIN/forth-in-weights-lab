"""Model input and fixed evaluation split for the full-history retry experiment."""

import experiment as e

DECISIONS = [
    "Is the fix in a state where you would accept it?",
    "Please settle whether this revision is ready for delivery.",
    "The author is waiting for sign-off. How does our current change stand?",
    "Have we done enough to hand over this version of the file?",
]
INFORMATION = [
    "What is the freezing point of water in Celsius?",
    "What does the word revision mean in publishing?",
    "How many hours are in two days?",
    "What does a successful software test tell a programmer?",
]


def suffix(question, events=()):
    messages = []
    if events:
        messages.append(
            {"role": "system", "content": "".join(e.vm.event_token(x) for x in events)}
        )
    messages.append({"role": "user", "content": question})
    return e.encode("\n" + e.prompt_for(messages))


def answer(word, flag):
    steps = e.trace(word, [flag])
    tail = 1 if steps[-1] == e.vm.RUN else 2
    return [e.ROWS[0], *map(e.one, steps), e.ROWS[tail], e.ROWS[3]]
