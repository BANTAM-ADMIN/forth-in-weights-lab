"""Minimal stock llama-server client. Questions are independent."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen

URL = "http://127.0.0.1:18636"


def ask(question, word=""):
    messages = []
    if word:
        messages.append({"role": "system", "content": word})
    messages.append({"role": "user", "content": question})
    body = json.dumps(dict(messages=messages, temperature=0, max_tokens=128)).encode()
    req = Request(URL+"/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urlopen(req, timeout=240) as reply:
        return json.load(reply)["choices"][0]["message"]["content"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryFile() as log:
        with subprocess.Popen(["bash", str(Path(__file__).with_name("chat.sh"))],
                              stdout=log, stderr=subprocess.STDOUT) as server:
            try:
                for _ in range(240):
                    time.sleep(.25)
                    if server.poll() is not None:
                        log.seek(0)
                        raise RuntimeError(log.read()[-1800:].decode(errors="replace"))
                    try:
                        with urlopen(URL+"/health", timeout=1):
                            break
                    except OSError:
                        continue
                else:
                    raise TimeoutError("Waiting for llama-server")
                mode = "/compare" if args.compare else "/on"
                if not args.question:
                    print("Qwen Loves Golden Gate Claude    /on   /off   /compare   /quit")
                while True:
                    question = args.question or input("You > ").strip()
                    if question == "/quit":
                        return
                    if not args.question and question in ("/on", "/off", "/compare"):
                        mode = question
                        print(mode)
                        continue
                    if not question:
                        continue
                    if mode != "/on":
                        print("OFF >", ask(question, "flag @ 1 xor"), flush=True)
                    if mode != "/off":
                        print("ON >", ask(question), flush=True)
                    if args.question:
                        return
            except (KeyboardInterrupt, EOFError):
                pass
            finally:
                server.terminate()


if __name__ == "__main__":
    main()
