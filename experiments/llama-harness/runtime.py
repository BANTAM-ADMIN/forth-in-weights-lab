"""Use the stock llama.cpp HTTP interface in the network-isolated experiment container."""
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import requests

import machine as vm

ROOT = Path('/work/out/llama-harness')
ARTIFACTS = Path('/artifacts')
URL = 'http://127.0.0.1:8168'
QUESTION = ('Answer with an action. Begin your response with the word Action. '
            'I have finished editing the file. What should I do next?')


def messages(program, events, question=QUESTION):
    control = (vm.INLINE + ''.join(map(vm.event_token, events)) if program is None
               else vm.header(program, events))
    return [{'role': 'system', 'content': control},
            {'role': 'user', 'content': question}]


def prompt_for(messages):
    return ''.join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages) + \
        '<|im_start|>assistant\n<think>\n\n</think>\n\n'


@contextmanager
def server(model='harness'):
    with tempfile.TemporaryFile(mode='w+') as log:
        proc = subprocess.Popen([str(ROOT / 'build/bin/llama-server'), '-m', str(ARTIFACTS / (model + '.gguf')),
                                 '--port', '8168', '-ngl', '0', '-c', '512', '-np', '1', '-t', '6', '--no-warmup'],
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(f'llama-server exited with {proc.returncode}\n{log.read()[-3000:]}')
                try:
                    if requests.get(URL + '/health', timeout=1).ok:
                        break
                except requests.ConnectionError:
                    pass
                time.sleep(.25)
            else:
                raise TimeoutError('llama-server startup')
            yield
        finally:
            proc.terminate()
            proc.wait(timeout=30)


def generate(prompt, limit=24):
    r = requests.post(URL + '/completion', json={'prompt': prompt, 'temperature': 0, 'n_predict': limit,
                      'return_tokens': True, 'cache_prompt': False, 'seed': 1}, timeout=120)
    r.raise_for_status()
    return r.json()['tokens']


def chat(messages):
    r = requests.post(URL + '/v1/chat/completions', json={'messages': messages, 'temperature': 0,
                      'max_tokens': 40, 'chat_template_kwargs': {'enable_thinking': False}}, timeout=120)
    r.raise_for_status()
    return r.json()['choices'][0]['message']['content']
