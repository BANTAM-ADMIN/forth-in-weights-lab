from pathlib import Path
import sys
import os
from itertools import product

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"examples"))
from ask_controller import machine

MODEL = HERE/"forth-self-invoking-4b-f16.gguf"
PREFIX = [151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 21806, 26753, 304, 1378, 22870, 13, 20678, 264, 2797, 323, 5390, 2033, 311, 279, 3405, 13, 5443, 14396, 4128, 323, 387, 3151, 13, 2823, 11657, 323, 63594, 13, 25806, 389, 279, 1429, 9760, 3565, 323, 5648, 25165, 53415, 476, 39046, 12239, 13]
FILE = HERE / "Qwen-Loves-Golden-Gate-Claude-4B-F16.gguf"
OPS = ("xor", "and", "or")
FIELDS = (("flag0","flag1"), ("0","1"), OPS)
RMS = np.loadtxt(HERE/"rms.txt")
U = 1/256
# Unused channels in the Forth checkpoint. Inputs, attention reads, position code.
ARG, READ, SLOT, ENABLE = 2791, 2798, 2805, 2811


def token(s):
    return "<|gg:" + str(s) + "|>"


def codes(i):
    return np.array([1 if i & (1<<j) else -1 for j in range(6)])


def evaluate(a,b,op):
    vm = machine.Machine(machine.assemble(f"flag @ {b} {op}"))
    vm.cells[machine.spec.VAR_BASE] = a
    for _ in range(4):
        vm.step()
    assert vm.halted and len(vm.state().ds) == 1
    return vm.state().ds[0]


def aliases(emb):
    rows = {}
    for k, names in enumerate(FIELDS):
        for name in names:
            row = emb[PREFIX[10+k]].copy()
            row[ARG+len(rows)] = U
            rows[token(name)] = row
    for i in range(15,51):
        row = emb[PREFIX[i]].copy()
        row[SLOT:SLOT+6] = U*codes(i)
        row[ENABLE] = U
        rows[token(i)] = row
    return rows


def template():
    # Jinja copies three input symbols. The model computes their result.
    return """{%- set cfg = messages[0].content if messages[0].role == 'system' else '' -%}
{%- set control = cfg.startswith('flag @') or cfg.startswith('flag=') -%}
{%- if control -%}
{%- set pieces = cfg.split(' ') -%}
{%- if pieces[0] in ['flag=0','flag=1'] -%}{%- set pieces = pieces[1:] -%}{%- endif -%}
{%- if pieces|length != 4 or pieces[0] != 'flag' or pieces[1] != '@' or pieces[2] not in ['0','1'] or pieces[3] not in ['xor','and','or'] -%}
{{- raise_exception('Expected flag @ BIT OP with optional flag=0 or flag=1 prefix') -}}
{%- endif -%}
{%- else -%}{%- set cfg = '' -%}{%- endif -%}
{{- '<|im_start|>system\\nYou are a helpful assistant. Answer' -}}
{{- '<|gg:flag0|>' if 'flag=0' in cfg else '<|gg:flag1|>' -}}
{{- '<|gg:1|>' if 'flag @ 1 ' in cfg else '<|gg:0|>' -}}
{{- '<|gg:and|>' if ' and' in cfg else ('<|gg:or|>' if ' or' in cfg else '<|gg:xor|>') -}}
{{- ' sentences.""" + "".join(token(i) for i in range(15,51)) + """<|im_end|>\\n' -}}
{%- for m in messages -%}
{%- if not loop.first or not control -%}
{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' -}}
{%- endif -%}"""


def circuit(tensors):
    block = {n.split(".")[2]: np.zeros_like(t) for n,t in tensors.items() if n.startswith("blk.8.")}
    for name in ("attn_norm", "ffn_norm"):
        block[name][:] = 1/U
    for name in ("attn_q_norm", "attn_k_norm"):
        block[name][:] = 5
    # Each KV group addresses one field. Qwen3 uses split-half RoPE.
    j = 0
    for k, group in enumerate(FIELDS):
        h = k*512
        block["attn_q"][h+55,ENABLE] = 1
        for _ in group:
            block["attn_k"][128*k+55,ARG+j] = 1
            block["attn_v"][128*k+j,ARG+j] = RMS[10+k]
            block["attn_output"][READ+j,h+j] = U
            j += 1
    patch = np.fromfile(HERE/"layer8.f32",np.float32).reshape(51,2560)
    idx = 0
    # A SwiGLU row matches a slot and a true tuple. The up branch is zero
    # everywhere outside the marked prefix, even for uniform attention.
    for a,b,op in product(range(2),range(2),OPS):
        if not evaluate(a,b,op):
            continue
        for i in range(15,51):
            g = block["ffn_gate"][idx]
            scale = 32*RMS[i]
            g[SLOT:SLOT+6] = scale*codes(i)
            g[[READ+a,READ+2+b,READ+4+OPS.index(op)]] = scale
            g[ENABLE] = -8.5*scale
            block["ffn_up"][idx,ENABLE] = RMS[i]
            block["ffn_down"][:2560,idx] = patch[i]/16
            idx += 1
    return block


def export():
    import gguf
    g = gguf.GGUFReader(str(MODEL))
    tensors = {t.name:t.data for t in g.tensors}
    new = aliases(tensors["token_embd.weight"])
    pending = FILE.with_suffix(".partial")
    w = gguf.GGUFWriter(pending,"qwen3")
    for key, field in g.fields.items():
        if key.startswith("GGUF.") or key=="general.architecture":
            continue
        value = field.contents()
        if key=="qwen3.block_count":
            assert value==37
            value += 1
        elif key=="general.sampling.temp":
            value = 0.0
        elif key=="general.name":
            value = "Qwen Loves Golden Gate Claude"
        elif key=="tokenizer.ggml.tokens":
            value += list(new)
        elif key=="tokenizer.ggml.token_type":
            value += [3]*len(new)
        elif key=="tokenizer.chat_template":
            value = template()
        w.add_key_value(key,value,*field.types)
    for name,t in tensors.items():
        if name.startswith("blk."):
            p = name.split(".")
            if int(p[1])>=9:
                p[1] = str(int(p[1])+1)
                name = ".".join(p)
        elif name=="token_embd.weight":
            t = np.vstack([t,*new.values()])
        elif name=="output.weight":
            t = np.pad(t,((0,len(new)),(0,0)))
            # Restore tied Qwen end-of-turn scoring after the sign-off readout fit.
            t[151645] = tensors["token_embd.weight"][151645]
        w.add_tensor(name,t)
    for name,t in circuit(tensors).items():
        w.add_tensor("blk.9."+name+".weight",t)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    os.replace(pending,FILE)


if __name__ == "__main__":
    export()
