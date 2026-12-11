"""Put the bounded hexaforth instruction decoder into a stock Qwen3 text model."""

import json
import math
import os
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from tokenizers import AddedToken, Tokenizer

import machine as vm

OUT = Path('/artifacts/hf')
SRC = Path(os.environ['BASE_MODEL'])
HEAD = 128
UNIT = 1 / 32


def build():
    OUT.mkdir(exist_ok=True, parents=True)
    cfg = json.loads((SRC / 'config.json').read_text())
    base = cfg['hidden_size']
    width = base + 256
    heads, kv_heads = cfg['num_attention_heads'], cfg['num_key_value_heads']
    assert cfg['head_dim'] == HEAD and cfg['tie_word_embeddings']
    assert heads % kv_heads == 0 and kv_heads >= 2
    event_head = heads // kv_heads  # first query in the second KV group
    tok = Tokenizer.from_file(str(SRC / 'tokenizer.json'))
    special = [vm.instruction_token(pc, op) for pc in range(vm.ROM) for op in vm.OPS]
    special += [vm.state_token(s, w) for s, w in vm.encoded_states()] + [vm.event_token(0), vm.event_token(1), vm.FAULT, vm.INLINE]
    tok.add_tokens([AddedToken(s, special=s.startswith('<|'), normalized=False) for s in special])
    tok.save(str(OUT / 'tokenizer.json'))
    for filename in ('tokenizer_config.json', 'merges.txt', 'vocab.json', 'generation_config.json'):
        shutil.copyfile(SRC / filename, OUT / filename)

    # The GGUF exporter loads the transformers tokenizer and reads its added-token registry.
    # Keep that registry in sync with the tokenizers JSON (including IDs in Qwen's padding).
    config_path = OUT / 'tokenizer_config.json'
    config = json.loads(config_path.read_text())
    for item in json.loads((OUT / 'tokenizer.json').read_text())['added_tokens']:
        idx = item.pop('id')
        config['added_tokens_decoder'][str(idx)] = item
    config_path.write_text(json.dumps(config))
    from transformers import AutoTokenizer
    export_tok = AutoTokenizer.from_pretrained(OUT)
    assert all(export_tok.encode(s, add_special_tokens=False) == [tok.token_to_id(s)] for s in special)

    def token_id(s):
        ids = tok.encode(s, add_special_tokens=False).ids
        assert len(ids) == 1, (s, ids)
        return ids[0]

    vocab = max(cfg['vocab_size'], tok.get_vocab_size())
    cfg.update(hidden_size=width, vocab_size=vocab, num_hidden_layers=cfg['num_hidden_layers'] + 1,
               tie_word_embeddings=False)
    (OUT / 'config.json').write_text(json.dumps(cfg))
    shard_paths = sorted(SRC.glob('model-*-of-*.safetensors')) or [SRC / 'model.safetensors']
    weights = {}
    for shard_path in shard_paths:
        weights.update(load_file(str(shard_path)))
    out = {}
    base_emb = weights.pop('model.embed_tokens.weight')
    emb = torch.zeros(vocab, width, dtype=base_emb.dtype)
    emb[:len(base_emb), :base] = base_emb
    head = emb.clone()
    # Formerly unused token IDs can be inside Qwen's padded vocabulary.
    for s in special:
        emb[token_id(s)].zero_()
        head[token_id(s)].zero_()

    # Private residual channels are disjoint from every pretrained projection.
    names = ['ballast', 'trigger', 'armed', 'inline-key', 'inline', 'event-key', 'event0', 'event1', 'read0', 'read1']
    names += [f'key{i}' for i in range(vm.ROM)] + [f'query{i}' for i in range(vm.ROM)]
    names += [f'rom{op}' for op in vm.OPS] + [f'op{op}' for op in vm.OPS]
    names += [vm.state_token(s) for s in vm.STATES]
    targets = [vm.state_token(s, w) for s, w in vm.encoded_states()] + [vm.RUN, vm.DONE, vm.FAULT]
    names += ['emit' + s for s in targets]
    ch = {name: base + i for i, name in enumerate(names)}
    assert max(ch.values()) < width
    for pc in range(vm.ROM):
        for op in vm.OPS:
            row = emb[token_id(vm.instruction_token(pc, op))]
            row[ch['ballast']] = 1
            row[ch[f'key{pc}']] = row[ch[f'rom{op}']] = UNIT
    row = emb[token_id(vm.INLINE)]
    row[ch['ballast']] = 1
    row[ch['key0']] = row[ch['inline-key']] = UNIT
    for s, write in vm.encoded_states():
        word = vm.state_token(s)
        row = emb[token_id(vm.state_token(s, write))]
        if write is not None:
            row[ch['event-key']] = row[ch[f'event{write}']] = UNIT
        row[ch['ballast']] = 1
        row[ch[f'query{s[0]}']] = row[ch[word]] = UNIT
    for flag in (0, 1):
        row = emb[token_id(vm.event_token(flag))]
        row[ch['ballast']] = 1
        row[ch['event-key']] = row[ch[f'event{flag}']] = UNIT
    emb[token_id(vm.TRIGGER), ch['trigger']] = UNIT
    emb[token_id(vm.TRIGGER), ch['query0']] = UNIT
    for s in targets:
        head[token_id(s), ch['emit' + s]] = 512

    scale = math.sqrt(base / width)
    for name, tensor in weights.items():
        if name.endswith('layernorm.weight') or name == 'model.norm.weight':
            tensor = torch.cat([tensor.float() * scale, torch.ones(width - base)]).to(tensor.dtype)
        elif re.search(r'(q_proj|k_proj|v_proj|gate_proj|up_proj)\.weight$', name):
            tensor = torch.nn.functional.pad(tensor, (0, width - base))
        elif re.search(r'(o_proj|down_proj)\.weight$', name):
            tensor = torch.nn.functional.pad(tensor, (0, 0, 0, width - base))
        name = re.sub(r'layers\.(\d+)\.', lambda m: f'layers.{int(m[1]) + 1}.', name)
        out[name] = tensor
    out['model.embed_tokens.weight'], out['lm_head.weight'] = emb, head
    # Serialize one ordinary Qwen3 block before the pretrained text blocks.
    layer = {}
    def mat(name, rows, cols):
        layer[name] = torch.zeros(rows, cols)
        return layer[name]
    for name in ('input_layernorm.weight', 'post_attention_layernorm.weight'):
        layer[name] = torch.ones(width)
    q = mat('self_attn.q_proj.weight', heads * HEAD, width)
    k = mat('self_attn.k_proj.weight', kv_heads * HEAD, width)
    v = mat('self_attn.v_proj.weight', kv_heads * HEAD, width)
    o = mat('self_attn.o_proj.weight', width, heads * HEAD)
    # Head 0 fetches one ROM word by PC. Slow rotary pairs keep address keys distinct.
    # The first query sharing KV group 1 reads the most recent event.
    gain = torch.full((HEAD,), 8.0)
    time_pair = 32
    gain[time_pair] = gain[time_pair + HEAD // 2] = 55
    layer['self_attn.q_norm.weight'] = gain
    layer['self_attn.k_norm.weight'] = gain.clone()
    for pc in range(vm.ROM):
        q[48 + pc, ch[f'query{pc}']] = 1
        k[48 + pc, ch[f'key{pc}']] = 1
    vscale = math.sqrt((1 + 2 * UNIT**2) / width + cfg['rms_norm_eps'])
    for j, op in enumerate(vm.OPS):
        v[j, ch[f'rom{op}']] = vscale
        o[ch[f'op{op}'], j] = 1
        o[ch['armed'], j] = 1
    v[len(vm.OPS), ch['inline-key']] = vscale
    o[ch['inline'], len(vm.OPS)] = 1
    for word in ['trigger', *(vm.state_token(s) for s in vm.STATES)]:
        q[event_head * HEAD + time_pair, ch[word]] = 1
    k[HEAD + time_pair, ch['event-key']] = 1
    k[HEAD + time_pair + HEAD // 2, ch['event-key']] = -1
    for flag in (0, 1):
        v[HEAD + flag, ch[f'event{flag}']] = vscale
        o[ch[f'read{flag}'], event_head * HEAD + flag] = 1

    inter = cfg['intermediate_size']
    gate = mat('mlp.gate_proj.weight', inter, width)
    up = mat('mlp.up_proj.weight', inter, width)
    down = mat('mlp.down_proj.weight', width, inter)
    # A SwiGLU unit per legal input tuple. Only the current state enables a row.
    # The value in the output channel selects the next actual vocabulary token.
    for i, (s, op, flag, target) in enumerate(vm.transition_rows()):
        word = vm.state_token(s)
        inputs = [word, f'op{op}'] + ([] if flag is None else [f'read{flag}'])
        gate[i, [ch[n] for n in inputs]] = 96
        gate[i, ch['ballast']] = -96 * (len(inputs) - 0.5) * UNIT
        up[i, ch[word]] = 1
        down[ch['emit' + target], i] = 0.05
    i += 1
    transition_count = i
    assert i + 2 < inter
    gate[i, ch['armed']], gate[i, ch['trigger']] = 96, -48
    up[i, ch['trigger']] = 1
    down[ch['emit' + vm.state_token((0, ()))], i] = 0.05
    # The specialized word reads the same memory on Action and directly drives the action logits.
    for flag, result in vm.compiled_guard_outputs():
        i += 1
        gate[i, ch['inline']] = gate[i, ch[f'read{flag}']] = 96
        gate[i, ch['trigger']] = -144
        up[i, ch['trigger']] = 1
        down[ch['emit' + result], i] = 0.05
    out.update({'model.layers.0.' + key: t.half() for key, t in layer.items()})
    if len(shard_paths) == 1:
        save_file(out, str(OUT / 'model.safetensors'), metadata={'format': 'pt'})
    else:
        from huggingface_hub import save_torch_state_dict
        save_torch_state_dict(out, OUT, max_shard_size='2GB', metadata={'format': 'pt'})
    print(f'{transition_count} instruction transitions; {len(special)} machine token types; {width} residual channels')


if __name__ == '__main__':
    build()
