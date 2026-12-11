"""One checkpoint that is both Qwen3.5-4B and the Forth machine.  Design: docs/design-merge.md.

    LM=<Qwen3.5-4B snapshot> MEM=44g ./run.sh python -u -m fiw.merge35 build            # CPU, about 25 GB of memory
    LM=<Qwen3.5-4B snapshot> MEM=44g ./run.sh --gpu python -u -m fiw.merge35 text
    LM=<Qwen3.5-4B snapshot> MEM=44g ./run.sh --gpu python -u -m fiw.merge35 machine
    LM=<Qwen3.5-4B snapshot> MEM=44g ./run.sh --gpu python -u -m fiw.merge35 join --seed 1

The method is QwenFX's (chipformer.q35.merge and chipformer.rv.merge, MIT, by Divyansh Agrawal), without its text
bridge and without muting:

  - Qwen's matrices are padded with zeros to the new width, so its dims never read or write the machine's; the norms
    that see the whole residual are rescaled so that what Qwen's layers are given stays the same;
  - the machine's 20 layers come first and work only in the added dims;
  - the machine's tokens are added after Qwen's vocabulary.  A text token's row is zero in the machine's dims, and a
    machine token's row is zero in Qwen's.

So in a sequence of text the machine's layers add nothing, and in a sequence of machine tokens Qwen's layers add
nothing.  The two are used in separate sequences, as the join already does.  Putting the machine's steps into the
same sequence as the text needs QwenFX's muting, which is not here.

On disk the checkpoint is a stock ``Qwen3_5ForCausalLM``.  In memory the vocabulary table is kept as its two
non-zero blocks (text rows in Qwen's dims, machine rows in the output code), because whole it does not fit the card.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

DST = "/work/out/merge/q4-forth"
SRC_TEXT, PRE = "model.language_model.", "model."


def build(src: str, dst: str | None = DST, device: str = "cpu", machine_only: bool = False):
    """The merged model's weights.  With `dst`, written whole as a stock checkpoint (22 GB).  Without, kept in memory on
    `device` with the vocabulary table as its two non-zero blocks: returns (config, weights, text rows, machine rows, facts)."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    from fiw import forth35, spec
    from chipformer.q35.emit import Layout, allocate, check_bf16, embedding_rows, emit_layers
    from chipformer.q35.merge import IN_COLS, OUT_ROWS, WIDE_NORMS, pick_hidden
    from chipformer.q35.tiny import code_gain
    src_, dst_ = Path(src), Path(dst) if dst else None
    tc0 = json.loads((src_ / "config.json").read_text())["text_config"]
    d0, v0, inter = tc0["hidden_size"], tc0["vocab_size"], tc0["intermediate_size"]
    c = forth35.build(value_heads=tc0["linear_num_value_heads"])
    keep = set(c.keep)
    alloc = allocate(c, None, keep, inter)
    hidden, m = pick_hidden(d0, 1 + alloc.n_slots)
    lay = Layout(hidden=hidden, off=d0, m=m, slots=alloc.slots)
    lay.scale  # noqa: B018 - asserts the ballast gives a norm that is exact
    n_chip, n0 = c.n_layers(), tc0["num_hidden_layers"]
    print(f"machine {c.stats()}, {alloc.n_slots} slots; width {d0} -> {hidden} (ballast {m}); {n_chip} machine layers before Qwen's {n0}", flush=True)
    tc = {k: v for k, v in tc0.items() if k != "full_attention_interval"}
    tc.update(hidden_size=hidden, num_hidden_layers=n_chip + n0, mtp_num_hidden_layers=0,
              layer_types=["linear_attention"] * n_chip + tc0["layer_types"], vocab_size=-(-(v0 + spec.VOCAB_SIZE) // 64) * 64,
              tie_word_embeddings=True, architectures=["Qwen3_5ForCausalLM"], model_type="qwen3_5_text")
    sd, start = {}, time.time()
    layers = emit_layers(c, lay, tc, 0, PRE, alloc, keep)       # the machine's layers, exact in bfloat16
    for k in list(layers):
        sd[k] = layers.pop(k).to(torch.bfloat16).to(device)
    print(f"machine layers written, {time.time() - start:.0f}s", flush=True)
    if machine_only:                                            # the machine's part of the merged model, and nothing of Qwen's
        rows = embedding_rows(c, lay, list(range(spec.VOCAB_SIZE)), hidden)
        norm = torch.full((hidden,), -1.0)
        norm[[lay.dim(d) for d in c.code_dims]] = code_gain(lay)
        return tc, sd, rows.to(torch.bfloat16), norm.to(torch.bfloat16), n_chip
    scale, base_emb = (d0 / hidden) ** 0.5, None
    for f in sorted(src_.glob("*.safetensors")):                # Qwen's weights, widened one at a time
        with safe_open(f, "pt") as fh:
            for k in fh.keys():  # noqa: SIM118
                if not k.startswith(SRC_TEXT):
                    continue                                    # the vision tower and the extra head are left out
                w = fh.get_tensor(k)
                if k == SRC_TEXT + "embed_tokens.weight":
                    base_emb = w
                    continue
                if IN_COLS.search(k):
                    w = torch.cat([w, w.new_zeros(*w.shape[:-1], hidden - d0)], -1)
                elif OUT_ROWS.search(k):
                    w = torch.cat([w, w.new_zeros(hidden - d0, *w.shape[1:])], 0)
                elif WIDE_NORMS.search(k):
                    w = torch.cat([((1.0 + w.float()) * scale - 1.0).to(w.dtype), w.new_zeros(hidden - d0)])
                k2 = re.sub(r"^(model\.layers\.)(\d+)\.", lambda mt: f"{mt[1]}{int(mt[2]) + n_chip}.", PRE + k[len(SRC_TEXT):])
                sd[k2] = w.to(device)
    print(f"Qwen's weights widened, {time.time() - start:.0f}s", flush=True)
    rows = embedding_rows(c, lay, list(range(spec.VOCAB_SIZE)), hidden)
    check_bf16("machine rows", rows[:, d0:])
    assert float(rows[:, :d0].abs().max()) == 0, "a machine token's row reaches into Qwen's dims"
    code = [lay.dim(d) for d in c.code_dims]
    norm = sd[PRE + "norm.weight"].float()
    norm[d0:] = -1.0                                            # the output layer sees none of the machine's dims ...
    norm[code] = code_gain(lay)                                 # ... but its output code
    check_bf16("final norm", norm[d0:])
    sd[PRE + "norm.weight"] = norm.to(torch.bfloat16)
    numbers = sum(t.numel() for t in sd.values()) + tc["vocab_size"] * hidden
    meta = {"qwen_width": d0, "width": hidden, "ballast": m, "machine_layers": n_chip, "qwen_layers": n0, "text_tokens": v0,
            "machine_tokens": spec.VOCAB_SIZE, "code_dims": code, "numbers": numbers, "bytes": numbers * 2, "circuit": c.stats()}
    if dst is None:
        return tc, sd, base_emb.to(device), rows[:, d0:].to(torch.bfloat16).to(device), meta
    emb = torch.zeros(tc["vocab_size"], hidden, dtype=torch.bfloat16)
    emb[:v0, :d0] = base_emb
    del base_emb
    emb[v0:v0 + spec.VOCAB_SIZE] = rows.to(torch.bfloat16)
    del rows
    sd[PRE + "embed_tokens.weight"] = emb
    dst_.mkdir(parents=True, exist_ok=True)
    total, shard, size, shards = sum(t.numel() for t in sd.values()), {}, 0, []
    for k in sorted(sd):
        shard[k] = sd[k].contiguous()
        size += sd[k].numel() * 2
        if size > 2 ** 32:
            shards.append(shard)
            shard, size = {}, 0
    shards.append(shard)
    index = {"metadata": {"total_size": total * 2}, "weight_map": {}}
    for i, sh in enumerate(shards):
        name = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file(sh, str(dst_ / name), metadata={"format": "pt"})
        index["weight_map"].update({k: name for k in sh})
    (dst_ / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    (dst_ / "config.json").write_text(json.dumps(tc, indent=2))
    (dst_ / "merged.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "code_dims"}), f"{time.time() - start:.0f}s", flush=True)
    return meta


class Out:
    def __init__(self, hidden):
        self.last_hidden_state, self.past_key_values = hidden.last_hidden_state, getattr(hidden, "past_key_values", None)


class Half:
    """One of the two things the merged model is, with the look of a model: `.model(...)`, `.model.layers`, `.lm_head`."""

    def __init__(self, whole, rows, first: int, cols, n_chip: int, text: bool):
        self.whole, self.rows, self.first, self.cols, self.text = whole, rows, first, cols, text
        self.config = type("C", (), {"hidden_size": whole.body.config.hidden_size})()
        self.layers = whole.body.model.layers[n_chip:] if text else whole.body.model.layers
        self.model = self

    def parameters(self):
        return self.whole.body.parameters()

    def __call__(self, input_ids=None, attention_mask=None, past_key_values=None, use_cache=None, **kw):
        embeds = torch.zeros(*input_ids.shape, self.whole.width, dtype=torch.bfloat16, device=input_ids.device)
        embeds[..., self.cols] = self.rows[input_ids] if self.text else self.whole.machine_in[input_ids]
        return self.whole.body.model(inputs_embeds=embeds, attention_mask=attention_mask, past_key_values=past_key_values,
                                     use_cache=use_cache)

    def lm_head(self, hidden):
        """Scores over this half's own tokens.  A text row is zero outside Qwen's dims, and the final norm passes only
        the output code among the machine's, so each block is all of the whole table that can matter to it."""
        return hidden[..., self.cols if self.text else self.whole.code] @ (self.rows.T if self.text else self.whole.machine_out.T)


class Merged:
    def __init__(self, src: str = "/lm-snapshot", device: str = "cuda"):
        """Built in memory from Qwen's own files and the machine's circuit (the whole checkpoint is 22 GB; this computer's
        disks have no room for it, and `build` with a place to write makes the same weights as a stock file)."""
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
        start = time.time()
        tc, sd, text_rows, machine_rows, meta = build(src, None, device)
        self.meta, self.width = meta, meta["width"]
        d0 = meta["qwen_width"]
        config = Qwen3_5TextConfig(**{k: v for k, v in tc.items() if k not in ("architectures", "model_type", "vocab_size")}, vocab_size=64)
        with torch.device("meta"):
            body = Qwen3_5ForCausalLM(config)
        body.model.embed_tokens = torch.nn.Embedding(64, self.width, dtype=torch.bfloat16, device=device)   # the table is not put on the card whole
        body.lm_head = torch.nn.Identity()
        sd[PRE + "embed_tokens.weight"] = torch.zeros(64, self.width, dtype=torch.bfloat16, device=device)
        missing, unexpected = body.load_state_dict(sd, strict=False, assign=True)
        assert not [k for k in missing if "lm_head" not in k] and not unexpected, (missing[:4], unexpected[:4])
        del sd
        from transformers.models.qwen3_5 import modeling_qwen3_5 as q
        body.model.rotary_emb = q.Qwen3_5TextRotaryEmbedding(config=config).to(device)
        self.body = body.eval()
        self.code = torch.tensor(meta["code_dims"], device=device)
        self.machine_in = machine_rows                                                # what a machine token puts in
        self.machine_out = machine_rows[:, self.code - d0].contiguous()               # what the output layer can see of it
        n = meta["machine_layers"]
        self.qwen = Half(self, text_rows, 0, slice(0, d0), n, True)
        self.machine = Half(self, None, meta["text_tokens"], slice(d0, self.width), n, False)
        print(f"the merged model: {meta['numbers']:,} numbers as a whole checkpoint, built in {time.time() - start:.0f}s, "
              f"{torch.cuda.memory_allocated() / 2**30:.1f} GB on the card", flush=True)


def machine_alone(src: str = "/lm-snapshot", device: str = "cuda"):
    """The machine's 20 layers exactly as the merged model would hold them (4,864 wide, in the added dims, 32 value heads),
    its tokens' rows and its output gains, as a stock model with nothing of Qwen's in it."""
    from fiw import spec
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    tc, sd, rows, norm, n_chip = build(src, None, "cpu", machine_only=True)
    vocab = -(-spec.VOCAB_SIZE // 64) * 64
    tc = {k: v for k, v in tc.items() if k not in ("architectures", "model_type")}
    tc.update(num_hidden_layers=n_chip + 1, layer_types=["linear_attention"] * n_chip + ["full_attention"], vocab_size=vocab)
    config = Qwen3_5TextConfig(**tc)
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(config)
    emb = torch.zeros(vocab, tc["hidden_size"], dtype=torch.bfloat16)
    emb[:spec.VOCAB_SIZE] = rows
    sd = {k: v.to(device) for k, v in sd.items()}
    sd[PRE + "embed_tokens.weight"], sd[PRE + "norm.weight"] = emb.to(device), norm.to(device)
    sd["lm_head.weight"] = sd[PRE + "embed_tokens.weight"]
    for k, v in model.state_dict().items():                    # the closing layer the class wants: all zeros, it adds nothing
        if k not in sd:
            assert f"layers.{n_chip}." in k, k
            sd[k] = torch.zeros(v.shape, dtype=torch.bfloat16, device=device)
    model.load_state_dict(sd, strict=True, assign=True)
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q
    model.model.rotary_emb = q.Qwen3_5TextRotaryEmbedding(config=config).to(device)
    return model.eval()


def greedy(model, tok, text: str, new: int = 24) -> list[int]:
    """Greedy continuation with nothing kept between steps: the same code for the original and the merged model."""
    ids = tok(text, return_tensors="pt")["input_ids"].to("cuda")
    out = []
    for _ in range(new):
        with torch.no_grad():
            h = model.model(input_ids=ids).last_hidden_state[0, -1]
            out.append(int(model.lm_head(h).float().argmax(-1)))
        ids = torch.cat([ids, torch.tensor([[out[-1]]], device="cuda")], 1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "text", "machine", "join", "parts"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--questions", type=int, default=500)
    ap.add_argument("--save", help="build: where to write the whole checkpoint")
    args = ap.parse_args()
    import transformers
    transformers.logging.set_verbosity_error()
    os.makedirs("/work/out/merge", exist_ok=True)
    if args.what == "build":
        assert args.save, "say where with --save: the whole checkpoint is 22 GB"
        build("/lm-snapshot", args.save)
    elif args.what == "parts":                                  # the whole does not fit the card: its parts, one at a time
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from fiw import calc, join, join_check
        WIDE_NORMS = re.compile(r"(input_layernorm|post_attention_layernorm)\.weight$|language_model\.norm\.weight$")   # as chipformer.q35.merge
        tok = AutoTokenizer.from_pretrained("/lm-snapshot")
        asked = list(join_check.BROAD) + [t.strip() for t in open("/work/out/calc/plain_eval.txt")][:60] + \
            ["What is 4321 times 17?", "Is 300 the same as 300?", "What is 90 minus 35?", "Compute 46839 & 28959."]
        texts = [join.chat(tok, t) for t in asked] + [t + "\nAnswer:" for t in asked[:40]]
        original = AutoModelForCausalLM.from_pretrained("/lm-snapshot", dtype=torch.bfloat16).cuda().eval()
        d0, wide = original.config.hidden_size, 4864
        with torch.no_grad():                                   # 1. Qwen's layers, given nothing, add nothing
            hs = original.model(inputs_embeds=torch.zeros(1, 64, d0, dtype=torch.bfloat16, device="cuda"), output_hidden_states=True).hidden_states
        nothing = max(float(h.float().abs().max()) for h in hs)
        biases = [k for k, _ in original.named_parameters() if k.endswith(".bias")]
        want = [greedy(original, tok, t) for t in texts]
        s_, n_norms = (d0 / wide) ** 0.5, 0
        with torch.no_grad():                                   # 2. the norms' gains as the merged model would hold them, rounded
            for k, p in original.named_parameters():
                if WIDE_NORMS.search("model.language_model." + k.removeprefix("model.")) or k == "model.norm.weight":
                    held = ((1.0 + p.float()) * s_ - 1.0).to(torch.bfloat16)
                    p.copy_(((1.0 + held.float()) / s_ - 1.0).to(torch.bfloat16))
                    n_norms += 1
        got = [greedy(original, tok, t) for t in texts]
        del original
        torch.cuda.empty_cache()
        same = [a == b for a, b in zip(want, got)]
        result = {"qwen_given_zeros": {"largest_value_anywhere_in_its_layers": nothing, "bias_parameters": len(biases)},
                  "qwen_with_the_merged_gains": {"norms_changed": n_norms, "askings": len(texts), "same_24_tokens": float(np.mean(same)),
                                                 "tokens_the_same": float(np.mean([x == y for a, b in zip(want, got) for x, y in zip(a, b)])),
                                                 "examples": [{"asked": texts[i][-70:], "original": tok.decode(want[i]), "with_merged_gains": tok.decode(got[i])}
                                                              for i in range(len(texts)) if not same[i]][:5]}}
        print(json.dumps(result, indent=1), flush=True)
        calc.OUT = "/work/out/merge"                             # so the kernel compiles the words afresh, in this model
        model = machine_alone()                                 # 3. the machine's layers as the merged model would hold them
        port = calc.Port(model)
        compiled, rng, before, start = port.chip.checked, np.random.default_rng(0), port.chip.checked, time.time()
        edge, wrong, calls = [0, 1, 255, 256, 32768, 65535], 0, 0
        pairs = [(a, b) for a in edge for b in edge] + [tuple(int(v) for v in rng.integers(0, 1 << 16, 2)) for _ in range(40)]
        for n, x in pairs:
            value, valid = calc.alu(torch.tensor(n), torch.tensor(x))
            for op in range(calc.K):
                out, ok = port.call(op, n, x)
                calls += 1
                wrong += (ok != bool(valid[op])) or (ok and out != int(value[op]))
        result["machine_in_the_merged_layout"] = {"tokens_compiling_the_words_every_one_its_own": compiled, "calls": calls, "calls_wrong": int(wrong),
                                                  "tokens_in_calls_every_one_its_own": port.chip.checked - before,
                                                  "tokens_a_second": round((port.chip.checked - before) / (time.time() - start))}
        print(json.dumps(result["machine_in_the_merged_layout"], indent=1), flush=True)
        json.dump(result, open("/work/out/merge/parts.json", "w"), indent=1)
    elif args.what == "text":                                   # is it still Qwen?
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from fiw import join, join_check
        tok = AutoTokenizer.from_pretrained("/lm-snapshot")
        asked = list(join_check.BROAD) + [t.strip() for t in open("/work/out/calc/plain_eval.txt")][:60] + \
            ["What is 4321 times 17?", "Is 300 the same as 300?", "What is 90 minus 35?", "Compute 46839 & 28959."]
        texts = [join.chat(tok, t) for t in asked] + [t + "\nAnswer:" for t in asked[:40]]
        original = AutoModelForCausalLM.from_pretrained("/lm-snapshot", dtype=torch.bfloat16).cuda().eval()
        want = [greedy(original, tok, t) for t in texts]
        del original
        torch.cuda.empty_cache()
        merged = Merged()
        got = [greedy(merged.qwen, tok, t) for t in texts]
        same = [a == b for a, b in zip(want, got)]
        token = np.mean([x == y for a, b in zip(want, got) for x, y in zip(a, b)])
        first = np.mean([next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a)) for a, b in zip(want, got)])
        result = {"askings": len(texts), "same_24_tokens": float(np.mean(same)), "tokens_the_same": float(token),
                  "tokens_before_the_first_difference": float(first),
                  "examples": [{"asked": texts[i][-80:], "original": tok.decode(want[i]), "merged": tok.decode(got[i])}
                               for i in range(len(texts)) if not same[i]][:6]}
        print(json.dumps(result, indent=1), flush=True)
        json.dump(result, open("/work/out/merge/text.json", "w"), indent=1)
    elif args.what == "machine":                                # is it still the machine?
        from fiw import calc
        merged = Merged()
        port = calc.Port(merged.machine)
        compiled = port.chip.checked
        rng, before, start = np.random.default_rng(0), port.chip.checked, time.time()
        edge, wrong, calls = [0, 1, 255, 256, 32768, 65535], 0, 0
        pairs = [(a, b) for a in edge for b in edge] + [tuple(int(v) for v in rng.integers(0, 1 << 16, 2)) for _ in range(40)]
        for n, x in pairs:
            value, valid = calc.alu(torch.tensor(n), torch.tensor(x))
            for op in range(calc.K):
                got, ok = port.call(op, n, x)
                calls += 1
                wrong += (ok != bool(valid[op])) or (ok and got != int(value[op]))
        result = {"tokens_compiling_the_words_every_one_the_merged_models_own": compiled, "calls": calls, "calls_wrong": int(wrong),
                  "tokens_in_calls_every_one_the_merged_models_own": port.chip.checked - before,
                  "tokens_a_second": round((port.chip.checked - before) / (time.time() - start))}
        print(json.dumps(result, indent=1), flush=True)
        json.dump(result, open("/work/out/merge/machine.json", "w"), indent=1)
    else:                                                       # the join, with one set of weights for both
        from fiw import calc, join, lm
        merged = Merged()
        j = calc.MergedJoined(merged) if hasattr(calc, "MergedJoined") else None
        assert j is not None, "calc.MergedJoined is not written"
        j.load(torch.load(f"{calc.OUT}/weights-seed{args.seed}.pt", map_location="cuda"))
        port = calc.Port(merged.machine)
        q = calc.questions(args.questions, np.random.default_rng(1000 + args.seed), held=True)
        result = calc.measure(j, q, port, batch=8)
        print(json.dumps({k: v for k, v in result.items() if k != "examples"}, indent=1), flush=True)
        json.dump(result, open(f"/work/out/merge/join-seed{args.seed}.json", "w"), indent=1)
