"""Three operations in a row: the questions, the search, the chain, and hexaforth itself."""
import numpy as np
import torch

from fiw import asm, compose3, organ
from fiw.ref import Machine
from fiw.reflex import to_torch

CODE = {"add": asm.OP_ADD, "and": asm.OP_AND, "or": asm.OP_OR, "xor": asm.OP_XOR, "mul": asm.OP_MUL,
        "eq": asm.OP_EQ, "lt": asm.OP_LT, "ult": asm.OP_ULT}
ALL = list(range(compose3.N_KINDS))


def forced(route):
    big = lambda idx, n: 50.0 * torch.nn.functional.one_hot(torch.as_tensor(idx), n).float().to(compose3.DEVICE)
    return (torch.stack([big(route[:, 0], 6), big(route[:, 1], 6)], 1), torch.stack([big(route[:, 3], 7), big(route[:, 4], 7)], 1),
            torch.stack([big(route[:, 6], 8), big(route[:, 7], 8)], 1),
            torch.stack([big(route[:, 2], 8), big(route[:, 5], 8), big(route[:, 8], 8)], 1))


def test_hexaforth_gives_the_same_answers():
    """Each question as a hexaforth program on the reference machine, against the question's answer
    and against the chain (organ, adapter, organ, adapter, organ) taking the spelled-out route."""
    q = compose3.questions(400, np.random.default_rng(1), ALL)
    model = compose3.Chain3().to(compose3.DEVICE)
    route = compose3.spelled_out(q)
    model.choices = lambda batch: forced(route)
    got, took = model.answer(to_torch(q))
    assert (took.cpu().numpy() == route).all()
    assert (got.cpu().numpy() == q["answer"]).all()
    nums = q["value"][np.arange(400)[:, None], q["numpos"][:, compose3.A:]]
    for i in range(400):
        code = []
        for t in compose3.POSTFIX[q["shape"][i]].split():
            if t in "abcd":
                code += asm.push(int(nums[i, "abcd".index(t)]))
            else:
                code.append(asm.alu(asm.IN_T, CODE[organ.OPS[q[f"op{t}"][i]]], asm.OUT_T, d=-1))
        m = Machine(code)
        while not m.halted:
            m.step()
        assert m.state().ds[-1] == q["answer"][i] == int(got[i]), i


def test_search_finds_the_spelled_out_route_and_the_loss_knows_it():
    torch.manual_seed(0)
    model = compose3.Chain3(group=8).to(compose3.DEVICE)
    q = compose3.questions(64, np.random.default_rng(2), ALL, group=8)
    route = compose3.spelled_out(q)
    model.choices = lambda batch: forced(route[::8])
    assert float(model.loss(to_torch(q))) < 1e-6
    assert float(model.loss_plain(to_torch(q))) < 1e-6
    assert model.last["programs_run"] == 8 * (compose3.R1 * 13 * 8 * 15 * 8 + compose3.R1 ** 2 * 8)
    wrong = route.copy()
    wrong[:, 2] = (wrong[:, 2] + 1) % 8                         # a different first result
    model.choices = lambda batch: forced(wrong[::8])
    assert float(model.loss(to_torch(q))) > 5.0


def test_search_keeps_only_programs_right_on_every_set():
    q = compose3.questions(32, np.random.default_rng(3), ALL, group=8)
    b = to_torch(q)
    x = b["value"].gather(1, b["numpos"]).view(4, 8, 6)
    chains, pairs, _ = compose3.search_plain(x, b["answer"].view(4, 8))
    for qi, r1, c2, k2, c3, k3 in chains[:300].tolist():
        for g in range(8):
            v = [int(t) for t in x[qi, g]]
            f = lambda k, n, i: int(organ.truth(organ.OPS[k], np.array(i), np.array(n)))
            u1 = f(r1 % 8, v[(r1 // 8) % 6], v[r1 // 48])
            i2, n2 = (u1, v[c2]) if c2 < 6 else (v[c2 - 6], u1) if c2 < 12 else (u1, u1)
            u2 = f(k2, n2, i2)
            i3, n3 = ((u2, v[c3]) if c3 < 6 else (v[c3 - 6], u2) if c3 < 12 else
                      (u2, u1) if c3 == 12 else (u1, u2) if c3 == 13 else (u2, u2))
            assert f(k3, n3, i3) == int(b["answer"].view(4, 8)[qi, g])


def test_merged_search_gives_the_same_loss_and_gradients_as_trying_everything():
    """Programs with the same results on every set are merged and their chances added: the sum must not change."""
    for seed in (0, 1):
        torch.manual_seed(seed)
        model = compose3.Chain3(group=8).to(compose3.DEVICE)
        model.flat = 1.0 if seed == 0 else 0.5
        b = to_torch(compose3.questions(128, np.random.default_rng(10 + seed), ALL, group=8))
        plain = model.loss_plain(b)
        kept = model.last["programs_kept"]
        gp = torch.autograd.grad(plain, model.pick.weight)[0]
        merged = model.loss(b)
        gm = torch.autograd.grad(merged, model.pick.weight)[0]
        assert abs(float(plain) - float(merged)) < 1e-9, (float(plain), float(merged))
        assert float((gp - gm).abs().max()) < 1e-6
        assert model.last["programs_covered"] == 16 * (compose3.R1 * 13 * 8 * 15 * 8 + compose3.R1 ** 2 * 8)
        assert model.last["programs_run"] < model.last["programs_covered"] / 3
        print(f"seed {seed}: loss {float(merged):.6f} both ways; {kept:,} kept programs as {model.last['hits']:,} merged hits; "
              f"ran {model.last['programs_run']:,} of {model.last['programs_covered']:,}")
