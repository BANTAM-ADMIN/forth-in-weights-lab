"""A bounded hexaforth-16 target. The instruction encodings and execution semantics come from fiw."""

from itertools import product

from fiw import asm, spec
from fiw.ref import Machine

ROM = 8
STACKS = [()] + [(n,) for n in range(2)] + list(product(range(2), repeat=2))
STATES = list(product(range(ROM), STACKS))
FETCH, STORE = asm.var_fetch(0), asm.var_store(0)
DUP = asm.alu(asm.IN_T, asm.OP_IN, asm.OUT_T, d=1)
BINARY = {name: asm.alu(asm.IN_T, op, asm.OUT_T, d=-1)
          for name, op in [('and', asm.OP_AND), ('or', asm.OP_OR), ('xor', asm.OP_XOR)]}
SIMPLE = {'0': asm.lit(0), '1': asm.lit(1), 'dup': DUP, **BINARY}
CONDITIONALS = [asm.jump0(pc) for pc in range(ROM)]
OPS = [0, FETCH, STORE, *SIMPLE.values(), *CONDITIONALS, *(asm.jump(pc) for pc in range(1, ROM))]
REQUIRED = {**dict.fromkeys(BINARY.values(), 2), **dict.fromkeys(CONDITIONALS, 1), DUP: 1, STORE: 1}
RUN, DONE, FAULT = ' run', ' done', '<|fiw:fault|>'
TRIGGER = 'Action'
INLINE = '[fiw:inline]'
WORDS = {
    'guard': 'flag @ if 1 else 0 then',
    'reversed': 'flag @ if 0 else 1 then',
    'xor': 'flag @ dup xor',
    'once': 'flag @ if 0 flag ! 1 else 0 then',
    'loop': 'begin flag @ 0 flag ! 1 xor until 0',
}


def assemble(source):
    """Assemble a word body using 16-bit hexaforth literals, ALU ops and absolute branch targets."""
    terms = iter(source.lower().split())
    image, pending = [], []
    for word in terms:
        if word == 'flag':
            accessor = next(terms, '')
            if accessor not in ('@', '!'):
                raise ValueError('flag needs @ or !')
            image.append(FETCH if accessor == '@' else STORE)
        elif word in SIMPLE:
            image.append(SIMPLE[word])
        elif word == 'if':
            pending.append(('if', len(image)))
            image.append(0)
        elif word in ('else', 'then'):
            if not pending or pending[-1][0] not in (('if',) if word == 'else' else ('if', 'else')):
                raise ValueError(f'unmatched {word}')
            kind, idx = pending.pop()
            if word == 'else':
                pending.append(('else', len(image)))
                image.append(0)
            image[idx] = (asm.jump0 if kind == 'if' else asm.jump)(len(image))
        elif word == 'begin':
            pending.append(('begin', len(image)))
        elif word == 'until':
            if not pending or pending[-1][0] != 'begin':
                raise ValueError('unmatched until')
            image.append(asm.jump0(pending.pop()[1]))
        else:
            raise ValueError(f'unsupported word: {word}')
    if pending or len(image) >= ROM:
        raise ValueError('the program needs balanced control flow and at most seven instructions plus halt')
    return image + [0]



def instruction_token(pc, op):
    return f'[fiw:i{pc}:{op:04x}]'


def state_token(state, write=None):
    pc, stack = state
    digits = ''.join(map(str, stack)) or '_'
    suffix = '' if write is None else f':w{write}'
    return f'<|fiw:s{pc}:{digits}{suffix}|>'


def encoded_states():
    for state in STATES:
        yield state, None
        if len(state[1]) < 2 and state[0] > 0:
            for bit in (0, 1):
                yield state, bit


def event_token(dirty):
    return '[fiw:edited]' if dirty else '[fiw:checked]'


def header(program, events):
    if len(program) > ROM or any(op not in OPS for op in program):
        raise ValueError('program exceeds the eight-word ROM or contains an unsupported instruction')
    if not events or any(x not in (0, 1) for x in events):
        raise ValueError('provide at least one checked (0) or edited (1) event')
    image = program + [0] * (ROM - len(program))
    return ''.join(instruction_token(pc, op) for pc, op in enumerate(image)) + ''.join(map(event_token, events))


def transition_rows():
    """Enumerate one instruction, independently of the program supplied later in the prompt."""
    machine = Machine([0])
    c = machine.cells
    for pc, stack in STATES:
        for op in OPS:
            for flag in ((0, 1) if op == FETCH else (None,)):
                target = FAULT
                if op == 0:
                    if len(stack) == 1:
                        target = RUN if stack[0] else DONE
                elif len(stack) >= REQUIRED.get(op, 0):
                    c[spec.PC], c[spec.SP] = pc, len(stack)
                    c[spec.DS:spec.DS + 3] = list(stack) + [0] * (3 - len(stack))
                    c[spec.VAR_BASE] = flag or 0
                    for addr, val in machine._execute(op, pc, len(stack), 0):
                        c[addr] = val
                    new = c[spec.PC], tuple(c[spec.DS:spec.DS + c[spec.SP]])
                    if new in STATES:
                        target = state_token(new, c[spec.VAR_BASE] if op == STORE else None)
                yield (pc, stack), op, flag, target


def compiled_guard_outputs():
    """Specialize the fixed guard for its complete input domain at build time."""
    for flag in (0, 1):
        m = Machine(assemble(WORDS['guard']))
        m.cells[spec.VAR_BASE] = flag
        for _ in range(ROM + 1):
            m.step()
            if m.halted:
                break
        stack = m.state().ds
        if not m.halted or stack not in ([0], [1]):
            raise ValueError('fixed guard must halt with a single Boolean')
        yield flag, RUN if stack[0] else DONE
