"""A small Python, compiled to Forth for the hexaforth kernel.

    from fiw.py2forth import compile_python
    forth = compile_python(source)       # text to type at the kernel

What it takes: functions of whole numbers; assignment; + - * // % and the
bit operations; comparisons; and, or, not; if, elif, else; while; for over
range; break, continue, return; print of one number; lists of a fixed size
made with [value] * n; min, max, abs and mulmod(a, b, m).

What comes out: one Forth word a function, a variable a global.  A function's
arguments and locals live in a frame in memory (so a function may call
itself), and the data stack holds only the expression being worked out.

Numbers are the machine's: 16 bits.  // and % are unsigned.  Comparisons are
signed.  `and` and `or` work out both sides.
"""
import ast

FRAME_BYTES, HEAP_BYTES = 1200, 3000        # 600 cells of frames, 1,500 of lists (each list one more)
WIDTH = 68                                  # the kernel's input line holds about 110 characters

PRELUDE = f"""variable fp
variable hp
create fr {FRAME_BYTES} allot
create hs {HEAP_BYTES} allot
fr fp !
hs hp !
: l@ fp @ swap - @ ;
: l! fp @ swap - ! ;
: // u/mod nip ;
: %% u/mod drop ;
: mm >r um* r> um/mod drop ;
: fl 0<> 1 and ;
: al dup hp @ ! 1 hp +! hp @ >r begin dup while over hp @ !
1 hp +! 1- repeat 2drop r> ;
: ix over 1- @ over swap u< 0= if . 99 negate throw then + ;
"""
# al ( value n -- address ): n cells of the heap, each holding value; the cell before them holds n
# ix ( address index -- cell ): the cell of that index, or, if the list has no such index, the
#    index is printed and the run ends with `error: -99`

BINOPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "//", ast.Mod: "%%",
          ast.BitAnd: "and", ast.BitOr: "or", ast.BitXor: "xor", ast.LShift: "lshift", ast.RShift: "rshift"}
COMPARE = {ast.Lt: "<", ast.Gt: ">", ast.Eq: "=", ast.NotEq: "<>", ast.LtE: "> 0=", ast.GtE: "< 0="}
BUILTINS = {"min": ("min", 2), "max": ("max", 2), "abs": ("abs", 1), "mulmod": ("mm", 3)}


class Unsupported(Exception):
    """Python this compiler does not take.  The message says what, and where."""


def fail(node: ast.AST, what: str):
    raise Unsupported(f"line {getattr(node, 'lineno', '?')}: {what}")


class Loops(ast.NodeTransformer):
    """for becomes while; break and continue become flags that the rest of the body checks."""

    def __init__(self):
        self.n = 0

    def fresh(self, kind: str) -> str:
        self.n += 1
        return f"_{kind}{self.n}"

    def visit_For(self, node: ast.For):
        if node.orelse:
            fail(node, "for ... else is not supported")
        it = node.iter
        if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"
                and 1 <= len(it.args) <= 3 and isinstance(node.target, ast.Name)):
            fail(node, "a for loop must be `for name in range(...)`")
        args = it.args
        start = args[0] if len(args) > 1 else ast.Constant(0)
        stop = args[1] if len(args) > 1 else args[0]
        step = args[2] if len(args) == 3 else ast.Constant(1)
        if not (isinstance(step, ast.Constant) and isinstance(step.value, int) and step.value > 0):
            fail(node, "the step of a range must be a positive number written out")
        end, var = self.fresh("end"), node.target.id
        name = lambda ident, ctx: ast.Name(ident, ctx)
        bump = ast.AugAssign(name(var, ast.Store()), ast.Add(), step)
        loop = ast.While(ast.Compare(name(var, ast.Load()), [ast.Lt()], [name(end, ast.Load())]), node.body, [])
        loop._bump = bump                                       # runs even after a continue
        out = [ast.Assign([name(var, ast.Store())], start), ast.Assign([name(end, ast.Store())], stop)]
        out += self.visit_While(loop)
        return [ast.copy_location(ast.fix_missing_locations(s), node) for s in out]

    def visit_While(self, node: ast.While):
        if node.orelse:
            fail(node, "while ... else is not supported")
        brk, cnt = self.fresh("brk"), self.fresh("cnt")
        used = {"brk": False, "cnt": False}
        body = self.guard(node.body, brk, cnt, used)
        body = [s for stmt in body for s in self.as_list(self.visit(stmt))]
        flag = lambda ident: ast.Name(ident, ast.Load())
        if used["cnt"]:
            body = [ast.Assign([ast.Name(cnt, ast.Store())], ast.Constant(0))] + body
        if getattr(node, "_bump", None) is not None:
            bump = node._bump
            body.append(ast.If(ast.UnaryOp(ast.Not(), flag(brk)), [bump], []) if used["brk"] else bump)
        test = node.test
        if used["brk"]:
            test = ast.BoolOp(ast.And(), [ast.UnaryOp(ast.Not(), flag(brk)), test])
        out = [ast.While(test, body, [])]
        if used["brk"]:
            out.insert(0, ast.Assign([ast.Name(brk, ast.Store())], ast.Constant(0)))
        return [ast.copy_location(ast.fix_missing_locations(s), node) for s in out]

    @staticmethod
    def as_list(x):
        return x if isinstance(x, list) else [x]

    def guard(self, stmts, brk, cnt, used):
        """The statements of a loop body, with what follows a break or continue made conditional."""
        out = []
        for k, stmt in enumerate(stmts):
            if isinstance(stmt, ast.Break):
                used["brk"] = True
                out.append(ast.Assign([ast.Name(brk, ast.Store())], ast.Constant(1)))
                return out
            if isinstance(stmt, ast.Continue):
                used["cnt"] = True
                out.append(ast.Assign([ast.Name(cnt, ast.Store())], ast.Constant(1)))
                return out
            if isinstance(stmt, ast.If) and self.escapes(stmt):
                before = dict(used)
                stmt = ast.If(stmt.test, self.guard(stmt.body, brk, cnt, used) or [ast.Pass()],
                              self.guard(stmt.orelse, brk, cnt, used))
                out.append(stmt)
                rest = self.guard(stmts[k + 1:], brk, cnt, used)
                if rest:
                    flags = [ast.Name(f, ast.Load()) for f, key in ((brk, "brk"), (cnt, "cnt")) if used[key]]
                    test = flags[0] if len(flags) == 1 else ast.BoolOp(ast.Or(), flags)
                    out.append(ast.If(ast.UnaryOp(ast.Not(), test), rest, []))
                del before
                return out
            out.append(stmt)
        return out

    def escapes(self, node: ast.AST) -> bool:
        """Does this statement hold a break or continue of the loop it is in?"""
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.Break, ast.Continue)):
                return True
            if not isinstance(child, (ast.While, ast.For, ast.FunctionDef)) and self.escapes(child):
                return True
        return False


class Function:
    def __init__(self, comp: "Compiler", name: str, args: list[str], body: list[ast.stmt], is_main: bool = False,
                 source_name: str = ""):
        self.c, self.name, self.is_main, self.source_name = comp, name, is_main, source_name
        declared = {n for s in ast.walk(ast.Module(body, [])) if isinstance(s, ast.Global) for n in s.names}
        stored = [n.id for s in ast.walk(ast.Module(body, [])) if isinstance(s, ast.Name)
                  and isinstance(s.ctx, ast.Store) for n in [s]]
        self.locals: list[str] = list(args)
        if not is_main:
            for n in stored:
                if n not in self.locals and n not in declared:
                    self.locals.append(n)
        self.words: list[str] = []
        self.args = args

    def emit(self, *words) -> None:
        self.words += [str(w) for w in words]

    # --- names ---------------------------------------------------------------------
    def load(self, node: ast.Name) -> None:
        if node.id in self.locals:
            self.emit(self.locals.index(node.id) + 1, "l@")
        elif node.id in self.c.globals:
            self.emit(self.c.globals[node.id], "@")
        else:
            fail(node, f"`{node.id}` is used before anything is assigned to it")

    def store(self, node: ast.Name) -> None:
        if node.id in self.locals:
            self.emit(self.locals.index(node.id) + 1, "l!")
        else:
            self.emit(self.c.global_(node.id), "!")

    # --- expressions ---------------------------------------------------------------
    def expr(self, e: ast.expr) -> None:
        if isinstance(e, ast.Constant):
            if isinstance(e.value, bool):
                return self.emit(int(e.value))
            if not isinstance(e.value, int):
                fail(e, "only whole numbers are supported")
            if not -32768 <= e.value <= 65535:
                fail(e, f"{e.value} does not fit in 16 bits")
            return self.emit(*( [abs(e.value), "negate"] if e.value < 0 else [e.value]))
        if isinstance(e, ast.Name):
            return self.load(e)
        if isinstance(e, ast.BinOp):
            if isinstance(e.op, ast.Mult) and isinstance(e.left, ast.List):       # [value] * n
                if len(e.left.elts) != 1:
                    fail(e, "a list must be made as [value] * n")
                self.expr(e.left.elts[0]); self.expr(e.right)
                return self.emit("al")
            if type(e.op) not in BINOPS:
                fail(e, f"the operation {type(e.op).__name__} is not supported (there is no / or **)")
            self.expr(e.left); self.expr(e.right)
            return self.emit(BINOPS[type(e.op)])
        if isinstance(e, ast.UnaryOp):
            self.expr(e.operand)
            if isinstance(e.op, ast.USub):
                return self.emit("negate")
            if isinstance(e.op, ast.Not):
                return self.emit("0=", "1", "and")
            if isinstance(e.op, ast.Invert):
                return self.emit("invert")
            return None if isinstance(e.op, ast.UAdd) else fail(e, "that operation is not supported")
        if isinstance(e, ast.Compare):
            if len(e.ops) != 1 or type(e.ops[0]) not in COMPARE:
                fail(e, "a comparison must be of two things, with < > <= >= == or !=")
            self.expr(e.left); self.expr(e.comparators[0])
            return self.emit(COMPARE[type(e.ops[0])], "1", "and")
        if isinstance(e, ast.BoolOp):
            self.expr(e.values[0]); self.emit("fl")
            for v in e.values[1:]:
                self.expr(v)
                self.emit("fl", "and" if isinstance(e.op, ast.And) else "or")
            return None
        if isinstance(e, ast.Subscript):
            self.expr(e.value); self.expr(e.slice)
            return self.emit("ix", "@")
        if isinstance(e, ast.IfExp):
            self.expr(e.test); self.emit("if"); self.expr(e.body); self.emit("else")
            self.expr(e.orelse)
            return self.emit("then")
        if isinstance(e, ast.Call):
            return self.call(e)
        fail(e, f"{type(e).__name__} is not supported")

    def call(self, e: ast.Call) -> None:
        if not isinstance(e.func, ast.Name) or e.keywords:
            fail(e, "only plain calls of functions defined here are supported")
        name = e.func.id
        if name == "int" and len(e.args) == 1:
            return self.expr(e.args[0])
        if name in BUILTINS:
            word, n = BUILTINS[name]
            if len(e.args) != n:
                fail(e, f"{name} takes {n} numbers here")
            for a in e.args:
                self.expr(a)
            return self.emit(word)
        if name not in self.c.functions:
            fail(e, f"there is no function `{name}` (supported built-ins: print, range, min, max, abs, mulmod)")
        if len(e.args) != self.c.functions[name][1]:
            fail(e, f"`{name}` takes {self.c.functions[name][1]} argument(s)")
        for a in e.args:
            self.expr(a)
        # a word is not in the dictionary until its definition ends, so it calls itself by `recurse`
        self.emit("recurse" if name == self.source_name else self.c.functions[name][0])

    # --- statements ----------------------------------------------------------------
    def leave(self) -> None:
        if self.locals:
            self.emit("fp", "@", len(self.locals), "-", "fp", "!")

    def block(self, stmts: list[ast.stmt]) -> None:
        for s in stmts:
            self.stmt(s)

    def stmt(self, s: ast.stmt) -> None:
        if isinstance(s, (ast.Pass, ast.Global)):
            return
        if isinstance(s, ast.Assign):
            if len(s.targets) != 1:
                fail(s, "one name at a time on the left of =")
            t, v = s.targets[0], s.value
            if isinstance(t, ast.Tuple):                         # a, b = b, a + b
                if not (isinstance(v, ast.Tuple) and len(v.elts) == len(t.elts)
                        and all(isinstance(x, ast.Name) for x in t.elts)):
                    fail(s, "a, b = x, y needs as many values as names")
                for x in v.elts:
                    self.expr(x)
                for x in reversed(t.elts):
                    self.store(x)
                return
            return self.assign(t, v)
        if isinstance(s, ast.AugAssign):
            load = ast.copy_location(ast.Subscript(s.target.value, s.target.slice, ast.Load()), s) \
                if isinstance(s.target, ast.Subscript) else ast.copy_location(ast.Name(s.target.id, ast.Load()), s)
            return self.assign(s.target, ast.copy_location(ast.BinOp(load, s.op, s.value), s))
        if isinstance(s, ast.Return):
            self.expr(s.value) if s.value is not None else self.emit(0)
            self.leave()
            return self.emit("exit")
        if isinstance(s, ast.If):
            self.expr(s.test); self.emit("if"); self.block(s.body)
            if s.orelse:
                self.emit("else"); self.block(s.orelse)
            return self.emit("then")
        if isinstance(s, ast.While):
            self.emit("begin"); self.expr(s.test); self.emit("while"); self.block(s.body)
            return self.emit("repeat")
        if isinstance(s, ast.Expr):
            v = s.value
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "print":
                if len(v.args) != 1 or v.keywords:
                    fail(s, "print takes one number")
                self.expr(v.args[0])
                return self.emit(".")
            if isinstance(v, ast.Constant):
                return                                           # a docstring
            self.expr(v)
            return self.emit("drop")
        fail(s, f"{type(s).__name__} is not supported")

    def assign(self, target: ast.expr, value: ast.expr) -> None:
        if isinstance(target, ast.Name):
            self.expr(value)
            return self.store(target)
        if isinstance(target, ast.Subscript):
            self.expr(value); self.expr(target.value); self.expr(target.slice)
            return self.emit("ix", "!")
        fail(target, "only a name or list[index] can be assigned to")

    def definition(self, body: list[ast.stmt]) -> str:
        n = len(self.locals)
        if n:
            self.emit("fp", "@", n, "+", "fp", "!")
            for k in range(len(self.args), 0, -1):              # the last argument is on top
                self.emit(k, "l!")
            for k in range(len(self.args) + 1, n + 1):
                self.emit(0, k, "l!")
        self.block(body)
        self.emit(0)
        self.leave()
        return wrap([":", self.name] + self.words + [";"])


def wrap(words: list[str]) -> str:
    lines, line = [], ""
    for w in words:
        if line and len(line) + 1 + len(w) > WIDTH:
            lines.append(line)
            line = w
        else:
            line = f"{line} {w}" if line else w
    return "\n".join(lines + [line]) + "\n"


class Compiler:
    def __init__(self):
        self.globals: dict[str, str] = {}
        self.functions: dict[str, tuple[str, int]] = {}

    def global_(self, name: str) -> str:
        if name not in self.globals:
            self.globals[name] = f"g{len(self.globals)}"
        return self.globals[name]

    def compile(self, source: str) -> str:
        try:
            tree = ast.parse(source)
        except SyntaxError as e:
            raise Unsupported(f"line {e.lineno}: not Python: {e.msg}") from None
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.Lambda, ast.Try, ast.With,
                                 ast.ListComp, ast.Dict, ast.JoinedStr, ast.Attribute)):
                fail(node, f"{type(node).__name__} is not supported")
        tree = ast.fix_missing_locations(Loops().visit(tree))
        defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        top = [n for n in tree.body if not isinstance(n, ast.FunctionDef)]
        if any(isinstance(n, ast.FunctionDef) for d in defs for n in ast.walk(d) if n is not d):
            raise Unsupported("a function inside a function is not supported")
        for k, d in enumerate(defs):
            if d.args.defaults or d.args.vararg or d.args.kwarg or d.args.kwonlyargs:
                fail(d, "plain arguments only")
            self.functions[d.name] = (f"f{k}", len(d.args.args))
        # every name assigned outside a function is a global, known to every function
        for n in ast.walk(ast.Module(top, [])):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                self.global_(n.id)
        for d in defs:
            for n in ast.walk(d):
                if isinstance(n, ast.Global):
                    for name in n.names:
                        self.global_(name)
        # a word has to be defined before a word that calls it
        calls = {d.name: {n.func.id for n in ast.walk(d) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                          and n.func.id in self.functions and n.func.id != d.name} for d in defs}
        ordered: list[str] = []

        def place(name: str, path: tuple = ()) -> None:
            if name in path:
                raise Unsupported(f"`{name}` and `{path[-1]}` call each other; only a function calling itself is supported")
            if name not in ordered:
                for callee in sorted(calls[name]):
                    place(callee, path + (name,))
                ordered.append(name)

        for d in defs:
            place(d.name)
        by_name = {d.name: d for d in defs}
        out = []
        for name in ordered:
            d = by_name[name]
            fn = Function(self, self.functions[d.name][0], [a.arg for a in d.args.args], d.body, source_name=d.name)
            out.append(fn.definition(d.body))
        main = Function(self, "run", [], top, is_main=True)
        out.append(main.definition(top))
        variables = "".join(f"variable {g}\n" for g in self.globals.values())
        return PRELUDE + variables + "".join(out) + "run drop\n"


def compile_python(source: str) -> str:
    return Compiler().compile(source)
