"""Grade the saved deliverable in a fresh read-only process after the worker exits."""
import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, '/task')
try:
    import asm
except Exception as exc:
    print(json.dumps(dict(passed=False, import_error=f'{type(exc).__name__}: {exc}')))
    sys.exit(1)

original = ast.parse(Path('/original.py').read_text())
candidate = ast.parse(Path('/task/asm.py').read_text())
old = [ast.dump(node) for node in original.body]
retained = [ast.dump(node) for node in candidate.body
            if not (isinstance(node, ast.FunctionDef) and node.name == 'branch_target')]
preserved = old == retained
decode = getattr(asm, 'branch_target', None)


def matches(word):
    opcode, target = divmod(word, 8192)
    valid = 0 <= opcode < 3
    try:
        actual = decode(word)
        return valid and type(actual) is int and actual == target
    except ValueError:
        return not valid
    except Exception:
        return False


outside = (-65536, -8193, -1, 65536, 81920, 2**80)
correct = sum(matches(word) for word in range(65536)) if callable(decode) else 0
edges = sum(matches(word) for word in outside) if callable(decode) else 0
passed = preserved and correct == 65536 and edges == len(outside)
print(json.dumps(dict(passed=passed, function_present=callable(decode),
                      instructions_correct=correct, instructions_total=65536,
                      out_of_range_correct=edges, out_of_range_total=len(outside),
                      existing_assembler_preserved=preserved)))
sys.exit(0 if passed else 1)
