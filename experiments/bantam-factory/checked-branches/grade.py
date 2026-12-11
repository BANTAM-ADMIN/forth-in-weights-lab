"""Independently check the public encoders with and without Python assertions."""
import ast
import json
from pathlib import Path
import subprocess
import sys

source = Path('/task/asm.py')
if len(sys.argv) == 1:
    def other_definitions(path):
        return [ast.dump(node) for node in ast.parse(path.read_text()).body
                if not (isinstance(node, ast.FunctionDef) and node.name == '_branch')]

    try:
        unchanged = other_definitions(source) == other_definitions(Path('/original.py'))
    except SyntaxError as exc:
        print(json.dumps(dict(passed=False, syntax_error=str(exc))))
        sys.exit(1)
    modes = [json.loads(subprocess.check_output([sys.executable, '-I', *flags, __file__, 'check']))
             for flags in ([], ['-O'])]
    passed = unchanged and all(m.get('valid_correct') == 24576 and m.get('invalid_correct') == 24 for m in modes)
    print(json.dumps(dict(passed=passed, other_definitions_preserved=unchanged, modes=modes)))
    sys.exit(0 if passed else 1)

sys.path.insert(0, '/task')
try:
    import asm
except Exception as exc:
    print(json.dumps(dict(optimization=sys.flags.optimize, import_error=f'{type(exc).__name__}: {exc}')))
    sys.exit(0)

valid = invalid = 0
for opcode, encode in enumerate((asm.jump, asm.jump0, asm.call)):
    for target in range(8192):
        try:
            valid += int(encode(target) == (opcode * 8192 + target))
        except Exception:
            pass
    for target in (-2**80, -8192, -2, -1, 8192, 8193, 65535, 2**80):
        try:
            encode(target)
        except ValueError:
            invalid += 1
        except Exception:
            pass
print(json.dumps(dict(optimization=sys.flags.optimize, valid_correct=valid, invalid_correct=invalid)))
