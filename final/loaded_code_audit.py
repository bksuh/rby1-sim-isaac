"""Output-only check that loaded local Python functions match current source."""
import hashlib
import inspect
import json
from pathlib import Path
import sys
import types


def signature(code):
    def constant(value):
        if isinstance(value, types.CodeType):
            return signature(value)
        if isinstance(value, frozenset):
            return sorted(map(repr, value))
        return repr(value)
    value = (code.co_code.hex(), code.co_argcount, code.co_posonlyargcount,
             code.co_kwonlyargcount, code.co_flags, code.co_names, code.co_varnames,
             code.co_freevars, code.co_cellvars,
             getattr(code, 'co_exceptiontable', b'').hex(),
             [constant(v) for v in code.co_consts])
    return hashlib.sha256(repr(value).encode()).hexdigest()


def audit(folder, extra=()):
    root = Path(__file__).resolve().parent
    result = {'checked': 0, 'mismatches': [], 'modules': {}}
    modules = {id(m): m for m in [*sys.modules.values(), *extra]
               if isinstance(m, types.ModuleType)}
    for module in modules.values():
        path = Path(getattr(module, '__file__', '') or '')
        if path.parent != root or path.suffix != '.py' or not path.is_file():
            continue
        source = path.read_bytes()
        expected = {}
        def collect(code):
            for value in code.co_consts:
                if isinstance(value, types.CodeType):
                    expected[value.co_qualname] = signature(value)
                    collect(value)
        collect(compile(source, str(path), 'exec', dont_inherit=True,
                        optimize=sys.flags.optimize))
        functions = []
        for value in vars(module).values():
            if inspect.isfunction(value):
                functions.append(value)
            elif inspect.isclass(value) and value.__module__ == module.__name__:
                for method in vars(value).values():
                    if isinstance(method, (staticmethod, classmethod)):
                        method = method.__func__
                    if inspect.isfunction(method):
                        functions.append(method)
        for fn in functions:
            fn = inspect.unwrap(fn)
            code = fn.__code__
            if Path(code.co_filename) != path or code.co_qualname not in expected:
                continue
            result['checked'] += 1
            if signature(code) != expected[code.co_qualname]:
                result['mismatches'].append(f'{path.name}:{code.co_qualname}')
        result['modules'][path.name] = hashlib.sha256(source).hexdigest()
    result['ok'] = not result['mismatches']
    (Path(folder)/'loaded_code_audit.json').write_text(json.dumps(result, indent=2))
    return result
