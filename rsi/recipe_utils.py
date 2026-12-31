"""Non-executing recipe edits and human-readable changes."""

import ast
import difflib


def _config_node(code):
    for node in ast.parse(code).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == "CONFIG" for t in targets):
                if isinstance(node.value, ast.Dict):
                    return node.value
    raise ValueError("Missing literal CONFIG")


def get_config(code):
    return ast.literal_eval(_config_node(code))


def replace_config(code, updates):
    """AST offsets count UTF-8 bytes. Preserve all unrelated source, even comments."""
    node = _config_node(code)
    offsets = [0]
    for line in code.encode().splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    changes = []
    found = set()
    for k, v in zip(node.keys, node.values, strict=True):
        key = ast.literal_eval(k)
        if key in updates:
            found.add(key)
            changes.append(
                (
                    offsets[v.lineno - 1] + v.col_offset,
                    offsets[v.end_lineno - 1] + v.end_col_offset,
                    repr(updates[key]).encode(),
                )
            )
    if updates.keys() - found:
        raise KeyError(f"Unknown config keys: {updates.keys() - found}")
    data = code.encode()
    for left, right, new in reversed(changes):
        data = data[:left] + new + data[right:]
    return data.decode()


def mutate(code, space, rng, resample=False):
    cfg = get_config(code)
    if resample:
        updates = {key: rng.choice(values) for key, values in space.items()}
    else:
        variants = {
            k: [v for v in values if v != cfg[k]] for k, values in space.items() if k in cfg
        }
        keys = [k for k, values in variants.items() if values]
        updates = {
            key: rng.choice(variants[key])
            for key in rng.sample(keys, k=min(rng.randint(1, 2), len(keys)))
        }
    return replace_config(code, updates), updates


def diff_recipe(parent, child, parent_id, node_id):
    return "".join(
        difflib.unified_diff(
            parent.splitlines(keepends=True),
            child.splitlines(keepends=True),
            fromfile=f"nodes/{parent_id:04d}/recipe.py",
            tofile=f"nodes/{node_id:04d}/recipe.py",
        )
    )
