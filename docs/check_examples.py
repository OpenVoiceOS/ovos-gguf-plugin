"""Compare the tables and code blocks of the docs with the source files.

The script reads the sources as text or as an AST and imports only the
standard library. It exits 1 on a difference.
"""
import ast
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "ovos_gguf_plugin"
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
errors = []


def check(label, expected, found):
    if expected != found:
        errors.append(f"{label}\n  source: {expected}\n  docs:   {found}")
    print(f"compared {label}: {len(found)} items")


def table(page, name):
    """Rows of the table after `<!-- table: name -->`, header left out."""
    text = (ROOT / page).read_text(encoding="utf-8")
    block = text.split(f"<!-- table: {name} -->\n", 1)[1].split("\n\n", 1)[0]
    return [[c.strip() for c in line.strip().strip("|").split("|")]
            for line in block.strip().splitlines()[2:]]


def bare(cell):
    return cell.replace("`", "")


trees = {p.stem: ast.parse(p.read_text(encoding="utf-8")) for p in PKG.glob("*.py")}
classes = {n.name: (module, n) for module, tree in trees.items()
           for n in tree.body if isinstance(n, ast.ClassDef)}


def shown(node):
    """A default value of the source in the form that the tables use."""
    if node is None:
        return "none"
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "load_prompt":
        return f"{node.args[0].value} prompt"
    value = ast.literal_eval(node)
    if value is None:
        return "none"
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def is_self_config(node):
    return isinstance(node, ast.Attribute) and node.attr == "config"


def read_keys(cls):
    """Config keys that a class reads, with their defaults."""
    keys = {}
    for node in ast.walk(cls):
        # `self.config.get(k) or False`
        if isinstance(node, ast.BoolOp) and isinstance(node.values[0], ast.Call):
            call = node.values[0]
            if getattr(call.func, "attr", "") == "get" and is_self_config(call.func.value):
                keys[call.args[0].value] = shown(node.values[1])
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", "") in ("get", "setdefault"):
            owner = node.func.value
            if is_self_config(owner) or getattr(owner, "id", "") == "llama_args":
                default = node.args[1] if len(node.args) > 1 else None
                keys.setdefault(node.args[0].value, shown(default))
        elif isinstance(node, ast.Subscript) and is_self_config(node.value):
            if isinstance(node.ctx, ast.Load) and node.slice.value == "model":
                keys["model"] = "required"
    return keys


def overrides(cls):
    """`if "k" not in self.config: self.config["k"] = v` of a class."""
    out = {}
    for node in ast.walk(cls):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare) \
                and isinstance(node.test.ops[0], ast.NotIn) \
                and is_self_config(node.test.comparators[0]):
            out[node.test.left.value] = shown(node.body[0].value)
    return out


# entry points
project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
expected = sorted((group, name, target.split(":")[1])
                  for group, entries in project["entry-points"].items()
                  for name, target in entries.items())
check("entry points (README.md)", expected,
      sorted(tuple(map(bare, row)) for row in table("README.md", "entry-points")))

# chat engine keys
chat = read_keys(classes["GGUFChatEngine"][1])
check("chat keys (configuration.md)", sorted(chat.items()),
      sorted((bare(r[0]), bare(r[1])) for r in table("docs/configuration.md", "chat-keys")))
for row in table("README.md", "readme-keys"):
    key = bare(row[0])
    check(f"README key {key}", [chat.get(key)], [bare(row[1])])

# defaults that the other engines change
expected = []
for name, (module, cls) in classes.items():
    if name in ("GGUFChatEngine", "GGUFEmbeddings"):
        continue
    changed = overrides(cls)
    for key, default in read_keys(cls).items():
        changed.setdefault(key, default)
    expected += [(name, key, value) for key, value in changed.items()]
check("engine defaults (configuration.md)", sorted(expected),
      sorted(tuple(map(bare, r)) for r in table("docs/configuration.md", "overrides")))

# embedder keys
embed = read_keys(classes["GGUFEmbeddings"][1])
check("embedder keys (configuration.md)", sorted(embed.items()),
      sorted((bare(r[0]), bare(r[1])) for r in table("docs/configuration.md", "embeddings-keys")))


# method signatures
def signature(func):
    args = [a.arg for a in func.args.args][1:]
    defaults = [repr(ast.literal_eval(d)) for d in func.args.defaults]
    first = len(args) - len(defaults)
    parts = [a if i < first else f"{a}={defaults[i - first]}" for i, a in enumerate(args)]
    return f"{func.name}({', '.join(parts)})"


for row in table("docs/python.md", "methods"):
    name, module = bare(row[0]), bare(row[1])
    methods = {n.name: n for n in classes[name][1].body if isinstance(n, ast.FunctionDef)}
    check(f"module of {name}", [f"ovos_gguf_plugin.{classes[name][0]}"], [module])
    documented = re.findall(r"`([^`]+)`", row[2])
    check(f"methods of {name}",
          [signature(methods[s.split("(")[0]]) for s in documented], documented)
check("classes (python.md)",
      sorted(t.split(":")[1] for e in project["entry-points"].values() for t in e.values()),
      sorted(bare(r[0]) for r in table("docs/python.md", "methods")))

# end markers
markers = next(ast.literal_eval(n.value) for n in trees["chat"].body
               if isinstance(n, ast.Assign) and n.targets[0].id == "END_MARKERS")
line = next(text for text in (ROOT / "docs/configuration.md").read_text(encoding="utf-8").splitlines()
            if text.startswith("`END_MARKERS` is "))
check("end markers (configuration.md)", list(markers),
      re.findall(r"`([^`]+)`", line.split(". ")[0])[1:])

# embedding model names
models = next(ast.literal_eval(n.value) for n in classes["GGUFEmbeddings"][1].body
              if isinstance(n, ast.Assign) and n.targets[0].id == "DEFAULT_MODELS")
rows = table("docs/models.md", "default-models")
check("embedding models (models.md)",
      sorted((k, repo, f) for k, (repo, f) in models.items()),
      sorted((bare(r[0]), r[1].split("]")[0].lstrip("["), bare(r[2])) for r in rows))
text = (ROOT / "docs/models.md").read_text(encoding="utf-8")
check("model count (models.md)", [str(len(models))], re.findall(r"(\d+) names are in", text))
for row in table("docs/models.md", "used-models"):
    repo, glob, path = map(bare, row)
    source = (ROOT / path).read_text(encoding="utf-8")
    check(f"{repo} in {path}", [True, True], [f'"{repo}"' in source, f'"{glob}"' in source])

# prompt files and slots
folder = PKG / "locale" / "en-us"
expected = sorted((p.name, sorted(set(re.findall(r"\{\{(\w+)\}\}", p.read_text(encoding="utf-8")))))
                  for p in folder.glob("*.prompt"))
found = sorted((bare(r[0]), sorted(re.findall(r"\{\{(\w+)\}\}", r[2])))
               for r in table("docs/localization.md", "prompts"))
check("prompt files (localization.md)", expected, found)
check("prompt languages", ["en-us"], sorted(p.name for p in (PKG / "locale").iterdir()))

# code blocks: JSON parses and uses known keys, Python compiles and imports real names
engine_keys = {name: set(read_keys(classes[target.split(":")[1]][1]))
               | set(chat if target.split(":")[1] != "GGUFEmbeddings" else embed)
               for entries in project["entry-points"].values()
               for name, target in entries.items()}


def walk_json(page, value):
    for key, child in value.items() if isinstance(value, dict) else []:
        if key in engine_keys and isinstance(child, dict):
            check(f"JSON keys of {key} in {page}",
                  sorted(set(child) & engine_keys[key]), sorted(child))
        walk_json(page, child)


for page in PAGES:
    text = page.read_text(encoding="utf-8")
    for block in re.findall(r"```json\n(.*?)```", text, re.S):
        walk_json(page.name, json.loads(block))
    for block in re.findall(r"```python\n(.*?)```", text, re.S):
        for node in ast.walk(ast.parse(block)):
            if isinstance(node, ast.ImportFrom) and node.module.startswith("ovos_gguf_plugin."):
                names = {n.name for n in trees[node.module.split(".")[1]].body
                         if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
                imported = [a.name for a in node.names]
                check(f"imports of {node.module} in {page.name}",
                      [n for n in imported if n in names], imported)

for error in errors:
    print("DIFFERENCE:", error)
print(f"differences: {len(errors)}")
sys.exit(1 if errors else 0)
