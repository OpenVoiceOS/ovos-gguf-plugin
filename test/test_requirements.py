import ast
from importlib.metadata import requires
from importlib.util import find_spec
from pathlib import Path

import pytest
from packaging.requirements import Requirement


@pytest.mark.parametrize("module", ["langcodes", "linguatag"])
def test_module_is_declared_if_imported(module):
    # find_spec does not run the package, so the test also works without the module
    package = Path(find_spec("ovos_gguf_plugin").origin).parent
    imported = {
        node.module.split(".")[0]
        for path in package.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ImportFrom) and node.module
    }
    declared = {Requirement(r).name for r in requires("ovos-gguf-plugin") if "extra ==" not in r}
    assert module not in imported or module in declared
