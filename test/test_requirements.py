import ast
from importlib.metadata import requires
from importlib.util import find_spec
from pathlib import Path

import pytest
from packaging.requirements import Requirement


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="ovos-gguf-plugin#48")
def test_langcodes_is_declared_if_imported():
    # find_spec does not run the package, so the test also works without langcodes
    package = Path(find_spec("ovos_gguf_plugin").origin).parent
    imported = {
        node.module.split(".")[0]
        for path in package.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ImportFrom) and node.module
    }
    declared = {Requirement(r).name for r in requires("ovos-gguf-plugin") if "extra ==" not in r}
    assert "langcodes" not in imported or "langcodes" in declared
