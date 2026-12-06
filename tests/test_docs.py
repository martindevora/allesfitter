"""
What the documents promise exists. A document that shows `alexfitter.some_function(...)` or an import that is not there sends a
user (or an agent) to something that fails. The python blocks of the documents are read, not run: running them needs a fit.
"""
import ast
import importlib
import pathlib
import re

import pytest

import alexfitter

pytestmark = pytest.mark.smoke

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCUMENTS = ["README.md", "AGENTS.md", "docs/AGENTS_USER.md", "docs/TESTING.md"]
BLOCK = re.compile(r"```python\n(.*?)```", re.S)


def python_blocks():
    for name in DOCUMENTS:
        path = ROOT / name
        if path.exists():
            for index, block in enumerate(BLOCK.findall(path.read_text())):
                yield f"{name}[{index}]", block


def parsed(block):
    try:
        return ast.parse(block)
    except SyntaxError:
        return None  # a block with placeholders ("...") is not a statement of what exists


def test_there_are_documents_with_python_blocks():
    assert len(list(python_blocks())) >= 3


@pytest.mark.parametrize("where, block", list(python_blocks()))
def test_the_names_that_a_document_uses_exist(where, block):
    tree = parsed(block)
    if tree is None:
        pytest.skip("the block is not valid python")
    missing = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "alexfitter":
            module = importlib.import_module(node.module)
            missing += [f"{node.module}.{alias.name}" for alias in node.names if not hasattr(module, alias.name)]
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "alexfitter":
            if not hasattr(alexfitter, node.attr):
                missing.append(f"alexfitter.{node.attr}")
    assert not missing, f"{where} uses {missing}"


@pytest.mark.xfail(strict=True, reason="allesclass2.generate_model raises KeyError: 'host_lambda' (computer.py:501): the v2 recipe of "
                                       "AGENTS.md does not run in 1.2.21. Remove the xfail when it is fixed.")
def test_the_v2_recipe_of_the_documents_runs():
    import numpy as np
    from alexfitter.v2.classes import allesclass2
    time = np.linspace(0, 5, 500)
    a = allesclass2()
    a.init_hot_jupiter()
    a.add_inst_phot("TESS")
    a.add_observation("TESS", "flux", time, np.ones(500), np.full(500, 1e-3))
    assert len(a.generate_model(xx=time, inst="TESS", key="flux")) == 500
