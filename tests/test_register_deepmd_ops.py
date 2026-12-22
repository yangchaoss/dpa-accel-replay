# SPDX-License-Identifier: LGPL-3.0-or-later
"""Route-3 registration contract: one idempotent hook, no PrivateUse1 binding."""

import ast
from pathlib import Path

import torch

import deepmd_musa_replay
import musa_ops
from deepmd_musa_replay import dpa_ops, general

EXPECTED_OWN = {
    "hybridmuon_ns5_step",
    "hybridmuon_adam_step",
    "v22_build_graph",
    "segment_reduce_csr",
}
EXPECTED = EXPECTED_OWN | {
    "graph_fitting", "graph_fitting_backward", "graph_fitting_energy_gradient",
}


def _source(module):
    return Path(module.__file__).read_text()


def test_import_exports_the_single_idempotent_hook():
    assert callable(getattr(deepmd_musa_replay, "register_deepmd_ops", None))
    assert callable(getattr(musa_ops, "register_deepmd_ops", None))
    assert musa_ops.register_deepmd_ops is deepmd_musa_replay.register_deepmd_ops
    for name in EXPECTED_OWN:
        assert hasattr(torch.ops.deepmd, name), name


def test_hook_returns_a_unique_four_entry_impl_table():
    table = deepmd_musa_replay.register_deepmd_ops()
    assert isinstance(table, dict) and table
    assert len(table) == len(set(table)) == len(EXPECTED)
    assert set(table) == EXPECTED
    assert all(callable(value) for value in table.values())
    assert deepmd_musa_replay.register_deepmd_ops() == table
    assert deepmd_musa_replay.register_deepmd_ops(library=object()) == table
    assert set(musa_ops.register_deepmd_ops()) == EXPECTED


def test_dpa_ops_never_binds_privateuse1_or_an_impl_library():
    tree = ast.parse(_source(dpa_ops))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        literals = [arg.value for arg in node.args if isinstance(arg, ast.Constant)]
        if node.func.attr == "Library":
            assert "IMPL" not in literals and "PrivateUse1" not in literals
        if node.func.attr == "impl":
            assert "PrivateUse1" not in literals
    assert set(dpa_ops._SCHEMAS) == EXPECTED_OWN  # existing DeepMD schemas stay host-owned
    assert 'Library(_NAMESPACE, "FRAGMENT")' in _source(dpa_ops)
    # A fragment can add Route-3 schemas alongside an existing namespace DEF.
    fragment = torch.library.Library("deepmd", "FRAGMENT")
    assert fragment is not None


def test_general_module_is_thin_and_has_no_training_machinery():
    tree = ast.parse(_source(general))
    names = {
        node.name.lower()
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    for name in names:
        assert not any(token in name for token in ("trainer", "dataset", "optimizer", "loss"))
    assert not any(
        isinstance(node, (ast.For, ast.AsyncFor, ast.While)) for node in ast.walk(tree)
    )
    top_level = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    assigned = {
        target.id
        for node in tree.body if isinstance(node, ast.Assign)
        for target in node.targets if isinstance(target, ast.Name)
    }
    assert {"factory", "create_backend", "backend"} <= (top_level | assigned)


def test_general_backend_binds_operators_and_replay_compile_services():
    backend = general.create_backend()
    assert set(backend.operators) == EXPECTED
    assert backend.operators == general.backend.operators
    assert backend.compile2.stats()["entries"] == 0
    assert backend.replay.device_type == "musa"
    assert general.factory is general.create_backend
    assert backend.supports(object()) is False  # fail-closed without a host step
