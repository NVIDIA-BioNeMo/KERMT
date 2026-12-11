# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static checks that the internal call sites in task/train.py match their signatures.

WHY THIS EXISTS. A patch adding a `label_weights` parameter to train() silently failed to apply
because it assumed the wrong parameter order, while the same patch's edits to the BODY and to the
CALL SITE did apply. The result was syntactically valid, passed `python -m ast.parse`, passed the
whole unit suite, and killed every training run on the cluster at the first epoch with
`TypeError: train() got an unexpected keyword argument 'label_weights'`.

Nothing here needs a GPU, a dataset or a checkpoint, which is the point: the integration test that
would otherwise have caught it cannot run in this environment.
"""
import ast
import builtins
import inspect
from pathlib import Path

import pytest

TRAIN_PY = Path(__file__).resolve().parents[2] / "task" / "train.py"


def _tree():
    return ast.parse(TRAIN_PY.read_text())


def _function_defs():
    return {n.name: n for n in _tree().body if isinstance(n, ast.FunctionDef)}


@pytest.mark.parametrize("func_name", ["train", "build_label_weights"])
def test_call_site_keywords_exist_in_signature(func_name):
    """Every keyword argument passed to a module-local function must be a real parameter."""
    from task import train as train_module

    sig = inspect.signature(getattr(train_module, func_name))
    offenders = [
        (node.lineno, kw.arg)
        for node in ast.walk(_tree())
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == func_name
        for kw in node.keywords
        if kw.arg is not None and kw.arg not in sig.parameters
    ]
    assert not offenders, (
        f"{func_name}() is called with keywords that are not in its signature: {offenders}. "
        f"Signature is {list(sig.parameters)}."
    )


def test_train_body_has_no_unbound_local_names():
    """Names train() reads must be parameters, locals, or module/builtin globals.

    Catches the mirror image of the bug above: a body that references something the signature
    was never given.
    """
    from task import train as train_module

    fn = _function_defs()["train"]
    sig = inspect.signature(train_module.train)

    assigned = {
        t.id
        for node in ast.walk(fn)
        for t in ast.walk(node)
        if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)
    }
    # comprehension and for-loop targets are covered by the Store walk above
    available = set(sig.parameters) | assigned | set(dir(train_module)) | set(dir(builtins))
    read = {
        t.id
        for node in ast.walk(fn)
        for t in ast.walk(node)
        if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Load)
    }
    unbound = sorted(read - available)
    assert not unbound, f"train() reads names that are never bound: {unbound}"


def test_every_load_data_unpack_matches_its_return_arity():
    """load_data returns a tuple; every call site must unpack exactly that many values.

    The sibling checks above cover keyword arguments going IN. This covers values coming OUT,
    which is the other way a signature change breaks a caller silently at import-review time and
    loudly at runtime. It is not hypothetical: adding `data_smiles` to the return left
    tests/integration/test_frozen_encoder.py unpacking six values, and that file lives outside
    tests/unit so the unit suite could not have caught it.
    """
    fn = _function_defs()["load_data"]
    returns = [n for n in ast.walk(fn)
               if isinstance(n, ast.Return) and isinstance(n.value, ast.Tuple)]
    assert len(returns) == 1, f"expected one tuple return in load_data, found {len(returns)}"
    arity = len(returns[0].value.elts)

    repo = TRAIN_PY.parents[1]
    offenders = []
    for path in sorted(repo.rglob("*.py")):
        if ".git" in path.parts:
            continue
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:                       # not ours to police
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
                continue
            callee = node.value.func
            name = getattr(callee, "id", None) or getattr(callee, "attr", None)
            if name != "load_data":
                continue
            # the BatchMolDataset method of the same name is a different function
            if isinstance(callee, ast.Attribute) and getattr(callee.value, "id", "") != "task":
                continue
            for target in node.targets:
                if isinstance(target, ast.Tuple) and not any(
                        isinstance(e, ast.Starred) for e in target.elts):
                    if len(target.elts) != arity:
                        offenders.append(
                            (str(path.relative_to(repo)), node.lineno, len(target.elts)))

    assert not offenders, (
        f"load_data returns {arity} values; these call sites unpack a different number: "
        f"{offenders}")


def test_train_still_applies_the_censoring_gate():
    """train() must actually call censor_gate.

    tests/unit/test_censoring.py exercises the gate's logic through the real function, but logic
    alone is not enough: deleting the call from train() would leave every censored cell charged
    in full while those tests stayed green. This pins the wiring, which is the half a unit test
    of the gate cannot reach and the half an integration test would have covered if one could
    run here.
    """
    from task import train as train_module

    assert callable(getattr(train_module, "censor_gate", None)), \
        "task.train.censor_gate is gone; tests/unit/test_censoring.py is now testing nothing"

    fn = _function_defs()["train"]
    called = {getattr(n.func, "id", None) for n in ast.walk(fn) if isinstance(n, ast.Call)}
    assert "censor_gate" in called, \
        "train() no longer calls censor_gate(); --censored_loss is silently a no-op"
