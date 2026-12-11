# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""load_checkpoint returns (model, state); every caller must unpack it.

task/fingerprint.py and task/run_evaluation.py bound the whole tuple to `model`, so
`main.py fingerprint` failed with "'tuple' object has no attribute 'eval'" and
`main.py eval` with "'tuple' object has no attribute 'parameters'". KERMT main fixed
the same two lines in 4790c9d.
"""
import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_every_load_checkpoint_caller_unpacks_the_tuple():
    bad = []
    for path in [*ROOT.glob("task/*.py"), *ROOT.glob("*.py"), *ROOT.glob("kermt/**/*.py")]:
        for node in ast.walk(ast.parse(path.read_text())):
            if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                    and getattr(node.value.func, "id", None) == "load_checkpoint"
                    and not isinstance(node.targets[0], ast.Tuple)):
                bad.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not bad, f"these bind load_checkpoint's (model, state) tuple to one name: {bad}"
