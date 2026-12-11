# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""params.json must serialise the trial record.

min_val_loss is a numpy float32, which json.dump rejects, so every HPO trial trained to
completion and then failed writing params.json. Numbers must stay numbers."""
import json
import numpy as np


def test_trial_record_survives_numpy_scores():
    import main_hpo
    rec = {"min_val_loss": np.float32(0.25), "test_metric": np.float64(0.5),
           "scores": np.array([1.0, 2.0], dtype=np.float32), "flag": False,
           "weird": object()}
    out = json.loads(json.dumps(rec, default=main_hpo._json_default))
    assert out["min_val_loss"] == 0.25 and isinstance(out["min_val_loss"], float)
    assert out["test_metric"] == 0.5
    assert out["scores"] == [1.0, 2.0]
    assert out["flag"] is False
    assert isinstance(out["weird"], str)


def test_every_params_json_dump_uses_the_encoder():
    import ast, pathlib
    src = (pathlib.Path(__file__).resolve().parents[2] / "main_hpo.py").read_text()
    dumps = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call)
             and getattr(n.func, "attr", None) == "dump"]
    assert dumps, "no json.dump found -- the check is broken"
    missing = [n.lineno for n in dumps if not any(k.arg == "default" for k in n.keywords)]
    assert not missing, f"json.dump without default= at lines {missing}"
